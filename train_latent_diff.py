import torch
import torch.nn.functional as F
import albumentations as A
from torchmetrics import JaccardIndex, PeakSignalNoiseRatio
from diffusers import DDPMScheduler, UNet2DModel, AutoencoderKL
from diffusers.optimization import get_scheduler
from tqdm.auto import tqdm
import os
import torchvision
import wandb
import argparse
from data_utils import (
    augment_batch,
    generate_random_id,
    get_train_val_dataloaders,
    block_image
)

def sample_and_save_images(
    model,
    noise_scheduler,
    test_dataloader,
    image_transforms,
    device,
    epoch,
    output_dir,
    metrics_dict,
    autoencoder
):
    """Samples and saves a grid of images for visual inspection."""
    model.eval()
    
    try:
        batch = next(iter(test_dataloader))
        clean_images, coarse_mask, gt_mask = augment_batch(batch, image_transforms)
        clean_images, coarse_mask, gt_mask = clean_images.to(device), coarse_mask.to(device), gt_mask.to(device)
    except Exception as e:
        print(f"Error getting test batch: {e}")
        return

    image_latents_dist = autoencoder.encode(clean_images).latent_dist
    image_latents = image_latents_dist.sample()
    image_latents = image_latents * 0.18215
    
    masks_rep = coarse_mask.repeat(1, 3, 1, 1)
    masks_latents_dist = autoencoder.encode(masks_rep).latent_dist
    masks_latents = masks_latents_dist.sample()
    masks_latents = masks_latents * 0.18215

    gt_conv = gt_mask.repeat(1, 3, 1, 1)
    gt_latents_dist = autoencoder.encode(gt_conv).latent_dist
    gt_latents = gt_latents_dist.sample()
    gt_latents = gt_latents * 0.18215

    noisy_masks = torch.randn_like(gt_latents)
    
    with torch.no_grad():

        for t in tqdm(noise_scheduler.timesteps, desc="Sampling"):
            model_input = torch.cat([noisy_masks, masks_latents, image_latents], dim=1)
            noise_pred = model(model_input, t).sample
            scheduler_output = noise_scheduler.step(noise_pred, t, noisy_masks)
            noisy_masks = scheduler_output.prev_sample

    with torch.no_grad():
        noisy_masks = autoencoder.decode(noisy_masks / 0.18215).sample
        noisy_masks = torch.mean(noisy_masks, dim=1).unsqueeze(1)

    clean_images = (clean_images * 0.5 + 0.5).clamp(0, 1)
    coarse_mask = (coarse_mask * 0.5 + 0.5).clamp(0, 1)
    predicted_masks = (noisy_masks * 0.5 + 0.5).clamp(0, 1)
    gt_mask = (gt_mask * 0.5 + 0.5).clamp(0, 1)
    
    coarse_mask = coarse_mask.repeat(1, 3, 1, 1)
    predicted_masks = predicted_masks.repeat(1, 3, 1, 1)
    gt_mask = gt_mask.repeat(1, 3, 1, 1)

    iou_score = metrics_dict["iou"](
        predicted_masks, 
        gt_mask
    )
    psnr = metrics_dict["psnr"](
        predicted_masks, 
        gt_mask
    )
    baseline_iou_score = metrics_dict["iou"](
        coarse_mask,
        gt_mask
    )
    baseline_psnr = metrics_dict["psnr"](
        coarse_mask, 
        gt_mask
    )
    wandb.log({
        "val/baseline_iou_score": baseline_iou_score,
        "val/baseline_psnr": baseline_psnr,
        "val/iou_score": iou_score,
        "val/psnr": psnr,
    })

    comparison_grid = torch.cat([clean_images, coarse_mask, predicted_masks, gt_mask], dim=0)
    
    save_path = os.path.join(output_dir, f"sample_epoch_{epoch}.png")
    torchvision.utils.save_image(comparison_grid, save_path, nrow=clean_images.shape[0])
    print(f"Saved sample grid to {save_path}")

    model.train()


def validate(model, noise_scheduler, val_dataloader, image_transforms, device, autoencoder):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(val_dataloader, desc="Validating"):
            clean_images, coarse_mask, gt_mask = augment_batch(batch, image_transforms)
            clean_images, coarse_mask, gt_mask = clean_images.to(device), coarse_mask.to(device), gt_mask.to(device)
            
            batch_size = clean_images.shape[0]

            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (batch_size,), device=device
            ).long()

            image_latents_dist = autoencoder.encode(clean_images).latent_dist
            image_latents = image_latents_dist.sample()
            image_latents = image_latents * 0.18215
            
            masks_rep = coarse_mask.repeat(1, 3, 1, 1)
            masks_latents_dist = autoencoder.encode(masks_rep).latent_dist
            masks_latents = masks_latents_dist.sample()
            masks_latents = masks_latents * 0.18215

            gt_conv = gt_mask.repeat(1, 3, 1, 1)
            gt_latents_dist = autoencoder.encode(gt_conv).latent_dist
            gt_latents = gt_latents_dist.sample()
            gt_latents = gt_latents * 0.18215

            noise = torch.randn_like(gt_latents)
            noisy_masks = noise_scheduler.add_noise(gt_latents, noise, timesteps)
            model_input = torch.cat([noisy_masks, masks_latents, image_latents], dim=1)
            noise_pred = model(model_input, timesteps).sample
            loss = F.mse_loss(noise_pred, noise)

            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    model.train()
    return avg_loss


def train_model(args):
    """Main end-to-end training function."""
    
    exp_id = generate_random_id()
    wandb.init(
        project="latent-diffusion-segmentation",
        config=vars(args),
        name=exp_id
    )
    
    train_dataloader, val_dataloader, test_dataloader_for_sampling = get_train_val_dataloaders(
        args.batch_size,
        args.dataset_dir
    )

    image_transforms = A.Compose([
        A.Resize(height=args.image_size, width=args.image_size),
        A.Rotate(limit=15, p=0.5, fill=-1, fill_mask=-1),
        A.Affine(translate_percent=(0.1, 0.1), p=0.5, fill=-1, fill_mask=-1),
        A.HorizontalFlip(p=0.5),
    ], additional_targets={"coarse_mask": "mask", "gt_mask": "mask"})

    model = UNet2DModel(
        sample_size=args.image_size,
        in_channels=12,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(32, 64, 128),
        down_block_types=("DownBlock2D", "DownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "UpBlock2D", "UpBlock2D"),
    )

    noise_scheduler = DDPMScheduler(num_train_timesteps=args.num_train_timesteps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=(len(train_dataloader) * args.num_epochs),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Training on device: {device}")
    
    num_params = sum(p.numel() for p in model.parameters())
    wandb.config.update({"model_parameters": num_params})
    print(f"Model has {num_params:,} parameters")
    
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, exp_id), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, exp_id, "samples"), exist_ok=True)

    jaccard_index = JaccardIndex(task="binary", threshold=0.5).to(device)
    psnr_metric = PeakSignalNoiseRatio().to(device)

    image_autoencoder = AutoencoderKL.from_single_file(args.image_autoencoder_url).to(device)
    image_autoencoder.eval()

    for epoch in range(args.num_epochs):
        progress_bar = tqdm(total=len(train_dataloader), desc=f"Epoch {epoch+1}")
        
        for step, batch in enumerate(train_dataloader):
            clean_images, coarse_mask, gt_mask = augment_batch(batch, image_transforms)
            if args.perturb_coarse_mask:
                flip_mask = torch.rand_like(coarse_mask) <= args.perturb_percentage
                coarse_mask[flip_mask] = 1 - coarse_mask[flip_mask]
            elif args.block_coarse_mask:
                coarse_mask = block_image(coarse_mask, args.n_blobs, args.blob_radius,device)
            clean_images, coarse_mask, gt_mask = clean_images.to(device), coarse_mask.to(device), gt_mask.to(device)
            
            batch_size = clean_images.shape[0]
            
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (batch_size,), device=device).long()
        
            with torch.no_grad():
                image_latents_dist = image_autoencoder.encode(clean_images).latent_dist
                image_latents = image_latents_dist.sample()
                image_latents = image_latents * 0.18215
                
                masks_rep = coarse_mask.repeat(1, 3, 1, 1)
                masks_latents_dist = image_autoencoder.encode(masks_rep).latent_dist
                masks_latents = masks_latents_dist.sample()
                masks_latents = masks_latents * 0.18215

                gt_conv = gt_mask.repeat(1, 3, 1, 1)
                gt_latents_dist = image_autoencoder.encode(gt_conv).latent_dist
                gt_latents = gt_latents_dist.sample()
                gt_latents = gt_latents * 0.18215

            noise = torch.randn_like(gt_latents)
            noisy_masks = noise_scheduler.add_noise(gt_latents, noise, timesteps)
            model_input = torch.cat([noisy_masks, masks_latents, image_latents], dim=1)

            noise_pred = model(model_input, timesteps).sample
            loss = F.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lr_scheduler.step()

            current_lr = lr_scheduler.get_last_lr()[0]
            global_step = epoch * len(train_dataloader) + step
            wandb.log({
                "train/loss": loss.item(),
                "train/learning_rate": current_lr,
                "train/epoch": epoch,
                "train/global_step": global_step
            })

            progress_bar.update(1)
            progress_bar.set_postfix(loss=loss.item())

        progress_bar.close()
        
        print(f"Running validation for epoch {epoch+1}...")
        val_loss = validate(model, noise_scheduler, val_dataloader, image_transforms, device, image_autoencoder)
        print(f"Validation loss: {val_loss:.4f}")
        
        wandb.log({
            "val/loss": val_loss,
            "val/epoch": epoch
        })
        
        if epoch % 10 == 0:
            sample_and_save_images(
                model, 
                noise_scheduler, 
                test_dataloader_for_sampling, 
                image_transforms,
                device, 
                epoch, 
                os.path.join(args.output_dir, exp_id, "samples"),
                {
                    "iou": jaccard_index,
                    "psnr": psnr_metric,
                },
                image_autoencoder
            )

        if epoch % 100 == 0:
            model.save_pretrained(os.path.join(args.output_dir, exp_id, f"checkpoint_{epoch}"))
            print(f"Model saved to {os.path.join(args.output_dir, exp_id, f'checkpoint_{epoch}')}")

    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--num_epochs", type=int, default=1000)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--num_train_timesteps", type=int, default=1000)
    parser.add_argument("--perturb_coarse_mask", action="store_true")
    parser.add_argument("--perturb_percentage", type=float, default=None)
    parser.add_argument("--output_dir", type=str, default="latent_diff_checkpoints")
    parser.add_argument("--dataset_dir", type=str, default="./data/oxcoarse")
    parser.add_argument("--block_coarse_mask", action="store_true")
    parser.add_argument("--n_blobs", type=int, default=5)
    parser.add_argument("--blob_radius", type=float, default=8)
    parser.add_argument("--image_autoencoder_url", type=str, default="https://huggingface.co/stabilityai/sd-vae-ft-mse-original/blob/main/vae-ft-mse-840000-ema-pruned.safetensors")
    args = parser.parse_args()
    train_model(args)