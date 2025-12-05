import torch
import argparse
from torch.utils.data import DataLoader
import albumentations as A
from torchmetrics import JaccardIndex, PeakSignalNoiseRatio
from torchmetrics.classification import BinaryF1Score
from tqdm.auto import tqdm
from train_diff import augment_batch
import os
from data_utils import CoarseOxfordIIITPet
from diffusers import UNet2DModel, DDPMScheduler, AutoencoderKL
import numpy as np


def evaluate_model(args):

    test_dataset = CoarseOxfordIIITPet(
        os.path.join(args.data_root_dir, "test")
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        drop_last=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet2DModel.from_pretrained(args.model_path)
    model.to(device)
    model.eval()

    f1_score_metric = BinaryF1Score(threshold=0.5).to(device)

    autoencoder = AutoencoderKL.from_single_file(args.image_autoencoder_url).to(device)
    autoencoder.eval()

    jaccard_index = JaccardIndex(task="binary", threshold=0.5).to(device)
    peak_signal_noise_ratio = PeakSignalNoiseRatio().to(device)

    noise_scheduler = DDPMScheduler(num_train_timesteps=args.num_train_timesteps)

    eval_image_transforms = A.Compose([
        A.Resize(height=args.image_size, width=args.image_size),
    ], additional_targets={"coarse_mask": "mask", "gt_mask": "mask"})

    iou_scores = []
    psnr_scores = []
    f1_scores = []

    baseline_iou_scores = []
    baseline_psnr_scores = []
    baseline_f1_scores = []

    coarse_latent_iou_scores = []
    coarse_latent_psnr_scores = []
    coarse_latent_f1_scores = []
    
    with torch.no_grad():
        epoch = 0
        for batch in tqdm(test_dataloader, desc="Processing batches"):
            clean_images, coarse_mask, gt_mask = augment_batch(batch, eval_image_transforms)
            clean_images, coarse_mask, gt_mask = clean_images.to(device), coarse_mask.to(device), gt_mask.to(device)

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

            for t in tqdm(noise_scheduler.timesteps, desc="Sampling"):
                model_input = torch.cat([noisy_masks, masks_latents, image_latents], dim=1)
                
                noise_pred = model(model_input, t).sample

                scheduler_output = noise_scheduler.step(noise_pred, t, noisy_masks)
                noisy_masks = scheduler_output.prev_sample

            noisy_masks = autoencoder.decode(noisy_masks / 0.18215).sample
            noisy_masks = torch.mean(noisy_masks, dim=1).unsqueeze(1)

            clean_images = (clean_images * 0.5 + 0.5).clamp(0, 1)
            coarse_mask = (coarse_mask * 0.5 + 0.5).clamp(0, 1)
            predicted_masks = (noisy_masks * 0.5 + 0.5).clamp(0, 1)
            gt_mask = (gt_mask * 0.5 + 0.5).clamp(0, 1)

            epoch = epoch + 1
            
            coarse_mask = coarse_mask.repeat(1, 3, 1, 1)
            predicted_masks = predicted_masks.repeat(1, 3, 1, 1)
            gt_mask = gt_mask.repeat(1, 3, 1, 1)

            iou_score = jaccard_index(
                predicted_masks, 
                gt_mask
            )
            psnr = peak_signal_noise_ratio(
                predicted_masks, 
                gt_mask
            )
            f1_score = f1_score_metric(
                predicted_masks,
                gt_mask
            )

            recon_gt = autoencoder.decode(gt_latents / 0.18215).sample
            recon_gt = torch.mean(recon_gt, dim=1).unsqueeze(1)
            recon_gt = recon_gt.repeat(1, 3, 1, 1)
            
            recon_coarse = autoencoder.decode(masks_latents / 0.18215).sample
            recon_coarse = torch.mean(recon_coarse, dim=1).unsqueeze(1)
            recon_coarse = recon_coarse.repeat(1, 3, 1, 1)

            coarse_latent_iou_score = jaccard_index(
                recon_coarse,
                gt_mask
            )
            coarse_latent_psnr = peak_signal_noise_ratio(
                recon_coarse, 
                gt_mask
            )
            coarse_latent_f1_score = f1_score_metric(
                recon_coarse, 
                gt_mask
            )


            baseline_iou_score = jaccard_index(
                coarse_mask, 
                gt_mask
            )
            baseline_psnr = peak_signal_noise_ratio(
                coarse_mask, 
                gt_mask
            )
            baseline_f1_score = f1_score_metric(
                coarse_mask, 
                gt_mask
            )

            iou_scores.append(iou_score.cpu())
            psnr_scores.append(psnr.cpu())
            f1_scores.append(f1_score.cpu())
            coarse_latent_iou_scores.append(coarse_latent_iou_score.cpu())
            coarse_latent_psnr_scores.append(coarse_latent_psnr.cpu())
            coarse_latent_f1_scores.append(coarse_latent_f1_score.cpu())
            baseline_iou_scores.append(baseline_iou_score.cpu())
            baseline_psnr_scores.append(baseline_psnr.cpu())
            baseline_f1_scores.append(baseline_f1_score.cpu())
            print(f"IOU score: {iou_score}, PSNR score: {psnr}")

    print(f"Average IOU score: {sum(iou_scores) / len(iou_scores)}, {np.std(iou_scores)}")
    print(f"Average PSNR score: {sum(psnr_scores) / len(psnr_scores)}, {np.std(psnr_scores)}")
    print(f"Average F1 score: {sum(f1_scores) / len(f1_scores)}, {np.std(f1_scores)}")
    print(f"Average coarse latent IOU score: {sum(coarse_latent_iou_scores) / len(coarse_latent_iou_scores)}, {np.std(coarse_latent_iou_scores)}")
    print(f"Average coarse latent PSNR score: {sum(coarse_latent_psnr_scores) / len(coarse_latent_psnr_scores)}, {np.std(coarse_latent_psnr_scores)}")
    print(f"Average coarse latent F1 score: {sum(coarse_latent_f1_scores) / len(coarse_latent_f1_scores)}, {np.std(coarse_latent_f1_scores)}")
    print(f"Average baseline IOU score: {sum(baseline_iou_scores) / len(baseline_iou_scores)}, {np.std(baseline_iou_scores)}")
    print(f"Average baseline PSNR score: {sum(baseline_psnr_scores) / len(baseline_psnr_scores)}, {np.std(baseline_psnr_scores)}")
    print(f"Average baseline F1 score: {sum(baseline_f1_scores) / len(baseline_f1_scores)}, {np.std(baseline_f1_scores)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_root_dir", type=str, required=True)
    parser.add_argument("--num_train_timesteps", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--image_autoencoder_url", type=str, default="https://huggingface.co/stabilityai/sd-vae-ft-mse-original/blob/main/vae-ft-mse-840000-ema-pruned.safetensors")
    args = parser.parse_args()
    evaluate_model(args)