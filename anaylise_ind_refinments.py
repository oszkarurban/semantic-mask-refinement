import torch
import argparse
from torch.utils.data import DataLoader
import albumentations as A
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from data_utils import augment_batch, CoarseOxfordIIITPet
import os
from diffusers import UNet2DModel, DDPMScheduler
from torch.utils.data import Subset
import cv2
import numpy as np


def evaluate_model(args):

    test_dataset = CoarseOxfordIIITPet(
        os.path.join(args.data_root_dir, "test")
    )
    success_samples = [
        11,
        12,
        16
    ]
    fail_samples = [
        14,
        29,
        45,
    ]
    color_alpha_pairs = [
        (np.array([152, 255, 152], dtype=np.float32) / 255.0, 0.3), # green,
        (np.array([220, 20, 60], dtype=np.float32) / 255.0, 0.6), # red
        (np.array([65, 105, 225], dtype=np.float32) / 255.0, 0.4), # blue
    ]
    test_dataset = Subset(test_dataset, success_samples)
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        drop_last=False
    )

    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet2DModel.from_pretrained(args.model_path)
    model.to(device)
    model.eval()

    noise_scheduler = DDPMScheduler(num_train_timesteps=args.num_train_timesteps)

    eval_image_transforms = A.Compose([
        A.Resize(height=args.image_size, width=args.image_size),
    ], additional_targets={"coarse_mask": "mask", "gt_mask": "mask"})

    with torch.no_grad():
        batch = next(iter(test_dataloader))
        clean_images, coarse_masks, gt_mask = augment_batch(batch, eval_image_transforms)
        clean_images, coarse_masks, gt_mask = clean_images.to(device), coarse_masks.to(device), gt_mask.to(device)

        noisy_masks = torch.randn_like(coarse_masks)

        for t in tqdm(noise_scheduler.timesteps, desc="Sampling"):            
            model_input = torch.cat([noisy_masks, coarse_masks, clean_images], dim=1)
            
            noise_pred = model(model_input, t).sample

            scheduler_output = noise_scheduler.step(noise_pred, t, noisy_masks)
            noisy_masks = scheduler_output.prev_sample

        clean_images = (clean_images * 0.5 + 0.5).clamp(0, 1)
        coarse_masks = (coarse_masks * 0.5 + 0.5).clamp(0, 1)
        predicted_masks = (noisy_masks * 0.5 + 0.5).clamp(0, 1)
        gt_mask = (gt_mask * 0.5 + 0.5).clamp(0, 1)
        
        coarse_masks = coarse_masks.repeat(1, 3, 1, 1)
        predicted_masks = predicted_masks.repeat(1, 3, 1, 1)
        gt_mask = gt_mask.repeat(1, 3, 1, 1)

    fig, axs = plt.subplots(3, 3, figsize=(8, 8), sharey=True, constrained_layout=True)
    for i in range(len(clean_images)):
        mask_color, alpha = color_alpha_pairs[i]
        img = clean_images[i].permute(1, 2, 0).cpu().numpy()
        coarse_mask = coarse_masks[i].permute(1, 2, 0).cpu().numpy() * mask_color
        predicted_mask = predicted_masks[i].permute(1, 2, 0).cpu().numpy() * mask_color
        coarse_img = cv2.addWeighted(img, 1, coarse_mask, alpha, 0)
        predicted_img = cv2.addWeighted(img, 1, predicted_mask, alpha, 0)
        axs[i, 0].imshow(img)
        axs[i, 1].imshow(coarse_img)
        axs[i, 2].imshow(predicted_img)
        if i == 0:
            axs[i, 0].set_title("Image")
            axs[i, 1].set_title("Coarse Mask")
            axs[i, 2].set_title("Refined Mask")
        axs[i, 0].axis("off")
        axs[i, 1].axis("off")
        axs[i, 2].axis("off")
    
    os.makedirs("ind_samples", exist_ok=True)
    fig.savefig(f"ind_samples/sample_success.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_root_dir", type=str, required=True)
    parser.add_argument("--num_train_timesteps", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--image_size", type=int, default=128)
    args = parser.parse_args()
    evaluate_model(args)