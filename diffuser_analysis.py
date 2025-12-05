import matplotlib.pyplot as plt
from diffusers import DDPMScheduler, UNet2DModel
from data_utils import augment_batch, CoarseOxfordIIITPet
from torchmetrics import JaccardIndex, PeakSignalNoiseRatio
import os
import torch
import albumentations as A
from tqdm.auto import tqdm
import time 
from torch.utils.data import DataLoader
import numpy as np
import argparse
from data_utils import set_seed


def evaluate_multiseed(
    model_path,
    data_root_dir,
    image_size,
    num_train_timesteps,
    step_counts,
    seeds,
    device
):
    model = UNet2DModel.from_pretrained(model_path).to(device)
    model.eval()

    scheduler = DDPMScheduler(num_train_timesteps=num_train_timesteps)    

    test_dataset = CoarseOxfordIIITPet(os.path.join(data_root_dir, "test"))
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=2,
        drop_last=False
    )
    
    jaccard = JaccardIndex(task="binary", threshold=0.5).to(device)
    psnr_metric = PeakSignalNoiseRatio().to(device)
    
    image_transforms = A.Compose([
        A.Resize(height=image_size, width=image_size),
    ], additional_targets={"coarse_mask": "mask", "gt_mask": "mask"})

    batch = next(iter(test_dataloader))
    clean_images, coarse_mask, gt_mask = augment_batch(batch, image_transforms)
    clean_images = clean_images.to(device)
    coarse_mask = coarse_mask.to(device)
    gt_mask = gt_mask.to(device)
    gt_mask_norm = (gt_mask * 0.5 + 0.5).clamp(0, 1)

    raw_data = {s: {'iou': [], 'psnr': [], 'time': []} for s in step_counts}

    for seed in seeds:
        set_seed(seed)
        
        starting_noise = torch.randn_like(gt_mask).to(device)

        for n_steps in step_counts:
            scheduler.set_timesteps(n_steps)
            noisy_masks = starting_noise.clone()
            
            start_time = time.time()
            
            with torch.no_grad():
                for t in tqdm(scheduler.timesteps, desc=f"Seed {seed} | Steps {n_steps}", leave=False):
                    model_input = torch.cat([noisy_masks, coarse_mask, clean_images], dim=1)
                    noise_pred = model(model_input, t).sample
                    scheduler_output = scheduler.step(noise_pred, t, noisy_masks)
                    noisy_masks = scheduler_output.prev_sample
            
            end_time = time.time()
            elapsed_time = end_time - start_time
            
            predicted_masks = (noisy_masks * 0.5 + 0.5).clamp(0, 1)

            iou = jaccard(predicted_masks, gt_mask_norm).item()
            psnr = psnr_metric(predicted_masks, gt_mask_norm).item()
            
            raw_data[n_steps]['iou'].append(iou)
            raw_data[n_steps]['psnr'].append(psnr)
            raw_data[n_steps]['time'].append(elapsed_time)

    stats = {
        'steps': step_counts,
        'iou_mean': [], 'iou_std': [],
        'psnr_mean': [], 'psnr_std': [],
        'time_mean': [], 'time_std': []
    }

    print("\nFinal Statistics:")
    print(f"{'Steps':<10} | {'IoU (mean±std)':<20} | {'PSNR (mean±std)':<20} | {'Time (s)':<15}")
    print("-" * 70)

    for n_steps in step_counts:
        iou_arr = np.array(raw_data[n_steps]['iou'])
        stats['iou_mean'].append(np.mean(iou_arr))
        stats['iou_std'].append(np.std(iou_arr))

        psnr_arr = np.array(raw_data[n_steps]['psnr'])
        stats['psnr_mean'].append(np.mean(psnr_arr))
        stats['psnr_std'].append(np.std(psnr_arr))

        time_arr = np.array(raw_data[n_steps]['time'])
        stats['time_mean'].append(np.mean(time_arr))
        stats['time_std'].append(np.std(time_arr))

        print(f"{n_steps:<10} | {stats['iou_mean'][-1]:.4f} ± {stats['iou_std'][-1]:.4f}   | "
              f"{stats['psnr_mean'][-1]:.4f} ± {stats['psnr_std'][-1]:.4f}   | "
              f"{stats['time_mean'][-1]:.2f}")

    fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(16, 6))

    steps = np.array(stats['steps'])
    iou_mean = np.array(stats['iou_mean'])
    iou_std = np.array(stats['iou_std'])
    psnr_mean = np.array(stats['psnr_mean'])
    psnr_std = np.array(stats['psnr_std'])
    time_mean = np.array(stats['time_mean'])
    time_std = np.array(stats['time_std'])

    color = 'tab:red'
    ax1.set_xlabel('Diffusion Refinement Steps')
    ax1.set_ylabel('IoU Score', color=color)
    ax1.plot(steps, iou_mean, marker='o', color=color, label='IoU Mean')
    ax1.fill_between(steps, iou_mean - iou_std, iou_mean + iou_std, color=color, alpha=0.2)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, alpha=0.3)
    ax1.set_title(f'Quality vs. Steps (averaged over {len(seeds)} seeds)')

    ax2 = ax1.twinx() 
    color = 'tab:blue'
    ax2.set_ylabel('PSNR', color=color)
    ax2.plot(steps, psnr_mean, marker='s', color=color, label='PSNR Mean')
    ax2.fill_between(steps, psnr_mean - psnr_std, psnr_mean + psnr_std, color=color, alpha=0.2)
    ax2.tick_params(axis='y', labelcolor=color)

    color = 'tab:green'
    ax3.set_xlabel('Diffusion Refinement Steps')
    ax3.set_ylabel('Inference Time (seconds)', color=color)
    ax3.plot(steps, time_mean, marker='d', linestyle='--', color=color, label='Time Mean')
    ax3.fill_between(steps, time_mean - time_std, time_mean + time_std, color=color, alpha=0.2)
    ax3.tick_params(axis='y', labelcolor=color)
    ax3.grid(True, alpha=0.3)
    ax3.set_title('Time vs. Steps')
    
    plt.tight_layout()
    plt.savefig('diffusion_multiseed_results.png')
    print("Graph saved to diffusion_multiseed_results.png")
    
    return stats

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str)
    parser.add_argument("--data_root_dir", type=str)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--num_train_timesteps", type=int, default=1000)
    parser.add_argument("--step_counts", type=int, nargs="+", default=[1, 2, 5, 10, 25, 50, 100, 250, 500, 1000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2025, 0, 99])
    args = parser.parse_args()

    evaluate_multiseed(
        model_path=args.model_path,
        data_root_dir=args.data_root_dir,
        image_size=args.image_size,
        num_train_timesteps=args.num_train_timesteps,
        step_counts=args.step_counts,
        seeds=args.seeds,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )