import torch
import argparse
from torch.utils.data import DataLoader
import albumentations as A
from torchmetrics import JaccardIndex, PeakSignalNoiseRatio
from torchmetrics.classification import BinaryF1Score
from tqdm.auto import tqdm
from data_utils import augment_batch, CoarseOxfordIIITPet
import os
from baseline_unet import UNetSmall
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

    BASELINE_OUTPUT_CHANNELS = 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetSmall(in_ch=3, out_ch=BASELINE_OUTPUT_CHANNELS).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()

    jaccard_index = JaccardIndex(task="binary", threshold=0.5).to(device)
    peak_signal_noise_ratio = PeakSignalNoiseRatio().to(device)
    f1_score_metric = BinaryF1Score(threshold=0.5).to(device)

    eval_image_transforms = A.Compose([
        A.Resize(height=args.image_size, width=args.image_size),
    ], additional_targets={"coarse_mask": "mask", "gt_mask": "mask"})

    iou_scores = []
    psnr_scores = []
    f1_scores = []
    
    with torch.no_grad():
        for batch in tqdm(test_dataloader, desc="Processing batches"):
            clean_images, _, gt_mask = augment_batch(batch, eval_image_transforms)
            clean_images, gt_mask = clean_images.to(device), gt_mask.to(device)

            predicted_mask = model(clean_images)

            predicted_masks = (predicted_mask * 0.5 + 0.5).clamp(0, 1)
            gt_mask = (gt_mask * 0.5 + 0.5).clamp(0, 1)
            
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
            iou_scores.append(iou_score.item())
            psnr_scores.append(psnr.item())
            f1_scores.append(f1_score.item())
            print(f"IOU score: {iou_score}, PSNR score: {psnr}, F1 score: {f1_score}")

    print(f"Average IOU score: {np.mean(iou_scores)} +- {np.std(iou_scores)}")
    print(f"Average PSNR score: {np.mean(psnr_scores)} +- {np.std(psnr_scores)}")
    print(f"Average F1 score: {np.mean(f1_scores)} +- {np.std(f1_scores)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_root_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--image_size", type=int, default=128)
    args = parser.parse_args()
    evaluate_model(args)