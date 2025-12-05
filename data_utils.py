import torch
from torch.utils.data import DataLoader, Subset, Dataset
import random
import string
import os
import glob
import numpy as np


def generate_random_id(length=6):
    return "".join(random.sample(string.ascii_lowercase + string.digits, k=length))


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def random_blob_image(
    height=256,
    width=256,
    num_blobs=10,
    blob_radius=10,
    device="cpu"
):
    img = torch.zeros((1, 1, height, width), device=device)

    for _ in range(num_blobs):
        cx = torch.randint(0, width, (1,))
        cy = torch.randint(0, height, (1,))
        
        amp = torch.rand(1).item() * 1.0
        
        y = torch.arange(height, device=device).view(-1, 1)
        x = torch.arange(width, device=device).view(1, -1)

        blob = torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * blob_radius ** 2))
        blob = blob * amp
        
        img += blob

    img = (img - img.min()) / (img.max() - img.min() + 1e-8)

    return (img.squeeze() >= 0.5)


def block_image(img, num_blobs, blob_radius, device):
    blob_sub = random_blob_image(img.shape[1], img.shape[2], num_blobs=num_blobs, blob_radius=blob_radius).to(device)
    blob_add = random_blob_image(img.shape[1], img.shape[2], num_blobs=num_blobs, blob_radius=blob_radius).to(device)
    blob_img = blob_sub.logical_not().unsqueeze(0) * img.to(device)
    blob_img = blob_img + blob_add
    return blob_img


class CoarseOxfordIIITPet(Dataset):
    """
    A PyTorch Dataset that loads pre-generated tensor files from disk.
    
    It assumes a directory structure created by 'pregenerate_dataset.py':
    root_dir/
    ├── images/
    │   ├── 000000.pt
    │   ├── 000001.pt
    │   └── ...
    ├── coarse_masks/
    │   ├── 000000.pt
    │   └── ...
    └── gt_masks/
        ├── 000000.pt
        └── ...
    """
    def __init__(
        self, root_dir
    ):
        self.root_dir = root_dir
        
        self.image_dir = os.path.join(root_dir, "images")
        self.coarse_mask_dir = os.path.join(root_dir, "coarse_masks")
        self.gt_mask_dir = os.path.join(root_dir, "gt_masks")
        
        self.file_names = sorted(
            [os.path.basename(f) for f in glob.glob(os.path.join(self.image_dir, "*.pt"))]
        )
        
        if not self.file_names:
            raise FileNotFoundError(f"No '.pt' files found in {self.image_dir}")

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        file_name = self.file_names[idx]

        image = torch.load(os.path.join(self.image_dir, file_name))
        coarse_mask = torch.load(os.path.join(self.coarse_mask_dir, file_name))
        gt_mask = torch.load(os.path.join(self.gt_mask_dir, file_name))
        
        return image, coarse_mask, gt_mask


def augment_batch(batch_data, image_transforms):
    augmented_images = []
    augmented_coarse_masks = []
    augmented_gt_masks = []

    images, coarse_masks, gt_masks = batch_data
    for image, coarse_mask, gt_mask in zip(images, coarse_masks, gt_masks, strict=True):
        image = image.permute(1, 2, 0).cpu().numpy()
        coarse_mask = coarse_mask.cpu().numpy().squeeze(0)
        coarse_mask[coarse_mask > 0.0] = 1
        coarse_mask[coarse_mask <= 0.0] = -1
        
        gt_mask = gt_mask.cpu().numpy().squeeze(0)
        
        transformed = image_transforms(image=image, coarse_mask=coarse_mask, gt_mask=gt_mask)
        image = transformed["image"]
        coarse_mask = transformed["coarse_mask"]
        gt_mask = transformed["gt_mask"]

        image = torch.from_numpy(image).permute(2, 0, 1).float()
        coarse_mask = torch.from_numpy(coarse_mask).unsqueeze(0).float()
        gt_mask = torch.from_numpy(gt_mask).unsqueeze(0).float()

        augmented_images.append(image)
        augmented_coarse_masks.append(coarse_mask)
        augmented_gt_masks.append(gt_mask)

    return torch.stack(augmented_images), torch.stack(augmented_coarse_masks), torch.stack(augmented_gt_masks)


def get_train_val_dataloaders(batch_size, root_dir):
    train_dataset = CoarseOxfordIIITPet(
        os.path.join(root_dir, "train")
    )
    val_dataset = CoarseOxfordIIITPet(
        os.path.join(root_dir, "val")
    )
    print(f"Train samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")

    test_size = 16

    test_dataset = Subset(val_dataset, list(range(len(val_dataset)))[:test_size])
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        drop_last=False
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=test_size,
        shuffle=False,
        num_workers=2,
        drop_last=False
    )
    
    return train_dataloader, val_dataloader, test_dataloader
