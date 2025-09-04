# Train : Deraining + Deblurring + Denoising + Desnowing + JPEG
# Test : Deraining + Deblurring + Denoising + Desnowing + JPEG

import gc
import os
import sys
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

from PIL import Image
from tqdm import tqdm
from glob import glob
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset, random_split
from torch.cuda.amp import autocast, GradScaler
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim
from basicsr.models.archs.restormer_arch import Restormer

gc.collect()
torch.cuda.empty_cache()

# ---------------------- Dataset Templates ----------------------
class PairedFolderDataset(Dataset):
    def __init__(self, input_dir, target_dir, transform):
        self.input_paths = sorted([
            os.path.join(input_dir, f) for f in os.listdir(input_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))
        ])
        self.target_paths = sorted([
            os.path.join(target_dir, f) for f in os.listdir(target_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))
        ])
        self.transform = transform

    def __len__(self):
        return len(self.input_paths)

    def __getitem__(self, idx):
        inp = Image.open(self.input_paths[idx]).convert("RGB")
        tgt = Image.open(self.target_paths[idx]).convert("RGB")
        return self.transform(inp), self.transform(tgt)

class PairedCSVDataset(Dataset):
    def __init__(self, csv_path, transform):
        df = pd.read_csv(csv_path)
        self.paths = df.values.tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        inp_path, tgt_path = self.paths[idx]
        inp = Image.open(inp_path).convert("RGB")
        tgt = Image.open(tgt_path).convert("RGB")
        return self.transform(inp), self.transform(tgt)

# ---------------------- Main ----------------------
def main():
    BATCH_SIZE = 2
    EPOCHS = 100
    LR = 2e-4
    SAMPLE_SIZE = 160  # 균등 샘플 수
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CHECKPOINT_DIR = "checkpoints/train_all_tasks_equal_160"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    datasets = []

    def limit_dataset(ds, name):
        if len(ds) > SAMPLE_SIZE:
            ds, _ = random_split(ds, [SAMPLE_SIZE, len(ds) - SAMPLE_SIZE],
                                 generator=torch.Generator().manual_seed(42))
        print(f"{name:<14}: {len(ds)} samples")
        return ds

    rain100h = limit_dataset(PairedFolderDataset(
        r"E:\restormmer\Restormer\data\rain100H\train\rain",
        r"E:\restormmer\Restormer\data\rain100H\train\norain", transform), "Rain100H")

    rain100l = limit_dataset(PairedFolderDataset(
        r"E:\restormmer\Restormer\data\rain100L\train\rain",
        r"E:\restormmer\Restormer\data\rain100L\train\norain", transform), "Rain100L")

    gopro = limit_dataset(PairedCSVDataset(
        r"E:\restormmer\Restormer\data\GOPRO_Large\gopro_train_pairs.csv", transform), "GoPro")

    sidd = limit_dataset(PairedCSVDataset(
        r"E:\restormmer\Restormer\data\SIDD\sidd_pairs.csv", transform), "SIDD")

    csd = limit_dataset(PairedFolderDataset(
        r"E:\restormmer\Restormer\data\CSD\Train\Snow",
        r"E:\restormmer\Restormer\data\CSD\Train\Gt", transform), "CSD")

    bsds = limit_dataset(PairedFolderDataset(
        r"E:\restormmer\Restormer\data\BSDS500\images\train",
        r"E:\restormmer\Restormer\data\BSDS500\ground_truth\train", transform), "BSDS500 JPEG")

    datasets = [rain100h, rain100l, gopro, sidd, csd, bsds]
    combined_dataset = ConcatDataset(datasets)
    loader = DataLoader(combined_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    model = Restormer().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.L1Loss()
    scaler = GradScaler()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        preds, targets_all = [], []
        pbar = tqdm(loader, desc=f"Epoch {epoch:03d}/{EPOCHS}")

        for inputs, targets in pbar:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()

            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

            preds.extend(outputs.detach().cpu())
            targets_all.extend(targets.detach().cpu())

        psnr_list, ssim_list = [], []
        for pred, gt in zip(preds, targets_all):
            pred_np = np.clip(pred.numpy().transpose(1, 2, 0), 0, 1)
            gt_np = np.clip(gt.numpy().transpose(1, 2, 0), 0, 1)
            psnr_list.append(compute_psnr(gt_np, pred_np, data_range=1.0))
            ssim_list.append(compute_ssim(gt_np, pred_np, channel_axis=2, win_size=11, data_range=1.0))

        avg_psnr = np.mean(psnr_list)
        avg_ssim = np.mean(ssim_list)
        avg_loss = epoch_loss / len(loader)

        print(f"[Epoch {epoch}] Loss: {avg_loss:.4f} | PSNR: {avg_psnr:.2f} | SSIM: {avg_ssim:.4f}")

        ckpt_name = f"epoch_{epoch}_ssim{avg_ssim:.4f}_psnr{avg_psnr:.2f}.pth"
        torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, ckpt_name))
        print(f"✅ Saved checkpoint to {os.path.join(CHECKPOINT_DIR, ckpt_name)}")

if __name__ == "__main__":
    main()
