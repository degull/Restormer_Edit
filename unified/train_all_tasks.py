# Train : Deraining + Deblurring + Denoising + Desnowing + JPEG
# Test : Deraining + Deblurring + Denoising + Desnowing + JPEG

import gc
import torch
gc.collect()
torch.cuda.empty_cache()

import os
import sys
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import pandas as pd
import numpy as np
from torch.cuda.amp import autocast, GradScaler
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim
from basicsr.models.archs.restormer_arch import Restormer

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


def main():
    # ✅ 하이퍼파라미터
    BATCH_SIZE = 2
    EPOCHS = 100
    LR = 2e-4
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CHECKPOINT_DIR = "checkpoints/train_all_tasks"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # ✅ 이미지 전처리 (크기 고정)
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    # ✅ 데이터셋 로딩
    datasets = []

    rain100h = PairedFolderDataset(
        input_dir=r"E:\restormmer\Restormer\data\rain100H\train\rain",
        target_dir=r"E:\restormmer\Restormer\data\rain100H\train\norain",
        transform=transform
    )
    print(f"Rain100H      : {len(rain100h)} samples")
    datasets.append(rain100h)

    rain100l = PairedFolderDataset(
        input_dir=r"E:\restormmer\Restormer\data\rain100L\train\rain",
        target_dir=r"E:\restormmer\Restormer\data\rain100L\train\norain",
        transform=transform
    )
    print(f"Rain100L      : {len(rain100l)} samples")
    datasets.append(rain100l)

    gopro = PairedCSVDataset(
        csv_path=r"E:\restormmer\Restormer\data\GOPRO_Large\gopro_train_pairs.csv",
        transform=transform
    )
    print(f"GoPro         : {len(gopro)} samples")
    datasets.append(gopro)

    sidd = PairedCSVDataset(
        csv_path=r"E:\restormmer\Restormer\data\SIDD\sidd_pairs.csv",
        transform=transform
    )
    print(f"SIDD          : {len(sidd)} samples")
    datasets.append(sidd)

    csd = PairedFolderDataset(
        input_dir=r"E:\restormmer\Restormer\data\CSD\Train\Snow",
        target_dir=r"E:\restormmer\Restormer\data\CSD\Train\Gt",
        transform=transform
    )
    print(f"CSD           : {len(csd)} samples")
    datasets.append(csd)

    bsds = PairedFolderDataset(
        input_dir=r"E:\restormmer\Restormer\data\BSDS500\images\train",
        target_dir=r"E:\restormmer\Restormer\data\BSDS500\ground_truth\train",
        transform=transform
    )
    print(f"BSDS500 JPEG  : {len(bsds)} samples")
    datasets.append(bsds)

    # ✅ 데이터 병합 및 로더 생성
    combined_dataset = ConcatDataset(datasets)
    loader = DataLoader(combined_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    # ✅ 모델 및 학습 설정
    model = Restormer().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.L1Loss()
    scaler = GradScaler()

    # ✅ 학습 루프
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

        # ✅ PSNR / SSIM 계산
        psnr_list, ssim_list = [], []
        for pred, gt in zip(preds, targets_all):
            pred_np = np.clip(pred.numpy().transpose(1, 2, 0), 0, 1)
            gt_np = np.clip(gt.numpy().transpose(1, 2, 0), 0, 1)
            psnr_list.append(compute_psnr(gt_np, pred_np, data_range=1.0))
            ssim_list.append(compute_ssim(gt_np, pred_np, multichannel=True, data_range=1.0))

        avg_psnr = np.mean(psnr_list)
        avg_ssim = np.mean(ssim_list)
        avg_loss = epoch_loss / len(loader)

        print(f"[Epoch {epoch}] Loss: {avg_loss:.4f} | PSNR: {avg_psnr:.2f} | SSIM: {avg_ssim:.4f}")

        # ✅ 체크포인트 저장 (파일명에 PSNR, SSIM 포함)
        ckpt_name = f"epoch_{epoch}_ssim{avg_ssim:.4f}_psnr{avg_psnr:.2f}.pth"
        ckpt_path = os.path.join(CHECKPOINT_DIR, ckpt_name)
        torch.save(model.state_dict(), ckpt_path)
        print(f"✅ Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()


"""
PowerShell 실행 예시:

$env:PYTHONPATH = "E:/restormmer/Restormer"
python E:/restormmer/Restormer/unified/train_all_tasks.py
"""
