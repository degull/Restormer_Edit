import gc
import torch
gc.collect()
torch.cuda.empty_cache()


import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
from basicsr.models.archs.restormer_arch import Restormer

# ----------------- Dataset -----------------
class CSDDataset(Dataset):
    def __init__(self, snow_dir, gt_dir):
        self.snow_imgs = []
        self.gt_imgs = []
        for fname in sorted(os.listdir(snow_dir)):
            snow = Image.open(os.path.join(snow_dir, fname)).convert("RGB")
            gt = Image.open(os.path.join(gt_dir, fname)).convert("RGB")
            self.snow_imgs.append(transforms.ToTensor()(snow))
            self.gt_imgs.append(transforms.ToTensor()(gt))

    def __len__(self):
        return len(self.snow_imgs)

    def __getitem__(self, idx):
        return self.snow_imgs[idx], self.gt_imgs[idx]


# ----------------- Config -----------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 1
EPOCHS = 100
LR = 3e-4
SAVE_DIR = r"E:/restormmer/Restormer/Desnowing/checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)

TRAIN_SNOW_DIR = r"E:/restormmer/Restormer/Desnowing/Datasets/CSD/Train/Snow"
TRAIN_GT_DIR = r"E:/restormmer/Restormer/Desnowing/Datasets/CSD/Train/Gt"
TEST_SNOW_DIR = r"E:/restormmer/Restormer/Desnowing/Datasets/CSD/Test/Snow"
TEST_GT_DIR = r"E:/restormmer/Restormer/Desnowing/Datasets/CSD/Test/Gt"

# ----------------- Evaluation -----------------
def evaluate(model, dataloader):
    model.eval()
    total_psnr = total_ssim = 0.0
    count = 0
    with torch.no_grad():
        for snow, gt in dataloader:
            snow = snow.to(DEVICE)
            gt = gt.to(DEVICE)
            output = model(snow)
            gt_np = gt[0].cpu().numpy().transpose(1, 2, 0)
            out_np = output[0].detach().cpu().numpy().transpose(1, 2, 0)
            psnr = psnr_metric(gt_np, out_np, data_range=1.0)
            ssim = ssim_metric(gt_np, out_np, data_range=1.0, channel_axis=2, win_size=7)
            total_psnr += psnr
            total_ssim += ssim
            count += 1
    avg_psnr = total_psnr / count
    avg_ssim = total_ssim / count
    print(f"✅ [Validation] PSNR: {avg_psnr:.2f} | SSIM: {avg_ssim:.4f}")
    return avg_psnr, avg_ssim

# ----------------- Train -----------------
def main():
    print('---------------- GPU 확인 ----------------')
    print('torch.cuda.is_available():', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('torch.cuda.device_count():', torch.cuda.device_count())
        print('torch.cuda.get_device_name(0):', torch.cuda.get_device_name(0))
        print('Current Device:', torch.cuda.current_device())
    print('-----------------------------------------\n')

    model = Restormer(
        inp_channels=3, out_channels=3, dim=48,
        num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
        heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
        bias=False, LayerNorm_type='BiasFree'
    ).to(DEVICE)

    criterion = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    train_ds = CSDDataset(TRAIN_SNOW_DIR, TRAIN_GT_DIR)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    test_ds = CSDDataset(TEST_SNOW_DIR, TEST_GT_DIR)
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        loop = tqdm(train_dl, desc=f"Training Epoch {epoch}/{EPOCHS}", leave=False)

        for snow, gt in loop:
            snow, gt = snow.to(DEVICE), gt.to(DEVICE)
            optimizer.zero_grad()
            output = model(snow)
            loss = criterion(output, gt)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")

        print(f"[Epoch {epoch}] Train Loss: {epoch_loss / len(train_dl):.6f}")
        evaluate(model, test_dl)
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"epoch_{epoch}.pth"))

# ----------------- Main -----------------
if __name__ == "__main__":
    main()



# powershell
#$env:PYTHONPATH="E:/restormmer/Restormer"
#python E:/restormmer/Restormer/Desnowing/train_desnowing.py
