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

ALLOWED_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# ----------------- Dataset -----------------
class CSDDataset(Dataset):
    """
    Snow / Gt 폴더에서 stem(파일명-확장자) 기준으로 페어링.
    이미지는 __getitem__에서 여는 '지연 로딩'.
    """
    def __init__(self, snow_dir, gt_dir, resize_to=(256, 256)):
        self.transform = transforms.Compose([
            transforms.Resize(resize_to),
            transforms.ToTensor()
        ])

        snow_files = [f for f in os.listdir(snow_dir)
                      if os.path.splitext(f)[1].lower() in ALLOWED_EXT]
        snow_files = sorted(snow_files)

        gt_index = {}
        for f in os.listdir(gt_dir):
            if os.path.splitext(f)[1].lower() in ALLOWED_EXT:
                stem = os.path.splitext(f)[0]
                gt_index[stem] = os.path.join(gt_dir, f)

        self.pairs = []
        missing = 0
        for f in snow_files:
            stem = os.path.splitext(f)[0]
            gt_path = gt_index.get(stem)
            if gt_path is None:
                missing += 1
                continue
            self.pairs.append((os.path.join(snow_dir, f), gt_path))

        print(f"[CSDDataset] snow_total={len(snow_files)}, paired={len(self.pairs)}, missing_gt={missing}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        snow_path, gt_path = self.pairs[idx]
        snow = Image.open(snow_path).convert("RGB")
        gt   = Image.open(gt_path).convert("RGB")
        return self.transform(snow), self.transform(gt)

# ----------------- Config -----------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 1
EPOCHS = 100
LR = 3e-4
SAVE_DIR = r"E:/restormmer/Restormer/Desnowing/checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)

TRAIN_SNOW_DIR = r"E:/restormmer/Restormer/Desnowing/Datasets/CSD/Train/Snow"
TRAIN_GT_DIR   = r"E:/restormmer/Restormer/Desnowing/Datasets/CSD/Train/Gt"
TEST_SNOW_DIR  = r"E:/restormmer/Restormer/Desnowing/Datasets/CSD/Test/Snow"
TEST_GT_DIR    = r"E:/restormmer/Restormer/Desnowing/Datasets/CSD/Test/Gt"

# ----------------- Evaluation -----------------
def evaluate(model, dataloader):
    model.eval()
    total_psnr = 0.0
    total_ssim = 0.0
    count = 0
    with torch.no_grad():
        for snow, gt in tqdm(dataloader, desc="[Eval]", leave=False):
            snow = snow.to(DEVICE)
            gt   = gt.to(DEVICE)
            out  = model(snow)

            # 배치 평균
            b = gt.size(0)
            for i in range(b):
                gt_np  = gt[i].detach().cpu().numpy().transpose(1, 2, 0)
                out_np = out[i].detach().cpu().numpy().transpose(1, 2, 0)
                gt_np  = np.clip(gt_np,  0, 1)
                out_np = np.clip(out_np, 0, 1)
                total_psnr += psnr_metric(gt_np, out_np, data_range=1.0)
                total_ssim += ssim_metric(gt_np, out_np, data_range=1.0, channel_axis=2, win_size=7)
                count += 1

    if count == 0:
        print("⚠️ [Validation] no samples")
        return 0.0, 0.0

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

    torch.backends.cudnn.benchmark = True

    model = Restormer(
        inp_channels=3, out_channels=3, dim=48,
        num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
        heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
        bias=False, LayerNorm_type='BiasFree'
    ).to(DEVICE)

    criterion = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    train_ds = CSDDataset(TRAIN_SNOW_DIR, TRAIN_GT_DIR, resize_to=(256, 256))
    test_ds  = CSDDataset(TEST_SNOW_DIR,  TEST_GT_DIR,  resize_to=(256, 256))
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=True, persistent_workers=False)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=0, pin_memory=True, persistent_workers=False)

    if len(train_ds) == 0:
        print("❌ train set is empty. Check TRAIN_SNOW_DIR / TRAIN_GT_DIR and filenames.")
        return
    if len(test_ds) == 0:
        print("❌ test set is empty. Check TEST_SNOW_DIR / TEST_GT_DIR and filenames.")
        return

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0

        loop = tqdm(train_dl, desc=f"[Train] Epoch {epoch}/{EPOCHS}", leave=False)
        for snow, gt in loop:
            snow, gt = snow.to(DEVICE), gt.to(DEVICE)
            optimizer.zero_grad()
            out = model(snow)
            loss = criterion(out, gt)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / max(1, len(train_dl))
        print(f"[Epoch {epoch:03d}] Train Loss: {avg_loss:.6f}")

        # Validation (평균 PSNR/SSIM 반환)
        avg_psnr, avg_ssim = evaluate(model, test_dl)

        # 체크포인트 이름에 SSIM/PSNR 포함해 저장
        ckpt_name = f"epoch_{epoch}_ssim{avg_ssim:.4f}_psnr{avg_psnr:.2f}.pth"
        ckpt_path = os.path.join(SAVE_DIR, ckpt_name)
        torch.save(model.state_dict(), ckpt_path)
        print(f"💾 Saved: {ckpt_path}")

# ----------------- Main -----------------
if __name__ == "__main__":
    main()



# powershell
# $env:PYTHONPATH="E:/restormmer/Restormer"
# python E:/restormmer/Restormer/Desnowing/train_desnowing.py
