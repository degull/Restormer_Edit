# 전체테스트
import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
from glob import glob
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim
from basicsr.models.archs.restormer_arch import Restormer
from contextlib import nullcontext

ALLOWED_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# ---------- Datasets ----------
class PairedFolderDataset(Dataset):
    """
    입력/정답 폴더를 재귀 탐색해서 stem 일치로 쌍을 만든다.
    """
    def __init__(self, input_dir, target_dir, transform):
        self.transform = transform

        input_paths = sorted(glob(os.path.join(input_dir, "**", "*.*"), recursive=True))
        input_paths = [p for p in input_paths if os.path.splitext(p)[1].lower() in ALLOWED_EXT]

        # 타겟 파일을 stem -> path로 인덱스
        target_paths_all = sorted(glob(os.path.join(target_dir, "**", "*.*"), recursive=True))
        target_paths_all = [p for p in target_paths_all if os.path.splitext(p)[1].lower() in ALLOWED_EXT]
        target_by_stem = {os.path.splitext(os.path.basename(p))[0]: p for p in target_paths_all}

        self.input_paths, self.target_paths = [], []
        missing = 0
        for ip in input_paths:
            stem = os.path.splitext(os.path.basename(ip))[0]
            gt = target_by_stem.get(stem, None)
            if gt is not None:
                self.input_paths.append(ip)
                self.target_paths.append(gt)
            else:
                missing += 1

        print(f"↪ PairedFolderDataset @'{os.path.basename(input_dir)}': "
              f"inputs={len(input_paths)}, paired={len(self.input_paths)}, missing_gt={missing}")

    def __len__(self):
        return len(self.input_paths)

    def __getitem__(self, idx):
        inp = Image.open(self.input_paths[idx]).convert("RGB")
        tgt = Image.open(self.target_paths[idx]).convert("RGB")
        return self.transform(inp), self.transform(tgt)


class PairedCSVDataset(Dataset):
    """
    CSV에서 (dist_img, ref_img) 컬럼 또는 앞의 2컬럼을 읽어 쌍 구성.
    """
    def __init__(self, csv_path, transform):
        self.transform = transform
        df = pd.read_csv(csv_path)
        if {"dist_img", "ref_img"}.issubset(df.columns):
            self.paths = df[["dist_img", "ref_img"]].values.tolist()
        else:
            self.paths = df.iloc[:, :2].values.tolist()

        # 존재하는 파일만 필터링
        before = len(self.paths)
        self.paths = [(a, b) for a, b in self.paths if os.path.exists(a) and os.path.exists(b)]
        print(f"↪ PairedCSVDataset '{os.path.basename(csv_path)}': "
              f"rows={before}, usable_pairs={len(self.paths)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        a, b = self.paths[idx]
        inp = Image.open(a).convert("RGB")
        tgt = Image.open(b).convert("RGB")
        return self.transform(inp), self.transform(tgt)


class PairedListDataset(Dataset):
    """
    TXT 목록에서 (input, target) 경로 쌍을 읽는다.
    - 한 줄 형식 예시
      E:/.../blur/level_1/abcd.png  E:/.../gt/abcd.png
      E:/.../blur/level_1/abcd.png, E:/.../gt/abcd.png
    - 상대경로면 txt 파일이 있는 디렉토리를 기준으로 해석.
    - 주석(#) 라인은 무시.
    """
    def __init__(self, list_path, transform):
        self.transform = transform
        base_dir = os.path.dirname(list_path)
        pairs = []
        skipped = 0

        with open(list_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]

        for ln in lines:
            parts = [p.strip().strip('"').strip("'") for p in (ln.split(",") if "," in ln else ln.split())]
            if len(parts) < 2:
                skipped += 1
                continue
            a, b = parts[0], parts[1]
            if not os.path.isabs(a):
                a = os.path.normpath(os.path.join(base_dir, a))
            if not os.path.isabs(b):
                b = os.path.normpath(os.path.join(base_dir, b))
            if os.path.exists(a) and os.path.exists(b):
                pairs.append((a, b))
            else:
                skipped += 1

        if skipped > 0:
            print(f"↪ PairedListDataset '{os.path.basename(list_path)}': skipped={skipped}")
        if len(pairs) == 0:
            raise FileNotFoundError(f"No valid pairs in {list_path}")

        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        a, b = self.pairs[idx]
        inp = Image.open(a).convert("RGB")
        tgt = Image.open(b).convert("RGB")
        return self.transform(inp), self.transform(tgt)


# ---------- Eval ----------
def evaluate_model(model, dataloader, device):
    if len(dataloader.dataset) == 0:
        return None, None  # 빈 셋은 NaN 대신 (None, None)

    model.eval()
    psnr_list, ssim_list = [], []

    # device-aware autocast
    autocast_ctx = torch.cuda.amp.autocast() if device.type == "cuda" else nullcontext()

    with torch.no_grad():
        for inp, tgt in tqdm(dataloader, leave=False):
            inp, tgt = inp.to(device), tgt.to(device)
            with autocast_ctx:
                out = model(inp)

            # B=1 가정 (필요시 일반화 가능)
            pred_np = out.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
            gt_np   = tgt.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            pred_np = np.clip(pred_np, 0, 1)
            gt_np   = np.clip(gt_np, 0, 1)

            psnr_list.append(compute_psnr(gt_np, pred_np, data_range=1.0))
            ssim_list.append(compute_ssim(gt_np, pred_np, channel_axis=2, data_range=1.0))

    return float(np.mean(psnr_list)), float(np.mean(ssim_list))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = r"E:\restormmer\checkpoints\train_all_tasks_equal_160\epoch_87_ssim0.9705_psnr40.97.pth"

    model = Restormer().to(device)
    # 안전한 로드(신규 PyTorch: weights_only=True, 구버전 호환)
    try:
        state = torch.load(ckpt, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(ckpt, map_location=device)

    # 만약 저장 형태가 {"params": ...} 식이라면 처리
    if isinstance(state, dict) and "params" in state and not any(k.startswith("encoder") or k.startswith("body") for k in state.keys()):
        state = state["params"]

    model.load_state_dict(state)
    print(f"✅ Loaded model from {ckpt}")

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])

    # ── 경로(질문에서 제공한 KADID separate) ─────────────────────────
    KADID_SEP_ROOT = r"E:\restormmer\Restormer\data\kadid_seperate"
    KADID_GAUSS_TXT   = os.path.join(KADID_SEP_ROOT, r"gaussian\pairs_gaussian.txt")
    KADID_IMPULSE_TXT = os.path.join(KADID_SEP_ROOT, r"impulse noise\pairs_impulse.txt")
    KADID_WHITE_TXT   = os.path.join(KADID_SEP_ROOT, r"white noise\pairs_white.txt")
    # ────────────────────────────────────────────────────────────────

    # 각 데이터셋 설정 (SIDD는 CSV 권장)
    test_sets = {
        "Rain100H": PairedFolderDataset(
            r"E:/restormmer/Restormer/data/rain100H/test/rain",
            r"E:/restormmer/Restormer/data/rain100H/test/norain", transform),
        "Rain100L": PairedFolderDataset(
            r"E:/restormmer/Restormer/data/rain100L/test/rain",
            r"E:/restormmer/Restormer/data/rain100L/test/norain", transform),
        "HIDE": PairedFolderDataset(
            r"E:/restormmer/Restormer/data/HIDE/test",
            r"E:/restormmer/Restormer/data/HIDE/GT", transform),
        # 🔽 SIDD는 CSV 페어 사용(추천)
        "SIDD": PairedCSVDataset(
            r"E:/restormmer/Restormer/data/SIDD/sidd_test_pairs.csv", transform),
        "CSD": PairedFolderDataset(
            r"E:/restormmer/Restormer/data/CSD/Test/Snow",
            r"E:/restormmer/Restormer/data/CSD/Test/Gt", transform),
        # BSD500/LIVE1/Classic5의 JPEG-AR: 파일명 매칭이 다를 수 있으니 확인 필수
        "BSD500": PairedFolderDataset(
            r"E:/restormmer/Restormer/data/BSD500/images/test",
            r"E:/restormmer/Restormer/data/BSD500/refimgs", transform),
        "Classic5": PairedFolderDataset(
            r"E:/restormmer/Restormer/data/classic5/gray/qf_10",
            r"E:/restormmer/Restormer/data/classic5/refimgs", transform),
        "LIVE1": PairedFolderDataset(
            r"E:/restormmer/Restormer/data/LIVE1/qf_10",
            r"E:/restormmer/Restormer/data/LIVE1/refimgs", transform),

        # ✅ 추가: KADID separate (TXT 페어)
        "KADID-GaussianBlur": PairedListDataset(KADID_GAUSS_TXT, transform) if os.path.isfile(KADID_GAUSS_TXT) else None,
        "KADID-ImpulseNoise": PairedListDataset(KADID_IMPULSE_TXT, transform) if os.path.isfile(KADID_IMPULSE_TXT) else None,
        "KADID-WhiteNoise"  : PairedListDataset(KADID_WHITE_TXT, transform) if os.path.isfile(KADID_WHITE_TXT) else None,
    }

    print("\n🔍 Evaluation Results:")
    for name, dataset in test_sets.items():
        if dataset is None:
            print(f"{name:<18} | (skip) list file missing")
            continue

        n = len(dataset)
        if n == 0:
            print(f"{name:<18} | (skip) no paired samples found — check paths/extensions/filenames")
            continue

        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)
        psnr, ssim = evaluate_model(model, loader, device)
        if psnr is None:
            print(f"{name:<18} | (skip) empty loader")
        else:
            print(f"{name:<18} | PSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}")


if __name__ == "__main__":
    main()




# $env:PYTHONPATH = "E:/restormmer/Restormer"
# python E:/restormmer/Restormer/unified/test_all_task.py

# SOTS 추가
""" 
import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
from glob import glob
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim
from basicsr.models.archs.restormer_arch import Restormer

ALLOWED_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# ---------- Datasets ----------
class SOTSDataset(torch.utils.data.Dataset):
    def __init__(self, hazy_dir, clear_dir, transform):
        self.hazy_paths = sorted([
            os.path.join(hazy_dir, f)
            for f in os.listdir(hazy_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])
        self.clear_dir = clear_dir
        self.transform = transform

    def __len__(self):
        return len(self.hazy_paths)

    def __getitem__(self, idx):
        hazy_path = self.hazy_paths[idx]
        fname = os.path.basename(hazy_path)

        # hazy 파일명: 1400_1.png → GT 파일명: 1400.png
        base = fname.split("_")[0] + ".png"
        clear_path = os.path.join(self.clear_dir, base)

        if not os.path.exists(clear_path):
            raise FileNotFoundError(f"GT 파일이 없음 (입력: {hazy_path}, 예상 GT: {clear_path})")

        hazy = Image.open(hazy_path).convert("RGB")
        clear = Image.open(clear_path).convert("RGB")

        return self.transform(hazy), self.transform(clear)



class PairedCSVDataset(Dataset):

    def __init__(self, csv_path, transform):
        self.transform = transform
        df = pd.read_csv(csv_path)
        if {"dist_img", "ref_img"}.issubset(df.columns):
            self.paths = df[["dist_img", "ref_img"]].values.tolist()
        else:
            self.paths = df.iloc[:, :2].values.tolist()

        # 존재하는 파일만 필터링
        before = len(self.paths)
        self.paths = [(a, b) for a, b in self.paths if os.path.exists(a) and os.path.exists(b)]
        print(f"↪ PairedCSVDataset '{os.path.basename(csv_path)}': "
              f"rows={before}, usable_pairs={len(self.paths)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        a, b = self.paths[idx]
        inp = Image.open(a).convert("RGB")
        tgt = Image.open(b).convert("RGB")
        return self.transform(inp), self.transform(tgt)

# ---------- Eval ----------
def evaluate_model(model, dataloader, device):
    if len(dataloader.dataset) == 0:
        return None, None  # 빈 셋은 NaN 대신 (None, None)

    model.eval()
    psnr_list, ssim_list = [], []
    with torch.no_grad():
        for inp, tgt in tqdm(dataloader, leave=False):
            inp, tgt = inp.to(device), tgt.to(device)
            with torch.amp.autocast("cuda"):
                out = model(inp)

            pred_np = out.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
            gt_np   = tgt.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            pred_np = np.clip(pred_np, 0, 1)
            gt_np   = np.clip(gt_np, 0, 1)

            psnr_list.append(compute_psnr(gt_np, pred_np, data_range=1.0))
            ssim_list.append(compute_ssim(gt_np, pred_np, channel_axis=2, data_range=1.0))

    return float(np.mean(psnr_list)), float(np.mean(ssim_list))

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = r"E:\restormmer\checkpoints\train_all_tasks_equal_160\epoch_87_ssim0.9705_psnr40.97.pth"

    model = Restormer().to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state)
    print(f"✅ Loaded model from {ckpt}")

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])

    # 각 데이터셋 설정 (SIDD는 CSV 권장)
    test_sets = {
        "SOTS-indoor": SOTSDataset(
            r"E:\restormer+volterra\data\SOTS\indoor\hazy",
            r"E:\restormer+volterra\data\SOTS\indoor\clear",
            transform
        ),
        "SOTS-outdoor": SOTSDataset(
            r"E:\restormer+volterra\data\SOTS\outdoor\hazy", 
            r"E:\restormer+volterra\data\SOTS\outdoor\clear",
            transform
        )
    }

    print("\n🔍 Evaluation Results:")
    for name, dataset in test_sets.items():
        n = len(dataset)
        if n == 0:
            print(f"{name:<10} | (skip) no paired samples found — check paths/extensions/filenames")
            continue
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)
        psnr, ssim = evaluate_model(model, loader, device)
        if psnr is None:
            print(f"{name:<10} | (skip) empty loader")
        else:
            print(f"{name:<10} | PSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}")

if __name__ == "__main__":
    main() 
 """