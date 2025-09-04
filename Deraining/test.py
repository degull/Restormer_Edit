# E:/Restormer/Deraining/test.py
import os
import argparse
from glob import glob
from natsort import natsorted
from PIL import Image
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim

from basicsr.models.archs.restormer_arch import Restormer

ALLOWED_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def load_img(path):
    return np.float32(Image.open(path).convert("RGB")) / 255.0


def save_img(path, arr01):
    arr = (np.clip(arr01, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(arr).save(path)


def load_checkpoint_safely(model: nn.Module, ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "params" in ckpt:
        state = ckpt["params"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[INFO] weights 로드 완료: {ckpt_path}")
    if missing:
        print("       missing:", missing[:5], "..." if len(missing) > 5 else "")
    if unexpected:
        print("       unexpected:", unexpected[:5], "..." if len(unexpected) > 5 else "")


def build_model():
    return Restormer(
        inp_channels=3,
        out_channels=3,
        dim=48,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type='BiasFree'
    )


def collect_pairs(inp_dir, gt_dir):
    files = natsorted([p for p in glob(os.path.join(inp_dir, "*"))
                       if os.path.splitext(p)[1].lower() in ALLOWED_EXT])
    pairs = []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        gt_path = None
        for ext in ALLOWED_EXT:
            cand = os.path.join(gt_dir, stem + ext)
            if os.path.exists(cand):
                gt_path = cand
                break
        if gt_path is not None:
            pairs.append((f, gt_path))
    return pairs


def run_dataset(model, device, inp_dir, gt_dir, out_dir=None, save_images=False, per_image_log=True):
    pairs = collect_pairs(inp_dir, gt_dir)
    if len(pairs) == 0:
        print(f"[WARN] 페어 없음 → inp:{inp_dir} / gt:{gt_dir}")
        return None, None, 0

    if save_images and out_dir:
        os.makedirs(out_dir, exist_ok=True)

    psnrs, ssims = [], []
    factor = 8

    model.eval()
    with torch.no_grad():
        for i, (inp_path, gt_path) in enumerate(pairs, 1):
            img_in = load_img(inp_path)
            ten = torch.from_numpy(img_in).permute(2, 0, 1).unsqueeze(0).to(device)

            # pad to /8
            h, w = ten.shape[2], ten.shape[3]
            H, W = ((h + factor) // factor) * factor, ((w + factor) // factor) * factor
            padh, padw = H - h, W - w
            ten_pad = F.pad(ten, (0, padw, 0, padh), mode="reflect")

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(ten_pad)
            out = out[:, :, :h, :w]
            out_np = np.clip(out.squeeze(0).detach().cpu().permute(1, 2, 0).numpy(), 0, 1)

            # GT load (resize if mismatch)
            gt = load_img(gt_path)
            if gt.shape != out_np.shape:
                gt = np.array(Image.fromarray((gt * 255).astype(np.uint8)).resize(
                    (out_np.shape[1], out_np.shape[0]), Image.BICUBIC)) / 255.0

            psnr = compute_psnr(gt, out_np, data_range=1.0)
            ssim = compute_ssim(gt, out_np, channel_axis=2, data_range=1.0)
            psnrs.append(psnr)
            ssims.append(ssim)

            if per_image_log:
                name = os.path.basename(inp_path)
                print(f"  - {i:04d}/{len(pairs)} {name:30s} | PSNR {psnr:6.2f} dB | SSIM {ssim:1.4f}")

            if save_images and out_dir:
                save_img(os.path.join(out_dir, os.path.splitext(os.path.basename(inp_path))[0] + ".png"), out_np)

    return float(np.mean(psnrs)), float(np.mean(ssims)), len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_root", type=str, default="./Datasets",
                    help="root containing test/<dataset>/{rain|input} and {norain|gt|target}")
    ap.add_argument("--results_root", type=str, default="./results", help="where to save images if --save_images")
    ap.add_argument("--weights", type=str, required=True)
    ap.add_argument("--datasets", nargs="*", default=["rain100H", "rain100L"])
    ap.add_argument("--save_images", action="store_true", help="save restored images")
    # 기본값을 True로 바꿔서 이미지별 PSNR/SSIM이 바로 보이도록
    ap.add_argument("--per_image", dest="per_image", action="store_true", help="print per-image PSNR/SSIM")
    ap.add_argument("--no-per_image", dest="per_image", action="store_false", help="do not print per-image PSNR/SSIM")
    ap.set_defaults(per_image=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)
    load_checkpoint_safely(model, args.weights, device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    print("[INFO] 탐색된 데이터셋:", ", ".join(args.datasets))
    summary = []

    total_images = 0
    total_psnr_sum = 0.0
    total_ssim_sum = 0.0

    for ds in args.datasets:
        # 표준 경로: test/<dataset>/rain, test/<dataset>/norain
        inp_dir = os.path.join(args.input_root, "test", ds, "rain")
        gt_dir = os.path.join(args.input_root, "test", ds, "norain")
        # HIDE 같은 경우 input/GT일 수 있음 → 자동 대체
        if not os.path.isdir(inp_dir):
            alt = os.path.join(args.input_root, "test", ds, "input")
            if os.path.isdir(alt):
                inp_dir = alt
        if not os.path.isdir(gt_dir):
            for altname in ["gt", "GT", "target", "refimgs", "ref", "norain"]:
                cand = os.path.join(args.input_root, "test", ds, altname)
                if os.path.isdir(cand):
                    gt_dir = cand
                    break

        print(f"\n[DATASET] {ds}")
        print(f"  - input : {inp_dir}")
        print(f"  - gt    : {gt_dir}")

        out_dir = os.path.join(args.results_root, ds) if args.save_images else None
        psnr, ssim, n = run_dataset(model, device, inp_dir, gt_dir, out_dir, args.save_images, args.per_image)
        if psnr is None:
            print(f"[INFO] {ds}: 평가 불가(페어 없음)")
            summary.append((ds, None, None, 0))
            continue

        print(f"[INFO] {ds}: images={n} | PSNR={psnr:.2f} dB | SSIM={ssim:.4f}")
        summary.append((ds, psnr, ssim, n))

        total_images += n
        total_psnr_sum += psnr * n
        total_ssim_sum += ssim * n

    print("\n========== Summary (per dataset) ==========")
    for ds, psnr, ssim, n in summary:
        if psnr is None:
            print(f"{ds:<10} | images: {n:<4} | (no pairs)")
        else:
            print(f"{ds:<10} | images: {n:<4} | PSNR: {psnr:6.2f} dB | SSIM: {ssim:1.4f}")

    if total_images > 0:
        overall_psnr = total_psnr_sum / total_images
        overall_ssim = total_ssim_sum / total_images
        print("\n---------- Overall (weighted by #images) ----------")
        print(f"ALL       | images: {total_images:<4} | PSNR: {overall_psnr:6.2f} dB | SSIM: {overall_ssim:1.4f}")

    if args.save_images:
        print(f"\n✅ 모든 데이터셋 처리 완료. 결과는: {os.path.abspath(args.results_root)}")
    print("==============================================")


if __name__ == "__main__":
    main()
