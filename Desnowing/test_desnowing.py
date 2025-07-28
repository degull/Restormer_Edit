import os
import torch
from torchvision import transforms
from PIL import Image
from basicsr.models.archs.restormer_arch import Restormer
from tqdm import tqdm
import numpy as np


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TEST_SNOW_DIR = r"E:/restormmer/Restormer/Desnowing/Datasets/CSD/Test/Snow"
RESULT_DIR = r"E:/restormmer/Restormer/Desnowing/results/CSD"
MODEL_PATH = r"E:/restormmer/Restormer/Desnowing/checkpoints/epoch_100.pth"  # 마지막 pth 경로
os.makedirs(RESULT_DIR, exist_ok=True)

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])


def inference():
    model = Restormer(inp_channels=3, out_channels=3, dim=48,
                      num_blocks=[4,6,6,8], num_refinement_blocks=4,
                      heads=[1,2,4,8], ffn_expansion_factor=2.66,
                      bias=False, LayerNorm_type='BiasFree').to(DEVICE)

    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    files = sorted(os.listdir(TEST_SNOW_DIR))

    with torch.no_grad():
        for f in tqdm(files, desc="Desnowing Inference"):
            img_path = os.path.join(TEST_SNOW_DIR, f)
            img = Image.open(img_path).convert("RGB")
            img_tensor = transform(img).unsqueeze(0).to(DEVICE)

            output = model(img_tensor)
            out_img = output[0].detach().cpu().numpy().transpose(1, 2, 0)
            out_img = (out_img * 255).clip(0, 255).astype('uint8')
            out_pil = Image.fromarray(out_img)
            out_pil.save(os.path.join(RESULT_DIR, f))

    print(f"\n✅ 복원 완료 → {RESULT_DIR}")


if __name__ == "__main__":
    inference()
