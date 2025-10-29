# ==========================================================
# Utilities
# ==========================================================
import random
import numpy as np
from PIL import Image
import torch

class Utils:
    @staticmethod
    def set_seed(seed: int = 1337):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    @staticmethod
    def imread(path: str) -> Image.Image:
        return Image.open(path).convert("RGB")

    @staticmethod
    def pil_to_tensor(img: Image.Image) -> torch.Tensor:
        arr = np.array(img).astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    @staticmethod
    def tensor_to_pil(t: torch.Tensor) -> Image.Image:
        t = t.detach().clamp(0, 1)
        arr = (t.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(arr)

    @staticmethod
    def bicubic_downsample(img: Image.Image, scale: int) -> Image.Image:
        w, h = img.size
        return img.resize((w // scale, h // scale), Image.BICUBIC)