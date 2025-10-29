# ==========================================================
# Edges
# ==========================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

try:
    import cv2 # type: ignore
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

class EdgeExtractor(nn.Module):
    def __init__(self, method: str = "canny", canny_low: int = 100, canny_high: int = 200):
        super().__init__()
        method = method.lower()
        assert method in {"canny", "sobel"}
        self.method = method
        self.canny_low = int(canny_low)
        self.canny_high = int(canny_high)
        # Sobel kernels
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer("sobel_kx", kx.view(1, 1, 3, 3))
        self.register_buffer("sobel_ky", ky.view(1, 1, 3, 3))


    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,3,H,W) in [0,1] -> edges (B,1,H,W) in [0,1]"""
        if self.method == "sobel":
            gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
            gx = F.conv2d(gray, self.sobel_kx, padding=1)
            gy = F.conv2d(gray, self.sobel_ky, padding=1)
            mag = torch.sqrt(gx * gx + gy * gy + 1e-12)
            mag = (mag - mag.amin(dim=(2, 3), keepdim=True)) / (
            mag.amax(dim=(2, 3), keepdim=True) - mag.amin(dim=(2, 3), keepdim=True) + 1e-12
            )
            return mag
        else:
            if not _HAS_CV2:
                raise RuntimeError("OpenCV is required for Canny. Install with `pip install opencv-python` or use --variant sobel.")
            b, _, _, _ = x.shape
            edges = []
            for i in range(b):
                img = (x[i].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                e = cv2.Canny(gray, self.canny_low, self.canny_high)
                e = torch.from_numpy(e).float() / 255.0
                edges.append(e.unsqueeze(0))
            return torch.stack(edges, dim=0)