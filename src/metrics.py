# ==========================================================
# Metrics
# ==========================================================

import math
import torch
import torch.nn.functional as F

class Metrics:
    @staticmethod
    @torch.no_grad()
    def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
        mse = F.mse_loss(pred, target).item()
        if mse == 0:
            return 100.0
        return 10.0 * math.log10(1.0 / mse)


    @staticmethod
    def _gaussian_window(size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(size).float() - (size - 1) / 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        return (g[:, None] @ g[None, :])


    @staticmethod
    @torch.no_grad()
    def ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> float:
        c1 = (0.01 ** 2)
        c2 = (0.03 ** 2)
        b, c, h, w = img1.shape
        window = Metrics._gaussian_window(window_size, sigma).to(img1.device)
        window = window.expand(c, 1, window_size, window_size)
        mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=c)
        mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=c)
        mu1_sq, mu2_sq = mu1 * mu1, mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=c) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=c) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=c) - mu1_mu2
        ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
        return ssim_map.mean().item()