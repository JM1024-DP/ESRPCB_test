# ==========================================================
# Trainer
# ==========================================================

import os
import torch
import torch.nn as nn
from config import ESRPCBConfig
from model import ESRPCB
from utility import Utils
from dataclasses import asdict
from dataset import DataLoader
from metrics import Metrics

class Trainer:
    def __init__(self, cfg: ESRPCBConfig):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Utils.set_seed(cfg.seed)
        self.model = ESRPCB(in_ch=4, nf=cfg.nf, num_blocks=cfg.num_blocks, scale=cfg.scale).to(self.device)
        self.criterion = nn.MSELoss()
        self.optim = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8)
        self.step_decay_interval = 100_000
        self.global_step = 0
        self.best_psnr = 0.0
        os.makedirs(cfg.save_dir, exist_ok=True)

    def step_lr_if_needed(self):
        self.global_step += 1
        if self.global_step % self.step_decay_interval == 0:
            for g in self.optim.param_groups:
                g['lr'] *= 0.5

    def save_ckpt(self, epoch: int, is_best: bool):
        ckpt = {
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'best_psnr': self.best_psnr,
            'config': asdict(self.cfg),
        }
        torch.save(ckpt, os.path.join(self.cfg.save_dir, 'last.pt'))
        if is_best:
            torch.save(ckpt, os.path.join(self.cfg.save_dir, 'best.pt'))

    @staticmethod
    def _save_samples(sr: torch.Tensor, hr: torch.Tensor, step_dir: str, max_samples: int = 8):
        os.makedirs(step_dir, exist_ok=True)
        n = min(sr.size(0), max_samples)
        for i in range(n):
            Utils.tensor_to_pil(sr[i]).save(os.path.join(step_dir, f"sr_{i}.png"))
            Utils.tensor_to_pil(hr[i]).save(os.path.join(step_dir, f"hr_{i}.png"))

    def fit(self, train_loader: DataLoader, val_loader: DataLoader):
        for epoch in range(1, self.cfg.epochs + 1):
            # ----- train -----
            self.model.train()
            running = 0.0
            for x_cat, hr in train_loader:
                x_cat, hr = x_cat.to(self.device), hr.to(self.device)
                sr = self.model(x_cat)
                loss = self.criterion(sr, hr)
                self.optim.zero_grad()
                loss.backward()
                self.optim.step()
                running += loss.item() * x_cat.size(0)
                self.step_lr_if_needed()
            avg_loss = running / max(1, len(train_loader.dataset))

            # ----- validate -----
            self.model.eval()
            v_psnr = 0.0
            v_ssim = 0.0
            n = 0
            with torch.no_grad():
                for x_cat, hr in val_loader:
                    x_cat, hr = x_cat.to(self.device), hr.to(self.device)
                    sr = self.model(x_cat)
                    v_psnr += Metrics.psnr(sr, hr) * x_cat.size(0)
                    v_ssim += Metrics.ssim(sr, hr) * x_cat.size(0)
                    n += x_cat.size(0)
                v_psnr /= max(1, n)
                v_ssim /= max(1, n)

            print(f"Epoch {epoch}/{self.cfg.epochs} | loss {avg_loss:.6f} | PSNR {v_psnr:.3f} | SSIM {v_ssim:.4f}")
            is_best = v_psnr > self.best_psnr
            if is_best:
                self.best_psnr = v_psnr
            self.save_ckpt(epoch, is_best)
            # save sample images using last val batch
            try:
                sample_dir = os.path.join(self.cfg.save_dir, f"samples_epoch_{epoch}")
                Trainer._save_samples(sr, hr, sample_dir)
            except Exception:
                pass
