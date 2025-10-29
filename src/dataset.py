# ==========================================================
# Dataset / DataModule
# ==========================================================

import os
import random
from typing import Optional, Tuple
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from edges import EdgeExtractor
from config import ESRPCBConfig
from utility import Utils

class SRPaths:
    def __init__(self, lr_root: Optional[str], hr_root: str):
        self.lr_root = lr_root
        self.hr_root = hr_root

class SRDataset(Dataset):
    def __init__(self, paths: SRPaths, scale: int = 4, patch_size: int = 196, edge_extractor: Optional[EdgeExtractor] = None):
        super().__init__()
        self.lr_root = paths.lr_root
        self.hr_root = paths.hr_root
        self.scale = scale
        self.patch_size = patch_size
        self.files = sorted([f for f in os.listdir(self.hr_root) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))])
        self.edge = edge_extractor


    def __len__(self):
        return len(self.files)


    def _random_crop_pair(self, lr: Image.Image, hr: Image.Image) -> Tuple[Image.Image, Image.Image]:
        if self.patch_size is None:
            return lr, hr
        ps = self.patch_size
        lr_w, lr_h = lr.size
        hr_w, hr_h = hr.size
        assert hr_w == lr_w * self.scale and hr_h == lr_h * self.scale
        x = random.randint(0, lr_w - ps // self.scale)
        y = random.randint(0, lr_h - ps // self.scale)
        lr_crop = lr.crop((x, y, x + ps // self.scale, y + ps // self.scale))
        hr_crop = hr.crop((x * self.scale, y * self.scale, (x + ps // self.scale) * self.scale, (y + ps // self.scale) * self.scale))
        return lr_crop, hr_crop


    def __getitem__(self, idx: int):
        fname = self.files[idx]
        hr_img = Utils.imread(os.path.join(self.hr_root, fname))
        if self.lr_root is None:
            lr_img = Utils.bicubic_downsample(hr_img, self.scale)
        else:
            lr_path = os.path.join(self.lr_root, fname)
            if not os.path.exists(lr_path):
                base, _ = os.path.splitext(fname)
                candidates = [base + ext for ext in [".png", ".jpg", ".jpeg", ".bmp"]]
                lr_path = next((os.path.join(self.lr_root, c) for c in candidates if os.path.exists(os.path.join(self.lr_root, c))), None)
                if lr_path is None:
                    raise FileNotFoundError(f"LR counterpart not found for {fname}")
            lr_img = Utils.imread(lr_path)
        lr_img, hr_img = self._random_crop_pair(lr_img, hr_img)
        lr = Utils.pil_to_tensor(lr_img)
        hr = Utils.pil_to_tensor(hr_img)
        with torch.no_grad():
            e = self.edge(lr.unsqueeze(0)).squeeze(0)
        x_cat = torch.cat([lr, e], dim=0)
        return x_cat, hr


class SRDataModule:
    def __init__(self, cfg: ESRPCBConfig):
        self.cfg = cfg
        self.edge = EdgeExtractor(cfg.variant, cfg.canny_low, cfg.canny_high)


    def loaders(self):
        train_paths = SRPaths(self.cfg.train_lr, self.cfg.train_hr)
        val_paths = SRPaths(self.cfg.val_lr, self.cfg.val_hr or self.cfg.train_hr)
        train_ds = SRDataset(train_paths, scale=self.cfg.scale, patch_size=self.cfg.patch, edge_extractor=self.edge)
        val_ds = SRDataset(val_paths, scale=self.cfg.scale, patch_size=self.cfg.patch, edge_extractor=self.edge)
        train_loader = DataLoader(train_ds, batch_size=self.cfg.batch_size, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=self.cfg.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        return train_loader, val_loader