# ==========================================================
# Config
# ==========================================================

from dataclasses import dataclass
from typing import Optional

@dataclass
class ESRPCBConfig:
    # data
    train_lr: Optional[str] = None
    train_hr: str = "./data/train_hr"
    val_lr: Optional[str] = None
    val_hr: Optional[str] = None
    # model
    variant: str = "canny" # 'canny' or 'sobel'
    canny_low: int = 100
    canny_high: int = 200
    scale: int = 4
    nf: int = 64
    num_blocks: int = 16
    # training
    patch: int = 196
    epochs: int = 100
    batch_size: int = 16
    lr: float = 1e-4
    seed: int = 1337
    # logging
    save_dir: str = "./runs"