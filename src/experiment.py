# ==========================================================
# Experiment Orchestrator
# ==========================================================

from config import ESRPCBConfig
from dataset import SRDataModule
from trainer import Trainer
try:
    import cv2 # type: ignore
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

class Experiment:
    def __init__(self, cfg: ESRPCBConfig):
        self.cfg = cfg
        self._verify()
        self.data = SRDataModule(cfg)
        self.trainer = Trainer(cfg)

    def _verify(self):
        if self.cfg.variant == 'canny' and not _HAS_CV2:
            raise SystemExit('OpenCV not found. Install with `pip install opencv-python` or use --variant sobel.')

    def run(self):
        train_loader, val_loader = self.data.loaders()
        self.trainer.fit(train_loader, val_loader)