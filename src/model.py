# ==========================================================
# Model
# ==========================================================

import torch
import torch.nn as nn

class ResCatBlock(nn.Module):
    def __init__(self, nf: int):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, nf, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(nf, nf, kernel_size=3, padding=1)
        self.reduce = nn.Conv2d(nf * 2, nf, kernel_size=1)  # torch.cat()으로 2배가 된 채널을 다시 원래 크기로 줄이는 1x1 합성곱 층

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        cat = torch.cat([x, out], dim=1)
        lff = self.reduce(cat)
        return lff + x

class ESRPCB(nn.Module):
    def __init__(self, in_ch: int = 4, nf: int = 64, num_blocks: int = 16, scale: int = 4):
        super().__init__()
        #self.scale = scale
        self.sfe = nn.Conv2d(in_ch, nf, kernel_size=3, padding=1)
        self.body = nn.Sequential(*[ResCatBlock(nf) for _ in range(num_blocks)])
        self.upconv = nn.Conv2d(nf, nf * (scale ** 2), kernel_size=3, padding=1)
        self.ps = nn.PixelShuffle(scale)
        self.tail = nn.Conv2d(nf, 3, kernel_size=3, padding=1)
        # init
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        f0 = self.sfe(x_cat)
        f = self.body(f0)
        f = f + f0
        up = self.ps(self.upconv(f))
        out = torch.sigmoid(self.tail(up))
        return out