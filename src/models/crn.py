"""CRN: 2D Conv U-Net 인코더/디코더 + BiLSTM 병목, 유계(bounded) 복소 마스크 출력.

DCCRN-E 계열의 아이디어를 실수 연산으로 단순화한 모델입니다.
입력 특징은 압축 크기 |Y|^c 와 압축 복소수 (|Y|^c · e^{j∠Y})의 실수/허수부 3채널입니다.
출력 복소 마스크 M은 크기를 tanh로 [0, 1)에 제한하고, 위상은 자유롭게 회전할 수 있어
입력 위상을 일부 보정합니다. 복원 스펙트럼은 Y · M 입니다.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .base import STFTModel


class EncoderBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        # 주파수축 stride 2로 해상도를 절반으로, 시간축 해상도는 유지합니다.
        self.conv = nn.Conv2d(cin, cout, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1))
        self.norm = nn.BatchNorm2d(cout)
        self.act = nn.PReLU(cout)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class DecoderBlock(nn.Module):
    def __init__(self, cin: int, cout: int, last: bool = False):
        super().__init__()
        self.conv = nn.ConvTranspose2d(cin, cout, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1))
        self.post = nn.Identity() if last else nn.Sequential(nn.BatchNorm2d(cout), nn.PReLU(cout))

    def forward(self, x, freq_size: int):
        x = self.conv(x)
        # n_fft에 따라 주파수 크기가 1 차이 날 수 있으므로 skip 연결 크기에 맞춥니다.
        if x.shape[2] > freq_size:
            x = x[:, :, :freq_size]
        elif x.shape[2] < freq_size:
            x = F.pad(x, (0, 0, 0, freq_size - x.shape[2]))
        return self.post(x)


class CRN(STFTModel):
    def __init__(self, n_fft: int = 512, hop: int = 128, channels=(16, 32, 64, 128),
                 rnn_hidden: int = 256, rnn_layers: int = 2, compress: float = 0.3):
        super().__init__(n_fft, hop)
        self.compress = compress
        channels = list(channels)

        freq_sizes = [self.freq_bins]
        for _ in channels:
            freq_sizes.append((freq_sizes[-1] - 1) // 2 + 1)
        self.freq_sizes = freq_sizes  # [257, 129, 65, 33, 17] (n_fft=512)

        self.encoder = nn.ModuleList()
        cin = 3
        for cout in channels:
            self.encoder.append(EncoderBlock(cin, cout))
            cin = cout

        bottleneck = channels[-1] * freq_sizes[-1]
        self.rnn_in = nn.Linear(bottleneck, rnn_hidden)
        self.rnn = nn.LSTM(rnn_hidden, rnn_hidden // 2, num_layers=rnn_layers,
                           batch_first=True, bidirectional=True)
        self.rnn_out = nn.Linear(rnn_hidden, bottleneck)

        self.decoder = nn.ModuleList()
        outs = channels[-2::-1] + [2]  # 예: [64, 32, 16, 2]
        for i, cout in enumerate(outs):
            cin = channels[-1 - i] * 2  # skip 연결과 채널 방향으로 이어 붙임
            self.decoder.append(DecoderBlock(cin, cout, last=(i == len(outs) - 1)))

    def estimate(self, spec: torch.Tensor) -> torch.Tensor:
        mag = spec.abs().clamp_min(1e-8)
        compressed = spec * (mag.pow(self.compress) / mag)
        x = torch.stack([mag.pow(self.compress), compressed.real, compressed.imag], dim=1)  # [B,3,F,T]

        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)

        b, c, f, t = x.shape
        h = x.permute(0, 3, 1, 2).reshape(b, t, c * f)
        h = self.rnn_in(h)
        with torch.autocast(device_type=h.device.type, enabled=False):
            h, _ = self.rnn(h.float())
        h = self.rnn_out(h)
        x = h.reshape(b, t, c, f).permute(0, 2, 3, 1)

        for i, block in enumerate(self.decoder):
            skip = skips[-1 - i]
            x = block(torch.cat([x, skip], dim=1), self.freq_sizes[-2 - i])

        x = x.float()
        mask = torch.complex(x[:, 0], x[:, 1])
        mask_mag = mask.abs()
        mask = mask * (torch.tanh(mask_mag) / mask_mag.clamp_min(1e-8))
        return spec * mask
