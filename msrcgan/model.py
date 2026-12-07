"""Recurrent residual generator, multi-scale gates and dual-branch critic."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class GeneratorConfig:
    in_channels: int = 3
    base_channels: int = 64
    recurrent_steps: int = 2
    attention_groups: int = 3
    attention_kernels: tuple = (3, 5, 7)
    noise_std: float = 0.
    mean: tuple = (.5, .5, .5)
    std: tuple = (.5, .5, .5)

    def __post_init__(self):
        if min(self.in_channels, self.base_channels, self.recurrent_steps, self.attention_groups) < 1:
            raise ValueError('Generator channel and recurrence counts must be positive')
        if len(self.mean) != self.in_channels or len(self.std) != self.in_channels or min(self.std) <= 0:
            raise ValueError('Normalization must match input bands and have positive std')
        if not self.attention_kernels or any(k < 1 or k % 2 == 0 for k in self.attention_kernels):
            raise ValueError('Attention kernels must be positive odd integers')
        if self.noise_std < 0:
            raise ValueError('noise_std must be nonnegative')


@dataclass
class DiscriminatorConfig:
    in_channels: int = 3
    base_channels: int = 64
    norm_groups: int = 8
    mean: tuple = (.5, .5, .5)
    std: tuple = (.5, .5, .5)

    def __post_init__(self):
        if min(self.in_channels, self.base_channels, self.norm_groups) < 1:
            raise ValueError('Discriminator sizes must be positive')
        if len(self.mean) != self.in_channels or len(self.std) != self.in_channels or min(self.std) <= 0:
            raise ValueError('Discriminator normalization must match bands')


class RecurrentResidual(nn.Module):
    """Three Conv/BN/ReLU stages with shared recurrent weights over time."""
    def __init__(self, in_channels, channels, steps):
        super().__init__()
        self.steps = steps
        self.input = nn.Conv2d(in_channels, channels, 1)
        self.feed = nn.ModuleList([nn.Conv2d(channels, channels, 3, padding=1, bias=False) for _ in range(3)])
        self.recurrent = nn.ModuleList([nn.Conv2d(channels, channels, 3, padding=1, bias=False) for _ in range(3)])
        self.norms = nn.ModuleList([nn.BatchNorm2d(channels) for _ in range(3)])
        self.compress = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        base = self.input(x)
        states = [torch.zeros_like(base) for _ in range(3)]
        for _ in range(self.steps):
            current, updated = base, []
            for feed, recur, norm, previous in zip(self.feed, self.recurrent, self.norms, states):
                current = F.relu(norm(feed(current) + recur(previous)))
                updated.append(current)
            states = updated
        return base + self.compress(states[-1])


class AttentionGate(nn.Module):
    """Additive gate followed by repeated 3/5/7 spatial convolutions (Fig. 4)."""
    def __init__(self, channels, groups=3, kernels=(3, 5, 7)):
        super().__init__()
        hidden = max(4, channels//2)
        self.skip_project = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.Conv2d(hidden, hidden, 3, padding=1))
        self.gate_project = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.Conv2d(hidden, hidden, 3, padding=1))
        layers = [nn.PReLU(hidden)]
        for _ in range(groups):
            for kernel in kernels:
                layers.append(nn.Conv2d(hidden, hidden, kernel, padding=kernel//2))
        self.multi_scale = nn.Sequential(*layers)
        self.channel_map = nn.Conv2d(hidden, channels, 1)

    def forward(self, skip, gate):
        if gate.shape[-2:] != skip.shape[-2:]:
            gate = F.interpolate(gate, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        score = self.multi_scale(self.skip_project(skip) + self.gate_project(gate))
        # Fig. 4 places Sigmoid before the final 1x1 projection. Constrain the
        # resulting coefficient again so Eq. 2's gate remains in [0,1].
        coefficient = self.channel_map(score.sigmoid()).sigmoid()
        return skip * coefficient, coefficient


class Generator(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config if isinstance(config, GeneratorConfig) else GeneratorConfig(**(config or {}))
        c = self.config
        widths = [c.base_channels*2**i for i in range(5)]
        self.register_buffer('mean', torch.tensor(c.mean).view(1, -1, 1, 1))
        self.register_buffer('std', torch.tensor(c.std).view(1, -1, 1, 1))
        self.encoder = nn.ModuleList([RecurrentResidual(c.in_channels if i == 0 else widths[i-1], w, c.recurrent_steps)
                                      for i, w in enumerate(widths)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(widths[i+1], widths[i], 2, stride=2) for i in range(4)])
        self.gates = nn.ModuleList([AttentionGate(w, c.attention_groups, c.attention_kernels) for w in widths[:4]])
        self.fuse = nn.ModuleList([nn.Conv2d(w*2, w, 1) for w in widths[:4]])
        self.decoder = nn.ModuleList([RecurrentResidual(w, w, c.recurrent_steps) for w in widths[:4]])
        self.head = nn.Conv2d(widths[0], 1, 1)
        self.apply(initialize)

    def forward(self, image, return_attention=False):
        if image.ndim != 4 or min(image.shape[-2:]) < 32:
            raise ValueError('Generator expects BCHW images with spatial dimensions >=32')
        h, w = image.shape[-2:]
        x = (image-self.mean)/self.std
        if self.training and self.config.noise_std:
            x = x + torch.randn_like(x)*self.config.noise_std
        x = F.pad(x, (0, (-w)%16, 0, (-h)%16))
        features = []
        for i, block in enumerate(self.encoder):
            if i:
                x = F.max_pool2d(x, 2)
            x = block(x)
            features.append(x)
        attention = []
        for i in range(3, -1, -1):
            x = self.up[i](x)
            skip, gate = self.gates[i](features[i], x)
            x = self.decoder[i](self.fuse[i](torch.cat((skip, x), 1)))
            attention.append(gate)
        logits = self.head(x)[..., :h, :w]
        result = {'logits': logits, 'probabilities': logits.float().sigmoid()}
        if return_attention:
            result['attention'] = attention
        return result


def group_count(channels, maximum):
    # Keep at least two channels per group, including on tiny demo grids.
    return max(g for g in range(1, min(maximum, max(1, channels//2))+1) if channels % g == 0)


class CriticBlock(nn.Module):
    def __init__(self, previous, channels, down, groups):
        super().__init__()
        self.conv = nn.Conv2d(previous, channels, 4 if down else 3, stride=2 if down else 1, padding=1)
        self.norm = nn.GroupNorm(group_count(channels, groups), channels)
        self.skip = nn.Conv2d(previous, channels, 1)

    def forward(self, x):
        y = self.norm(self.conv(x))
        residual = self.skip(x)
        if residual.shape[-2:] != y.shape[-2:]:
            residual = F.adaptive_avg_pool2d(residual, y.shape[-2:])
        return F.leaky_relu(y + residual, .2)


class CriticBranch(nn.Module):
    def __init__(self, config):
        super().__init__()
        b = config.base_channels
        widths = (b, 2*b, 4*b, 4*b, 4*b)
        previous = config.in_channels+1
        self.blocks = nn.ModuleList()
        for i, width in enumerate(widths):
            self.blocks.append(CriticBlock(previous, width, i < 2, config.norm_groups))
            previous = width

    def forward(self, x):
        features = []
        for block in self.blocks:
            x = block(x)
            features.append(x)
        return x, features


class Discriminator(nn.Module):
    """Both branches see each real/fake pair; branch identity cannot reveal labels."""
    def __init__(self, config=None):
        super().__init__()
        self.config = config if isinstance(config, DiscriminatorConfig) else DiscriminatorConfig(**(config or {}))
        c = self.config
        self.register_buffer('mean', torch.tensor(c.mean).view(1, -1, 1, 1))
        self.register_buffer('std', torch.tensor(c.std).view(1, -1, 1, 1))
        self.branches = nn.ModuleList([CriticBranch(c), CriticBranch(c)])
        self.head = nn.Conv2d(c.base_channels*8, 1, 1)
        self.apply(initialize)

    def forward(self, image, candidate, valid=None):
        if valid is None:
            valid = torch.ones_like(candidate)
        pair = torch.cat((((image-self.mean)/self.std)*valid, candidate*valid), 1)
        ends, features = [], []
        for branch in self.branches:
            last, intermediate = branch(pair)
            ends.append(last)
            features.extend(intermediate)
        return {'logits': self.head(torch.cat(ends, 1)), 'features': features}


def initialize(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0., .02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
