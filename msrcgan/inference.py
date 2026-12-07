"""Generator-only inference with host-memory overlap accumulation."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


def positions(length, tile, stride):
    if length <= tile:
        return [0]
    values = list(range(0, length-tile+1, stride))
    if values[-1] != length-tile:
        values.append(length-tile)
    return values


@torch.no_grad()
def predict(generator, image, precision, size=256, mode='tile', overlap=64):
    if image.ndim != 3 or size < 32 or not 0 <= overlap < size:
        raise ValueError('Use CHW input, size>=32 and 0<=overlap<size')
    generator.eval()
    device = next(generator.parameters()).device
    image = image.detach().cpu()
    height, width = image.shape[-2:]
    if mode == 'resize':
        x = F.interpolate(image[None], size=(size, size), mode='bilinear', align_corners=False).to(device)
        with precision.autocast():
            prob = generator(x)['probabilities']
        return F.interpolate(prob.float().cpu(), size=(height, width), mode='bilinear', align_corners=False)[0]
    if mode != 'tile':
        raise ValueError('mode must be tile or resize')
    padded = F.pad(image, (0, max(0, size-width), 0, max(0, size-height)))
    result = torch.zeros(1, *padded.shape[-2:])
    counts = torch.zeros_like(result)
    axis = torch.hann_window(size, periodic=False).clamp_min(.02)
    blend = axis[:, None]*axis[None, :]
    for top in positions(padded.shape[-2], size, size-overlap):
        for left in positions(padded.shape[-1], size, size-overlap):
            x = padded[:, top:top+size, left:left+size][None].to(device)
            with precision.autocast():
                p = generator(x)['probabilities'][0].cpu()
            result[:, top:top+size, left:left+size] += p*blend
            counts[:, top:top+size, left:left+size] += blend
    return (result/counts.clamp_min(1e-8))[:, :height, :width]


def save_prediction(image, probability, output, threshold=.5):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    p = probability.detach().cpu().numpy()[0]
    mask = p >= threshold
    np.save(output/'probability.npy', p.astype(np.float32))
    Image.fromarray(mask.astype(np.uint8)*255).save(output/'mask.png')
    Image.fromarray(np.rint(p*255).astype(np.uint8)).save(output/'probability.png')
    rgb = image.detach().cpu().numpy().transpose(1, 2, 0)
    if rgb.shape[-1] >= 3:
        rgb = np.clip(rgb[..., :3]*255, 0, 255)
        rgb[mask] = rgb[mask]*.45 + np.array([50, 220, 180])*.55
        Image.fromarray(rgb.astype(np.uint8)).save(output/'overlay.png')
