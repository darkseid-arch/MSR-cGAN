"""Explicit binary-mask decoding and scene-disjoint manifest datasets."""
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torch.nn import functional as F


def read_array(path):
    path = Path(path)
    if path.suffix.lower() == '.npy':
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() in ('.tif', '.tiff'):
        import tifffile
        return tifffile.imread(path)
    with Image.open(path) as image:
        return np.array(image)


def read_image(path, channels=(0, 1, 2), scale=255.):
    a = read_array(path)
    if a.ndim != 3 or a.shape[-1] > 16:
        raise ValueError(f'Expected HWC image with <=16 bands: {path}')
    if not channels or min(channels) < 0 or max(channels) >= a.shape[-1] or scale <= 0:
        raise ValueError(f'Invalid channels/scale for {path}')
    a = a[..., list(channels)].astype(np.float32) / scale
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError(f'Image values outside [0,1]; configure image_scale for {path}')
    return torch.from_numpy(a.copy()).permute(2, 0, 1)


def load_manifest(path, require_masks=True):
    path = Path(path).resolve()
    entries = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(entries, list) or not entries:
        raise ValueError('Manifest must be a nonempty JSON list')
    resolved = []
    for entry in entries:
        row = dict(entry)
        for key in ('image', 'mask'):
            if key not in row:
                if key == 'image' or require_masks:
                    raise ValueError(f'Missing {key} in {path}')
                continue
            p = (path.parent / row[key]).resolve()
            if not p.is_file():
                raise FileNotFoundError(p)
            row[key] = str(p)
        if row.get('group') is None or not str(row['group']).strip():
            raise ValueError('Each entry needs a source-scene group before patching')
        row['group'] = str(row['group'])
        resolved.append(row)
    for key in ('image', 'mask'):
        values = [r[key].casefold() for r in resolved if key in r]
        if len(values) != len(set(values)):
            raise ValueError(f'Duplicate {key} paths in {path}')
    return resolved


def assert_disjoint(*splits):
    for i, left in enumerate(splits):
        for right in splits[i + 1:]:
            for key in ('image', 'mask', 'group'):
                a = {str(r[key]).casefold() for r in left if key in r}
                b = {str(r[key]).casefold() for r in right if key in r}
                if a & b:
                    raise ValueError(f'Data leakage: shared {key}: {sorted(a & b)[:3]}')


def read_mask(path, config):
    a = read_array(path)
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        if not np.equal(a[..., :3], a[..., :1]).all():
            raise ValueError('RGB binary masks must be grayscale replicated across RGB')
        a = a[..., 0]
    if a.ndim != 2 or not np.isfinite(a).all() or not np.equal(a, np.floor(a)).all():
        raise ValueError(f'Expected finite integer-valued binary mask: {path}')
    foreground = set(config.get('foreground_values', [255]))
    background = set(config.get('background_values', [0]))
    ignored = set(config.get('ignore_values', []))
    if not foreground or not background or foreground & background or foreground & ignored or background & ignored:
        raise ValueError('Foreground/background/ignore value sets must be nonempty and disjoint as applicable')
    allowed = foreground | background | ignored
    if not np.isin(a, list(allowed)).all():
        raise ValueError(f'Unknown mask values {np.unique(a).tolist()} in {path}; configure explicit raw IDs')
    target = np.isin(a, list(foreground)).astype(np.float32)
    valid = (~np.isin(a, list(ignored))).astype(np.float32)
    return torch.from_numpy(target[None].copy()), torch.from_numpy(valid[None].copy())


class BuildingDataset(Dataset):
    def __init__(self, manifest, config):
        self.entries = load_manifest(manifest)
        self.config = config
        self.repeat = int(config.get('patches_per_scene', 1))
        if self.repeat < 1:
            raise ValueError('patches_per_scene must be positive')

    def __len__(self):
        return len(self.entries)*self.repeat

    def __getitem__(self, index):
        row = self.entries[index//self.repeat]
        c = self.config
        image = read_image(row['image'], c.get('channels', [0, 1, 2]), c.get('image_scale', 255))
        target, valid = read_mask(row['mask'], c)
        if image.shape[-2:] != target.shape[-2:]:
            raise ValueError(f'Image/mask size mismatch: {row["image"]}')
        size = c.get('crop_size', 256)
        if size < 32:
            raise ValueError('crop_size must be >=32')
        padding = (0, max(0, size-image.shape[-1]), 0, max(0, size-image.shape[-2]))
        image, target, valid = [F.pad(t, padding) for t in (image, target, valid)]
        top, left = random.randint(0, image.shape[-2]-size), random.randint(0, image.shape[-1]-size)
        image, target, valid = [t[:, top:top+size, left:left+size] for t in (image, target, valid)]
        if c.get('horizontal_flip', True) and random.random() < .5:
            image, target, valid = [t.flip(-1) for t in (image, target, valid)]
        if c.get('vertical_flip', False) and random.random() < .5:
            image, target, valid = [t.flip(-2) for t in (image, target, valid)]
        shift = int(c.get('translation_pixels', 0))
        if shift:
            if shift < 0 or shift >= size:
                raise ValueError('translation_pixels must be >=0 and < crop_size')
            dy, dx = random.randint(-shift, shift), random.randint(-shift, shift)
            image, target, valid = [F.pad(t, (shift, shift, shift, shift))[:, shift+dy:shift+dy+size, shift+dx:shift+dx+size]
                                    for t in (image, target, valid)]
        return image.contiguous(), target.contiguous(), valid.contiguous(), row['image']


