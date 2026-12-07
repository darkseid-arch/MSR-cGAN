"""Procedural building scenes, without benchmark or geographic content."""
import numpy as np
from PIL import Image, ImageDraw


def make_scene(seed, size=64):
    if size < 32:
        raise ValueError('Synthetic scene size must be >=32')
    rng = np.random.default_rng(seed)
    image = Image.new('RGB',(size,size),(68,104,70))
    mask = Image.new('L',(size,size),0)
    draw, truth = ImageDraw.Draw(image), ImageDraw.Draw(mask)
    road = int(rng.integers(size//3,2*size//3))
    draw.line([(0,road),(size,road+size//8)],fill=(134,137,131),width=max(3,size//10))
    draw.line([(road,0),(road-size//7,size)],fill=(134,137,131),width=max(3,size//12))
    for _ in range(8):
        x,y = rng.integers(1,max(2,size-size//5),2)
        w,h = rng.integers(max(3,size//12),max(4,size//4),2)
        x,y,w,h = map(int,(x,y,w,h))
        draw.rectangle((x+2,y+3,x+w+2,y+h+3),fill=(40,53,45))
        color = tuple(int(v) for v in rng.integers((150,115,95),(224,190,173)))
        draw.rectangle((x,y,x+w,y+h),fill=color)
        truth.rectangle((x,y,x+w,y+h),fill=255)
    rgb = np.asarray(image).astype(np.float32)+rng.normal(0,5,(size,size,3))
    return np.clip(rgb,0,255).astype(np.uint8),np.array(mask,dtype=np.uint8)
