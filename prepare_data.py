"""Manifest building, source-group splits and optional non-destructive patch export."""
import argparse
import json
import os
from pathlib import Path
import random
import re


def write_manifest(rows,path):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True,exist_ok=True)
    prepared = []
    for row in rows:
        entry = dict(row)
        for key in ('image','mask'):
            if key in entry:
                entry[key] = os.path.relpath(entry[key],path.parent).replace('\\','/')
        prepared.append(entry)
    path.write_text(json.dumps(prepared,indent=2),encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    manifest = commands.add_parser('manifest')
    manifest.add_argument('--images',required=True)
    manifest.add_argument('--masks',required=True)
    manifest.add_argument('--image-glob',default='**/*.tif')
    manifest.add_argument('--mask-extension',default='.tif')
    manifest.add_argument('--mask-suffix',default='')
    manifest.add_argument('--group-regex',help='First capture group identifies the original source scene')
    manifest.add_argument('--output',required=True)
    split = commands.add_parser('split')
    split.add_argument('--manifest',required=True)
    split.add_argument('--val-fraction',type=float,default=.2)
    split.add_argument('--test-fraction',type=float,default=.1)
    split.add_argument('--seed',type=int,default=42)
    split.add_argument('--output',required=True)
    tile = commands.add_parser('tile')
    tile.add_argument('--manifest',required=True)
    tile.add_argument('--size',type=int,required=True)
    tile.add_argument('--stride',type=int)
    tile.add_argument('--output',required=True)
    synthetic = commands.add_parser('synthetic')
    synthetic.add_argument('--size',type=int,default=64)
    synthetic.add_argument('--output',default='data/synthetic')
    args = parser.parse_args()
    from msrcgan.data import load_manifest,assert_disjoint
    if args.command=='manifest':
        images,masks = Path(args.images).resolve(),Path(args.masks).resolve()
        rows = []
        for image in sorted(images.glob(args.image_glob)):
            if not image.is_file():
                continue
            relative = image.relative_to(images)
            mask = masks/relative.parent/(image.stem+args.mask_suffix+args.mask_extension)
            if not mask.is_file():
                raise FileNotFoundError(mask)
            match = re.search(args.group_regex,relative.as_posix()) if args.group_regex else None
            if args.group_regex and (match is None or match.lastindex is None):
                raise ValueError('group-regex must capture an original scene ID for every image')
            group = match.group(1) if match else relative.with_suffix('').as_posix()
            rows.append({'image':str(image),'mask':str(mask),'group':group})
        if not rows:
            raise ValueError('No images matched')
        write_manifest(rows,args.output)
        load_manifest(args.output)
    elif args.command=='split':
        rows = load_manifest(args.manifest)
        if not 0<args.val_fraction<1 or not 0<=args.test_fraction<1 or args.val_fraction+args.test_fraction>=1:
            raise ValueError('Use val>0, test>=0, and val+test<1')
        groups = sorted({r['group'] for r in rows})
        minimum = 3 if args.test_fraction else 2
        if len(groups)<minimum:
            raise ValueError(f'Need at least {minimum} source groups')
        random.Random(args.seed).shuffle(groups)
        tests = max(1,round(len(groups)*args.test_fraction)) if args.test_fraction else 0
        tests = min(tests,len(groups)-2)
        vals = max(1,min(len(groups)-tests-1,round(len(groups)*args.val_fraction)))
        test_set,val_set = set(groups[:tests]),set(groups[tests:tests+vals])
        parts = {'train':[r for r in rows if r['group'] not in test_set|val_set],
                 'val':[r for r in rows if r['group'] in val_set]}
        if tests:
            parts['test'] = [r for r in rows if r['group'] in test_set]
        assert_disjoint(*parts.values())
        for name,part in parts.items():
            write_manifest(part,Path(args.output)/f'{name}.json')
    elif args.command=='tile':
        import numpy as np
        from msrcgan.data import read_array
        from msrcgan.inference import positions
        stride = args.stride or args.size
        if args.size<32 or not 1<=stride<=args.size:
            raise ValueError('Use size>=32 and 1<=stride<=size')
        root = Path(args.output).resolve()
        root.mkdir(parents=True,exist_ok=True)
        rows = []
        for index,row in enumerate(load_manifest(args.manifest)):
            image,mask = read_array(row['image']),read_array(row['mask'])
            if image.ndim!=3 or image.shape[:2]!=mask.shape[:2]:
                raise ValueError('Patch export requires aligned HWC images and HW/HWC masks')
            for top in positions(image.shape[0],args.size,stride):
                for left in positions(image.shape[1],args.size,stride):
                    stem = f'scene{index:05d}_y{top:05d}_x{left:05d}'
                    ip,mp = root/f'{stem}.npy',root/f'{stem}_mask.npy'
                    if ip.exists() or mp.exists():
                        raise FileExistsError('Choose an empty output directory; patch files are never overwritten')
                    np.save(ip,image[top:top+args.size,left:left+args.size],allow_pickle=False)
                    np.save(mp,mask[top:top+args.size,left:left+args.size],allow_pickle=False)
                    rows.append({'image':str(ip),'mask':str(mp),'group':row['group']})
        write_manifest(rows,root/'manifest.json')
    else:
        from PIL import Image
        from msrcgan.synthetic import make_scene
        root = Path(args.output).resolve()
        root.mkdir(parents=True,exist_ok=True)
        for name,seeds in [('train',range(21,29)),('val',range(801,803)),('test',range(901,903))]:
            rows = []
            for seed in seeds:
                rgb,mask = make_scene(seed,args.size)
                ip,mp = root/f'{seed}.png',root/f'{seed}_mask.png'
                Image.fromarray(rgb).save(ip)
                Image.fromarray(mask).save(mp)
                rows.append({'image':str(ip),'mask':str(mp),'group':f'synthetic-{seed}'})
            write_manifest(rows,root/'manifests'/f'{name}.json')
    print(f'Data preparation written to {args.output}')


if __name__=='__main__':
    main()
