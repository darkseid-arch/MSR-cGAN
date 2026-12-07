"""Alternating conditional GAN training and complete epoch-boundary resume."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from gpu_runtime import Precision, require_device
from .data import BuildingDataset, load_manifest, assert_disjoint, read_image, read_mask
from .model import Generator, Discriminator
from .losses import generator_loss, discriminator_loss
from .inference import predict
from .metrics import BuildingMetrics


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def read_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding='utf-8'))
    for key in ('train', 'val', 'test'):
        if cfg['data'].get(key):
            cfg['data'][key] = str((path.parent/cfg['data'][key]).resolve())
    cfg['training']['output'] = str((path.parent/cfg['training']['output']).resolve())
    bands = len(cfg['data'].get('channels', [0, 1, 2]))
    if bands != cfg['generator'].get('in_channels', 3) or bands != cfg['discriminator'].get('in_channels', 3):
        raise ValueError('Data bands and model input channels must agree')
    return cfg


def read_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def load_generator(saved, device):
    model = Generator(saved['generator_config']).to(device)
    model.load_state_dict(saved['generator'], strict=True)
    return model


def save_atomic(state, path):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def requires_grad(module, enabled):
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)
        if not enabled:
            parameter.grad = None


def build_scheduler(optimizer, options):
    kind = options.get('schedule', 'constant_then_exponential')
    gamma = options.get('gamma', .95)
    if not 0 < gamma <= 1:
        raise ValueError('gamma must be in (0,1]')
    if kind == 'constant_then_exponential':
        constant = int(options.get('constant_epochs', 150))
        if constant < 0:
            raise ValueError('constant_epochs must be >=0')
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: gamma**max(0, epoch-constant+1))
    if kind == 'step':
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=options.get('step_size', 15), gamma=gamma)
    raise ValueError('schedule must be constant_then_exponential or step')


def generator_step(generator, discriminator, optim, precision, batch, options, device):
    requires_grad(generator, True)
    requires_grad(discriminator, False)
    generator.train()
    discriminator.eval()
    image, target, valid = [v.to(device, non_blocking=True) for v in batch[:3]]
    if not valid.any():
        return None
    optim.zero_grad(set_to_none=True)
    with precision.autocast():
        probabilities = generator(image)['probabilities']
        fake = discriminator(image, probabilities, valid)
        real = None
        if options.get('feature_matching_weight', 0):
            with torch.no_grad():
                real = discriminator(image, target, valid)
    loss, parts = generator_loss(fake, probabilities, target, valid,
                                 options.get('l1_weight', 100.), options.get('feature_matching_weight', 0.), real)
    precision.backward_step(loss, optim, generator.parameters(), options.get('clip_grad', 1.))
    return {'g_loss': float(loss.detach()), **parts}


def discriminator_step(generator, discriminator, optim, precision, batch, device, clip):
    requires_grad(generator, False)
    requires_grad(discriminator, True)
    generator.eval()  # Do not update generator BatchNorm statistics in the D phase.
    discriminator.train()
    image, target, valid = [v.to(device, non_blocking=True) for v in batch[:3]]
    if not valid.any():
        return None
    optim.zero_grad(set_to_none=True)
    with precision.autocast():
        with torch.no_grad():
            probabilities = generator(image)['probabilities']
        fake = discriminator(image, probabilities.detach(), valid)
        real = discriminator(image, target, valid)
    loss = discriminator_loss(real, fake, valid)
    precision.backward_step(loss, optim, discriminator.parameters(), clip)
    return {'d_loss': float(loss.detach())}


def evaluate(generator, manifest, data, precision, options=None):
    options = options or {}
    generator.eval()
    meter = BuildingMetrics(options.get('threshold', .5))
    for row in load_manifest(manifest):
        image = read_image(row['image'], data.get('channels', [0, 1, 2]), data.get('image_scale', 255))
        target, valid = read_mask(row['mask'], data)
        if image.shape[-2:] != target.shape[-2:]:
            raise ValueError('Evaluation image/mask size mismatch')
        probability = predict(generator, image, precision, options.get('size', 256),
                              options.get('mode', 'tile'), options.get('overlap', 64))
        meter.update(probability.numpy(), target.numpy(), valid.numpy())
    return {**meter.results(), 'manifest': str(manifest), 'inference': dict(options)}


def train(config_path, device_name='cuda:0', resume=None, precision_override=None,
          epochs=None, batch_size=None, output_override=None):
    cfg = read_config(config_path)
    data, options = cfg['data'], cfg['training']
    if epochs is not None:
        options['epochs'] = epochs
    if batch_size is not None:
        options['batch_size'] = batch_size
    if precision_override:
        options['precision'] = precision_override
    if min(options['epochs'], options['batch_size']) < 1 or options.get('workers', 0) < 0:
        raise ValueError('Epoch and batch counts must be positive; workers nonnegative')
    if options.get('update_order', 'epoch') not in ('epoch', 'batch'):
        raise ValueError('update_order must be epoch or batch')
    if min(options.get('l1_weight', 100.), options.get('feature_matching_weight', 0.)) < 0:
        raise ValueError('Loss weights must be nonnegative')
    splits = [load_manifest(data['train']), load_manifest(data['val'])]
    if data.get('test'):
        splits.append(load_manifest(data['test']))
    assert_disjoint(*splits)
    device = require_device(device_name)
    seed_everything(options.get('seed', 42))
    output = Path(output_override or options['output']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    g = Generator(cfg['generator']).to(device)
    d = Discriminator(cfg['discriminator']).to(device)
    optimizers = [torch.optim.SGD(model.parameters(), lr=options.get('lr', 1e-4),
                                 momentum=options.get('momentum', .9), weight_decay=options.get('weight_decay', 0.))
                  for model in (g, d)]
    schedulers = [build_scheduler(optimizer, options) for optimizer in optimizers]
    precisions = [Precision(device, options.get('precision', 'fp32')) for _ in range(2)]
    shuffle = torch.Generator().manual_seed(options.get('seed', 42))
    start, best = 0, -1.
    if resume:
        saved = read_checkpoint(resume)
        for key, current in (('generator_config', asdict(g.config)), ('discriminator_config', asdict(d.config))):
            if json.dumps(current, sort_keys=True) != json.dumps(saved[key], sort_keys=True):
                raise ValueError(f'Resume model configuration changed: {key}')
        previous_options = {k:v for k,v in saved['config']['training'].items() if k != 'output'}
        current_options = {k:v for k,v in options.items() if k != 'output'}
        if previous_options != current_options:
            raise ValueError('Resume must preserve training, precision and schedule settings')
        previous_data = {k:v for k,v in saved['config']['data'].items() if k not in ('train','val','test')}
        current_data = {k:v for k,v in data.items() if k not in ('train','val','test')}
        if previous_data != current_data:
            raise ValueError('Resume data semantics or augmentation settings changed')
        g.load_state_dict(saved['generator'])
        d.load_state_dict(saved['discriminator'])
        for model_key, optim, scheduler, precision in zip(('g', 'd'), optimizers, schedulers, precisions):
            optim.load_state_dict(saved[f'{model_key}_optimizer'])
            scheduler.load_state_dict(saved[f'{model_key}_scheduler'])
            precision.restore(saved[f'{model_key}_precision'])
        start, best = saved['epoch']+1, saved['best_iou']
        rng = saved['rng']
        random.setstate(rng['python'])
        ns = rng['numpy']
        np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
        torch.set_rng_state(rng['torch'])
        shuffle.set_state(rng['loader'])
        if device.type == 'cuda' and rng['cuda']:
            if len(rng['cuda']) != torch.cuda.device_count():
                raise ValueError('Resume requires the same visible CUDA count')
            torch.cuda.set_rng_state_all(rng['cuda'])
    loader = DataLoader(BuildingDataset(data['train'], data), batch_size=options['batch_size'], shuffle=True,
                        num_workers=options.get('workers', 0), pin_memory=device.type == 'cuda',
                        generator=shuffle, worker_init_fn=seed_worker, persistent_workers=False)
    (output/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    for epoch in range(start, options['epochs']):
        beginning = time.monotonic()
        sums, counts = {}, {}
        def record(values):
            if values is not None:
                for key,value in values.items():
                    sums[key] = sums.get(key,0.)+value
                    counts[key] = counts.get(key,0)+1
        if options.get('update_order', 'epoch') == 'epoch':
            for batch in loader:
                record(generator_step(g,d,optimizers[0],precisions[0],batch,options,device))
            for batch in loader:
                record(discriminator_step(g,d,optimizers[1],precisions[1],batch,device,options.get('clip_grad',1.)))
        else:
            for batch in loader:
                record(generator_step(g,d,optimizers[0],precisions[0],batch,options,device))
                record(discriminator_step(g,d,optimizers[1],precisions[1],batch,device,options.get('clip_grad',1.)))
        if not counts.get('g_loss') or not counts.get('d_loss'):
            raise ValueError('No valid training updates; inspect ignored/padded mask pixels')
        metric = evaluate(g, data['val'], data, precisions[0], cfg.get('validation'))
        if metric['iou'] is None:
            raise ValueError('Validation foreground IoU is undefined; use a representative held-out set')
        improved = metric['iou'] > best
        best = max(best, metric['iou'])
        used_lr = optimizers[0].param_groups[0]['lr']
        for scheduler in schedulers:
            scheduler.step()
        ns = np.random.get_state()
        checkpoint = {'generator':g.state_dict(),'discriminator':d.state_dict(),
                      'generator_config':asdict(g.config),'discriminator_config':asdict(d.config),
                      'config':cfg,'epoch':epoch,'best_iou':best,
                      'rng':{'python':random.getstate(),'numpy':(ns[0],ns[1].tolist(),ns[2],ns[3],ns[4]),
                             'torch':torch.get_rng_state(),'loader':shuffle.get_state(),
                             'cuda':torch.cuda.get_rng_state_all() if device.type=='cuda' else []}}
        for key,optim,scheduler,precision in zip(('g','d'),optimizers,schedulers,precisions):
            checkpoint.update({f'{key}_optimizer':optim.state_dict(),f'{key}_scheduler':scheduler.state_dict(),
                               f'{key}_precision':precision.state()})
        save_atomic(checkpoint,output/'last.pt')
        if improved:
            save_atomic(checkpoint,output/'best.pt')
        result = {'epoch':epoch+1,'lr':used_lr,'seconds':time.monotonic()-beginning,
                  'training':{key:sums[key]/counts[key] for key in sums},**metric}
        with (output/'history.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(result)+'\n')
        print(json.dumps(result),flush=True)
    return output
