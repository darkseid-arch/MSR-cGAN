"""Conditional logistic GAN losses and explicitly masked pixel/feature L1."""
import torch
from torch.nn import functional as F


def weighted_mean(value, valid):
    weight = F.adaptive_avg_pool2d(valid.float(), value.shape[-2:])
    return (value.float()*weight).sum() / (weight.sum()*value.shape[1]).clamp_min(1)


def adversarial_loss(logits, real, valid):
    target = torch.ones_like(logits) if real else torch.zeros_like(logits)
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction='none')
    return weighted_mean(loss, valid)


def generator_loss(fake_output, probabilities, target, valid, l1_weight=100., feature_weight=0., real_output=None):
    adv = adversarial_loss(fake_output['logits'], True, valid)
    pixel = weighted_mean((probabilities.float()-target.float()).abs(), valid)
    matching = pixel.new_zeros(())
    if feature_weight:
        if real_output is None:
            raise ValueError('Feature matching requires real critic features')
        matching = torch.stack([weighted_mean((f.float()-r.detach().float()).abs(), valid)
                                for f, r in zip(fake_output['features'], real_output['features'])]).mean()
    total = adv + l1_weight*pixel + feature_weight*matching
    return total, {'adversarial': float(adv.detach()), 'pixel_l1': float(pixel.detach()),
                   'feature_l1': float(matching.detach())}


def discriminator_loss(real_output, fake_output, valid):
    return .5*(adversarial_loss(real_output['logits'], True, valid)
               + adversarial_loss(fake_output['logits'], False, valid))
