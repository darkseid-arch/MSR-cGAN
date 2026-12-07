"""Dataset-level building foreground metrics; no fabricated empty-set scores."""
import numpy as np


class BuildingMetrics:
    def __init__(self, threshold=.5):
        if not 0 < threshold < 1:
            raise ValueError('threshold must be in (0,1)')
        self.threshold = threshold
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, probability, target, valid):
        p, y, v = np.asarray(probability), np.asarray(target), np.asarray(valid).astype(bool)
        if p.shape != y.shape or y.shape != v.shape:
            raise ValueError('Metric shapes differ')
        p, y = p[v] >= self.threshold, y[v] >= .5
        self.tp += int((p & y).sum())
        self.fp += int((p & ~y).sum())
        self.fn += int((~p & y).sum())
        self.tn += int((~p & ~y).sum())

    def results(self):
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        ratio = lambda n, d: float(n/d) if d else None
        return {'iou': ratio(tp, tp+fp+fn), 'precision': ratio(tp, tp+fp),
                'recall': ratio(tp, tp+fn), 'f1': ratio(2*tp, 2*tp+fp+fn),
                'accuracy': ratio(tp+tn, tp+fp+fn+tn), 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                'valid_pixels': tp+fp+fn+tn, 'threshold': self.threshold,
                'undefined_metric_policy': 'null when the corresponding denominator is zero'}
