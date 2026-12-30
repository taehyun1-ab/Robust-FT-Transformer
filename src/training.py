import numpy as np
from sklearn.metrics import roc_auc_score


def aug(seed, epoch, x, p):
    if p == 0:
        return np.zeros(x.shape, bool)
    return np.random.default_rng(seed + 300000 + epoch).random(x.shape) < p


def validation_pair(y, p):
    return (
        float(roc_auc_score(y, p)),
        float(((p[y == 1] >= 0.5).mean() + (p[y == 0] < 0.5).mean()) / 2),
    )
