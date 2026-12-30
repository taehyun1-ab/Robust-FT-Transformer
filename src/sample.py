import numpy as np

SEED = 17
N_PER_CLASS = 100


def generate():
    """Use invented distributions with overlapping classes and no patient inputs."""
    rng = np.random.default_rng(SEED)
    group = np.repeat(np.arange(3), N_PER_CLASS)
    n = len(group)
    severity = group + rng.normal(0, 0.55, n)
    x = np.column_stack(
        [
            rng.normal(71 + 1.6 * group, 7).clip(50, 95).round(1),
            (0.5 * np.rint(2 * (0.5 + 1.6 * severity + rng.normal(0, 1, n)))).clip(
                0, 18
            ),
            np.rint(2 + 4 * severity + rng.normal(0, 4, n)).clip(0, 30),
            np.rint(29 - 2.7 * severity + rng.normal(0, 2, n)).clip(0, 30),
            rng.normal(26, 4, n).clip(16, 45).round(1),
            rng.normal(68, 9, n).clip(40, 120).round(),
            rng.integers(0, 2, n),
            rng.binomial(2, 0.15 + 0.1 * group),
        ]
    )
    order = rng.permutation(n)
    return x[order], np.array(["CN", "MCI", "AD"])[group[order]]
