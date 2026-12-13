"""Small-sample FID and unbiased polynomial-kernel KID."""

import numpy as np


def feature_arrays(real, generated):
    real = np.asarray(real, dtype=np.float64)
    generated = np.asarray(generated, dtype=np.float64)
    if (
        real.ndim != 2
        or generated.ndim != 2
        or real.shape[1] != generated.shape[1]
        or min(len(real), len(generated)) < 2
        or not np.isfinite(real).all()
        or not np.isfinite(generated).all()
    ):
        raise ValueError("Features incompatibles ou non finies.")
    return real, generated


def fid(real, generated):
    real, generated = feature_arrays(real, generated)
    mu_real, mu_generated = real.mean(0), generated.mean(0)
    a = (real - mu_real) / np.sqrt(len(real) - 1)
    b = (generated - mu_generated) / np.sqrt(len(generated) - 1)
    # The nuclear norm of a @ b.T equals the covariance square-root trace.
    cross_trace = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    return float(
        max(
            0.0,
            np.square(mu_real - mu_generated).sum()
            + np.square(a).sum()
            + np.square(b).sum()
            - 2 * cross_trace,
        )
    )


def kid(real, generated):
    real, generated = feature_arrays(real, generated)
    dimension = real.shape[1]
    r, g = len(real), len(generated)
    xx = (real @ real.T / dimension + 1) ** 3
    yy = (generated @ generated.T / dimension + 1) ** 3
    xy = (real @ generated.T / dimension + 1) ** 3
    return float(
        (xx.sum() - np.trace(xx)) / (r * (r - 1))
        + (yy.sum() - np.trace(yy)) / (g * (g - 1))
        - 2 * xy.mean()
    )
