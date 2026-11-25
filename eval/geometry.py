"""Geometry metrics for a gallery of unit embeddings."""

import torch


def geometry(vectors):
    count = len(vectors)
    mean = vectors.mean(0)
    centered = vectors - mean
    covariance = centered.T @ centered / (count - 1)
    eigenvalues = torch.linalg.eigvalsh(covariance.double()).clamp_min(0).flip(0)
    pair_mean = (count * mean.square().sum() - 1) / (count - 1)
    rng = torch.Generator(device=vectors.device).manual_seed(92551)
    first = torch.randint(count, (100_000,), generator=rng, device=vectors.device)
    second = torch.randint(count - 1, (100_000,), generator=rng, device=vectors.device)
    second += second.ge(first)
    cosines = (vectors[first] * vectors[second]).sum(1)
    q = torch.quantile(cosines, cosines.new_tensor([0.05, 0.10, 0.50, 0.90, 0.95]))
    return {
        "count": count,
        "mean_direction_norm": float(mean.norm()),
        "random_pair_cosine_mean": float(pair_mean),
        "random_pair_cosine": {
            "mean": float(cosines.mean()),
            **dict(zip(("p05", "p10", "p50", "p90", "p95"), q.tolist())),
        },
        "effective_dimension": float(
            eigenvalues.sum().square() / eigenvalues.square().sum()
        ),
        "top_10_variance_fraction": float(eigenvalues[:10].sum() / eigenvalues.sum()),
        "eigenvalues": eigenvalues.tolist(),
    }
