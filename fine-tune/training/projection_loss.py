"""Contrastive loss, cached features and development metrics."""

import torch
import torch.nn.functional as F
from paths import RUN

DEVICE = "cuda"
SEED = 92551


def samples(group, paired):
    paths = sorted(RUN.glob(f"short288-{group}-*.pt"))
    if not paths:
        raise FileNotFoundError(
            f"No {group} feature cache in {RUN}. Run cache_features.py first."
        )
    rows = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    names = sum((row["names"] for row in rows), [])
    sha = sum((row["digests"] for row in rows), [])
    clean = torch.cat([row["clean"] for row in rows]).cuda()
    edited = torch.cat([row["edited"] for row in rows]).cuda() if paired else None
    return names, sha, clean, edited


def tensor(a):
    return torch.as_tensor(a, dtype=torch.float32, device=DEVICE)


def quantiles(values):
    q = torch.quantile(values.float(), tensor([0.05, 0.1, 0.5, 0.9, 0.95]))
    return {
        "mean": float(values.mean()),
        **{
            key: float(value)
            for key, value in zip(("p05", "p10", "p50", "p90", "p95"), q)
        },
    }


def compare(query, refs, target):
    match = torch.arange(len(target), device=DEVICE)
    scores = query @ refs.T
    correct = scores[match, target]
    scores[match, target] = float("-inf")
    negatives = scores[: len(target)].amax(1)
    rank = 1 + (scores[: len(target)] > correct[:, None]).sum(1)
    gap = correct - negatives
    return {
        "positive": quantiles(correct),
        "hard_negative": quantiles(negatives),
        "positive_minus_hard_negative": quantiles(gap),
        "topk": {str(k): float(rank.le(k).float().mean()) for k in (1, 5, 10)},
        "unmatched_best_negative": quantiles(scores[len(target) :].amax(1))
        if len(scores) > len(target)
        else None,
    }


def geometry(vectors):
    mean = vectors.mean(0)
    centered = vectors - mean
    cov = (centered.T @ centered) / (len(vectors) - 1)
    eigen = torch.linalg.eigvalsh(cov.double()).clamp_min(0).flip(0)
    pair_mean = (len(vectors) * mean.square().sum() - 1) / (len(vectors) - 1)
    rng = torch.Generator(device=DEVICE).manual_seed(SEED)
    i = torch.randint(len(vectors), (100000,), generator=rng, device=DEVICE)
    j = torch.randint(len(vectors) - 1, (100000,), generator=rng, device=DEVICE)
    j += j.ge(i)
    cosines = (vectors[i] * vectors[j]).sum(1)
    return {
        "count": len(vectors),
        "mean_direction_norm": float(mean.norm()),
        "random_pair_cosine_mean": float(pair_mean),
        "random_pair_cosine": quantiles(cosines),
        "effective_dimension": float(eigen.sum().square() / eigen.square().sum()),
        "top_10_variance_fraction": float(eigen[:10].sum() / eigen.sum()),
        "eigenvalues": [float(value) for value in eigen],
    }


def unit(x):
    return F.normalize(x, dim=-1)


def unique_mask(sha, excluded=()):
    seen = set(excluded)
    keep = []
    for digest in sha:
        keep.append(digest not in seen)
        seen.add(digest)
    return torch.tensor(keep, device=DEVICE, dtype=torch.bool)


def cfg_batches(pairs, singles, rng):
    pairs = pairs[torch.randperm(len(pairs), generator=rng, device="cuda")]
    singles = singles[torch.randperm(len(singles), generator=rng, device="cuda")]
    for batch_pairs, single_indices in zip(
        pairs.tensor_split(35), singles.tensor_split(35)
    ):
        original_indices = torch.cat((batch_pairs[:, :2].flatten(), single_indices))
        yield original_indices, batch_pairs[:, 2]


def sscd_loss(z, labels, likely_duplicate, entropy_weight):
    similarities = z @ z.T
    related = (labels @ labels.T) > 0
    diagonal = torch.eye(len(z), dtype=torch.bool, device="cuda")
    positives = related & ~diagonal
    negatives = ~(related | likely_duplicate)
    logits = similarities / 0.05
    log_neg = logits.masked_fill(~negatives, -torch.inf).logsumexp(1, keepdim=True)
    terms = torch.logaddexp(logits, log_neg) - logits
    infonce = ((terms * positives).sum(1) / positives.sum(1)).mean()
    highest = similarities.masked_fill(~negatives, -torch.inf).amax(1)
    entropy = -0.5 * (2 - 2 * highest).clamp_min(1e-6).log().mean()
    return infonce + entropy_weight * entropy
