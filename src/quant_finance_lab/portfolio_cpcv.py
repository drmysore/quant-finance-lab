"""Portfolio allocation, leak-free CPCV evaluation, and walk-forward research suite.

DISCLAIMER: Synthetic simulation for research only, not stock-market guarantees
or financial advice.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

DISCLAIMER = (
    "Synthetic simulation for research only, not stock-market guarantees "
    "or financial advice."
)

_EULER_GAMMA = 0.5772156649015329
_EPS = 1e-12


def _std_norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _std_norm_ppf(p: float) -> float:
    """Acklam rational approximation to the standard normal inverse CDF."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1), got {p}")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q) + c[5]
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        return num / den
    if p > p_high:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q) + c[5]
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        return -num / den

    q = p - 0.5
    r = q * q
    num = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r) + a[5]) * q
    den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
    return num / den


def _validate_returns_2d(returns: np.ndarray) -> np.ndarray:
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D returns array (T, N), got shape {arr.shape}")
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"Need T >= 2 and N >= 1, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Returns contain non-finite values")
    return arr


def _validate_cov(cov: np.ndarray) -> np.ndarray:
    mat = np.asarray(cov, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 1:
        raise ValueError(f"Expected non-empty square covariance matrix, got {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError("Covariance matrix contains non-finite values")
    return 0.5 * (mat + mat.T)


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}."""
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    cond = u - cssv / idx > 0.0
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(v - theta, 0.0)


def _validate_label_ends(n_samples: int, label_ends: np.ndarray | None) -> np.ndarray:
    if label_ends is None:
        return np.arange(n_samples, dtype=np.int64)
    ends = np.asarray(label_ends, dtype=np.int64)
    if ends.shape != (n_samples,):
        raise ValueError(
            f"label_ends must have shape ({n_samples},), got {ends.shape}"
        )
    idx = np.arange(n_samples, dtype=np.int64)
    if np.any(ends < idx):
        raise ValueError("Every label_end[i] must satisfy label_end[i] >= i")
    return ends


def _resolve_embargo(
    n_samples: int,
    embargo_pct: float,
    embargo_steps: int | None,
) -> int:
    if embargo_steps is not None:
        if embargo_steps < 0:
            raise ValueError(f"embargo_steps must be >= 0, got {embargo_steps}")
        return int(embargo_steps)
    if embargo_pct < 0.0 or embargo_pct >= 1.0:
        raise ValueError(f"embargo_pct must be in [0, 1), got {embargo_pct}")
    return int(math.ceil(n_samples * embargo_pct))


def _sample_moments(returns_1d: np.ndarray) -> tuple[float, float, float, float]:
    """Return (mean, std_ddof1, skewness, raw_kurtosis) where normal has kurt=3."""
    r = np.asarray(returns_1d, dtype=np.float64)
    if r.ndim != 1 or r.shape[0] < 2:
        raise ValueError("Expected 1D returns array with length >= 2")
    if not np.all(np.isfinite(r)):
        raise ValueError("Returns contain non-finite values")
    mu = float(np.mean(r))
    centered = r - mu
    var_mle = float(np.mean(centered * centered))
    std_ddof1 = float(np.std(r, ddof=1))
    if var_mle <= 1e-30:
        return mu, 0.0, 0.0, 3.0
    m3 = float(np.mean(centered**3))
    m4 = float(np.mean(centered**4))
    skew = m3 / (var_mle**1.5)
    kurt = m4 / (var_mle**2.0)
    return mu, std_ddof1, skew, kurt


def _annualized_sharpe(returns_1d: np.ndarray, periods_per_year: float = 252.0) -> float:
    mu, std, _, _ = _sample_moments(returns_1d)
    if std <= 1e-30:
        return 0.0
    return (mu / std) * math.sqrt(periods_per_year)


def _max_drawdown(returns_1d: np.ndarray) -> float:
    equity = np.cumprod(1.0 + np.asarray(returns_1d, dtype=np.float64))
    peaks = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    drawdowns = 1.0 - equity / np.maximum(peaks, 1e-12)
    return float(np.max(drawdowns)) if drawdowns.size else 0.0


# ---------------------------------------------------------------------------
# Covariance estimation and portfolio allocation suite
# ---------------------------------------------------------------------------


def sample_cov(returns: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Compute sample covariance matrix ensuring 2D shape even for 1 asset."""
    arr = _validate_returns_2d(returns)
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    denom = max(arr.shape[0] - ddof, 1)
    cov = (centered.T @ centered) / float(denom)
    return 0.5 * (cov + cov.T)


def ledoit_wolf_cov(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage covariance toward scaled identity target.

    Returns ``(shrunk_cov, shrinkage_intensity)`` where intensity lies in [0, 1].
    """
    arr = _validate_returns_2d(returns)
    t_len, n_assets = arr.shape
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    s = (centered.T @ centered) / float(t_len)
    s = 0.5 * (s + s.T)

    mu = float(np.trace(s)) / float(n_assets)
    target = mu * np.eye(n_assets, dtype=np.float64)
    delta_mat = s - target
    d_sq = float(np.sum(delta_mat * delta_mat))

    if d_sq <= 1e-30:
        return target, 1.0

    # (1/T) sum_t (x_ti x_tj - S_ij)^2 = (1/T) sum_t x_ti^2 x_tj^2 - S_ij^2
    c_sq = centered * centered
    var_entries = (c_sq.T @ c_sq) / float(t_len) - s * s
    b_bar_sq = float(np.sum(np.maximum(var_entries, 0.0))) / float(t_len)
    b_sq = min(b_bar_sq, d_sq)
    shrinkage = float(np.clip(b_sq / d_sq, 0.0, 1.0))

    shrunk = shrinkage * target + (1.0 - shrinkage) * s
    shrunk = 0.5 * (shrunk + shrunk.T)
    return shrunk, shrinkage


def cov_to_corr(cov: np.ndarray) -> np.ndarray:
    """Convert covariance matrix to a clean correlation matrix in [-1, 1]."""
    mat = _validate_cov(cov)
    diag = np.diag(mat)
    std = np.sqrt(np.maximum(diag, 0.0))
    outer = np.outer(std, std)
    corr = np.zeros_like(mat)
    valid = outer > 1e-30
    corr[valid] = mat[valid] / outer[valid]
    corr = np.clip(corr, -1.0, 1.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr


def portfolio_variance(weights: np.ndarray, cov: np.ndarray) -> float:
    """Return portfolio variance w^T Sigma w."""
    w = np.asarray(weights, dtype=np.float64)
    mat = _validate_cov(cov)
    return float(w @ mat @ w)


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Return fractional risk contribution of each asset (sums to 1)."""
    w = np.asarray(weights, dtype=np.float64)
    mat = _validate_cov(cov)
    mrc = mat @ w
    total_var = float(w @ mrc)
    if total_var <= 1e-30:
        return np.full(w.shape, 1.0 / float(w.shape[0]), dtype=np.float64)
    return (w * mrc) / total_var


def equal_weight(n_assets: int) -> np.ndarray:
    """1/N equal-weight portfolio."""
    if n_assets < 1:
        raise ValueError(f"n_assets must be >= 1, got {n_assets}")
    return np.full(n_assets, 1.0 / float(n_assets), dtype=np.float64)


def min_variance_weights(
    cov: np.ndarray,
    long_only: bool = True,
    ridge: float = 1e-10,
    tol: float = 1e-11,
    max_iter: int = 2000,
) -> np.ndarray:
    """Minimum-variance portfolio weights.

    Unconstrained uses the closed-form GMV solution; long-only minimizes
    0.5 w^T Sigma w over the probability simplex via spectral projected gradient.
    """
    mat = _validate_cov(cov)
    n = mat.shape[0]
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    scale = max(float(np.trace(mat)) / float(n), 1e-12)
    sigma = mat + (ridge * scale) * np.eye(n, dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)

    if not long_only:
        inv_ones = np.linalg.solve(sigma, ones)
        return inv_ones / float(ones @ inv_ones)

    w = equal_weight(n)
    g = sigma @ w
    eig_max = float(np.max(np.linalg.eigvalsh(sigma)))
    alpha = 1.0 / max(eig_max, 1e-12)

    for _ in range(max_iter):
        lam = float(w @ g)
        # KKT optimality residual on the probability simplex
        pos_mask = w > 1e-12
        pos_res = float(np.max(np.abs(g[pos_mask] - lam))) if np.any(pos_mask) else 0.0
        zero_res = float(np.max(np.maximum(lam - g[~pos_mask], 0.0))) if np.any(~pos_mask) else 0.0
        if max(pos_res, zero_res) <= tol * scale:
            break

        w_cand = _project_simplex(w - alpha * g)
        d = w_cand - w
        if float(np.linalg.norm(d)) <= 1e-15:
            break

        gd = float(g @ d)
        sd = sigma @ d
        dsd = float(d @ sd)
        # Exact quadratic line search on [0, 1] along feasible descent direction
        step = 1.0 if dsd <= 1e-30 else float(np.clip(-gd / dsd, 0.0, 1.0))
        w_new = w + step * d
        g_new = g + step * sd

        if dsd > 1e-30:
            alpha = float(np.clip((d @ d) / dsd, 1e-8 / scale, 1e8 / scale))
        else:
            alpha = 1.0 / max(eig_max, 1e-12)

        w, g = w_new, g_new

    w = np.maximum(w, 0.0)
    return w / float(np.sum(w))


def risk_parity_weights(
    cov: np.ndarray,
    budgets: np.ndarray | None = None,
    tol: float = 1e-11,
    max_iter: int = 1000,
) -> np.ndarray:
    """Risk-budgeting / Equal Risk Contribution weights via cyclical coordinate descent.

    Solves the convex Spinu (2013) / Griveau-Billion et al. (2013) formulation:
    min_{y > 0} 0.5 y^T Sigma y - sum_i b_i ln(y_i), then w = y / sum(y).
    """
    mat = _validate_cov(cov)
    n = mat.shape[0]
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    if budgets is None:
        b = equal_weight(n)
    else:
        b = np.asarray(budgets, dtype=np.float64)
        if b.shape != (n,) or np.any(b <= 0.0) or not np.all(np.isfinite(b)):
            raise ValueError("budgets must be a finite positive 1D array of length N")
        b = b / float(np.sum(b))

    diag = np.diag(mat)
    if np.any(diag <= 0.0):
        raise ValueError("Covariance matrix diagonal entries must be strictly positive")

    # Normalize scale for numerical stability; optimal weights are scale-invariant
    scale = float(np.mean(diag))
    sigma = mat / scale
    s_diag = np.diag(sigma)

    # Ensure strictly positive definiteness if sample matrix is singular
    min_eig = float(np.min(np.linalg.eigvalsh(sigma)))
    if min_eig <= 1e-10:
        sigma = sigma + (1e-10 - min_eig) * np.eye(n, dtype=np.float64)
        s_diag = np.diag(sigma)

    y = b / np.sqrt(s_diag)
    y = y / float(np.sum(y))
    sy = sigma @ y

    for _ in range(max_iter):
        for i in range(n):
            a = float(s_diag[i])
            c = float(sy[i] - a * y[i])
            disc = math.sqrt(c * c + 4.0 * a * float(b[i]))
            if c >= 0.0:
                y_new = (2.0 * float(b[i])) / (c + disc)
            else:
                y_new = (-c + disc) / (2.0 * a)
            delta = y_new - float(y[i])
            if delta != 0.0:
                y[i] = y_new
                sy += sigma[:, i] * delta

        w = y / float(np.sum(y))
        rc = risk_contributions(w, sigma)
        if float(np.max(np.abs(rc / b - 1.0))) <= tol:
            return w

    return y / float(np.sum(y))


def single_linkage_clustering(dist: np.ndarray) -> np.ndarray:
    """Pure-NumPy single-linkage agglomerative clustering matching SciPy's format.

    Returns linkage matrix of shape ``(N - 1, 4)`` with columns
    ``[cluster_a, cluster_b, distance, cluster_size]``.
    """
    d = np.asarray(dist, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] != d.shape[1] or d.shape[0] < 1:
        raise ValueError(f"Expected square distance matrix, got shape {d.shape}")
    n = d.shape[0]
    if n == 1:
        return np.empty((0, 4), dtype=np.float64)

    work = 0.5 * (d + d.T)
    np.fill_diagonal(work, np.inf)

    # Track active clusters via mutable arrays; merged slot keeps the new cluster id
    cluster_ids = np.arange(n, dtype=np.int64)
    cluster_sizes = np.ones(n, dtype=np.int64)
    active = np.ones(n, dtype=bool)
    linkage = np.empty((n - 1, 4), dtype=np.float64)

    for step in range(n - 1):
        masked = work.copy()
        inactive_idx = np.nonzero(~active)[0]
        if inactive_idx.size:
            masked[inactive_idx, :] = np.inf
            masked[:, inactive_idx] = np.inf

        flat_idx = int(np.argmin(masked))
        i, j = divmod(flat_idx, n)
        if i > j:
            i, j = j, i
        dist_ij = float(masked[i, j])

        id_a = int(cluster_ids[i])
        id_b = int(cluster_ids[j])
        if id_a > id_b:
            id_a, id_b = id_b, id_a
        new_size = int(cluster_sizes[i] + cluster_sizes[j])
        linkage[step] = (float(id_a), float(id_b), dist_ij, float(new_size))

        # Single-linkage update: distance to merged cluster is min of both distances
        merged_dists = np.minimum(work[i, :], work[j, :])
        work[i, :] = merged_dists
        work[:, i] = merged_dists
        work[i, i] = np.inf
        active[j] = False
        cluster_ids[i] = n + step
        cluster_sizes[i] = new_size

    return linkage


def quasi_diagonalize(linkage: np.ndarray, n_assets: int) -> list[int]:
    """Return leaf ordering from a single-linkage matrix (iterative DFS)."""
    if n_assets <= 1:
        return list(range(n_assets))
    if linkage.shape != (n_assets - 1, 4):
        raise ValueError(
            f"Expected linkage shape ({n_assets - 1}, 4), got {linkage.shape}"
        )

    root = 2 * n_assets - 2
    stack = [root]
    order: list[int] = []
    while stack:
        node = stack.pop()
        if node < n_assets:
            order.append(node)
        else:
            row = linkage[node - n_assets]
            left = int(row[0])
            right = int(row[1])
            stack.append(right)
            stack.append(left)
    return order


def _cluster_variance(cov: np.ndarray, items: list[int]) -> float:
    sub = cov[np.ix_(items, items)]
    diag = np.diag(sub)
    inv_diag = 1.0 / np.maximum(diag, 1e-30)
    ivp = inv_diag / float(np.sum(inv_diag))
    return float(ivp @ sub @ ivp)


def hierarchical_risk_parity_weights(
    cov: np.ndarray,
    corr: np.ndarray | None = None,
) -> np.ndarray:
    """Hierarchical Risk Parity (Lopez de Prado, 2016) in pure NumPy.

    Steps: correlation-distance single-linkage clustering, quasi-diagonalization,
    and recursive bisection with inverse-variance cluster weighting.
    """
    mat = _validate_cov(cov)
    n = mat.shape[0]
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    corr_mat = cov_to_corr(mat) if corr is None else np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr_mat, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr_mat), 0.0))
    np.fill_diagonal(dist, 0.0)

    linkage = single_linkage_clustering(dist)
    sort_ix = quasi_diagonalize(linkage, n)

    weights = np.ones(n, dtype=np.float64)
    clusters: list[list[int]] = [sort_ix]
    while clusters:
        next_clusters: list[list[int]] = []
        for items in clusters:
            if len(items) <= 1:
                continue
            mid = len(items) // 2
            left = items[:mid]
            right = items[mid:]
            var_left = _cluster_variance(mat, left)
            var_right = _cluster_variance(mat, right)
            denom = var_left + var_right
            alpha = 0.5 if denom <= 1e-30 else 1.0 - var_left / denom
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    weights = np.maximum(weights, 0.0)
    return weights / float(np.sum(weights))


def allocate_portfolio(
    returns: np.ndarray,
    method: str,
    use_shrinkage: bool = True,
) -> np.ndarray:
    """Estimate covariance from returns and compute allocation weights."""
    arr = _validate_returns_2d(returns)
    if method == "equal_weight":
        return equal_weight(arr.shape[1])
    cov = ledoit_wolf_cov(arr)[0] if use_shrinkage else sample_cov(arr)
    if method == "min_variance":
        return min_variance_weights(cov, long_only=True)
    if method == "risk_parity":
        return risk_parity_weights(cov)
    if method == "hrp":
        return hierarchical_risk_parity_weights(cov)
    raise ValueError(f"Unknown allocation method: {method!r}")


# ---------------------------------------------------------------------------
# Leak-free cross-validation: Purged K-Fold and CPCV
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CPCVSplit:
    """Single combinatorial purged cross-validation split."""

    split_id: int
    test_groups: tuple[int, ...]
    train_idx: np.ndarray
    test_idx: np.ndarray
    test_group_indices: dict[int, np.ndarray]


def _purge_and_embargo_mask(
    n_samples: int,
    test_blocks: list[np.ndarray],
    label_ends: np.ndarray,
    embargo_steps: int,
) -> np.ndarray:
    """Boolean mask of training samples surviving purging and embargo."""
    idx = np.arange(n_samples, dtype=np.int64)
    keep = np.ones(n_samples, dtype=bool)
    for block in test_blocks:
        if block.size == 0:
            continue
        t_start = int(block[0])
        t_end = int(block[-1])
        max_test_t1 = int(np.max(label_ends[block]))

        # Remove the test block itself
        keep[block] = False
        # Purge any sample whose label interval overlaps [t_start, max_test_t1]
        overlap = (idx <= max_test_t1) & (label_ends >= t_start)
        keep &= ~overlap
        # Embargo samples immediately following the test block's latest label end
        if embargo_steps > 0:
            embargo_hi = max_test_t1 + embargo_steps
            embargo_zone = (idx > t_end) & (idx <= embargo_hi)
            keep &= ~embargo_zone
    return keep


def count_label_overlaps(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    label_ends: np.ndarray | None = None,
    embargo_steps: int = 0,
) -> int:
    """Count (train, test) sample pairs violating label-overlap or post-test embargo."""
    tr = np.asarray(train_idx, dtype=np.int64)
    te = np.asarray(test_idx, dtype=np.int64)
    if tr.size == 0 or te.size == 0:
        return 0
    if label_ends is None:
        ends = np.arange(int(max(np.max(tr), np.max(te))) + 1, dtype=np.int64)
    else:
        ends = np.asarray(label_ends, dtype=np.int64)

    # Check direct interval overlap: [i, end_i] intersects [j, end_j]
    tr_start = tr[:, None]
    tr_end = ends[tr][:, None]
    te_start = te[None, :]
    te_end = ends[te][None, :]

    overlap = (tr_start <= te_end) & (tr_end >= te_start)
    if embargo_steps > 0:
        embargo_violation = (tr_start > te_start) & (tr_start <= te_end + embargo_steps)
        bad = overlap | embargo_violation
    else:
        bad = overlap
    return int(np.sum(bad))


def purged_kfold_splits(
    n_samples: int,
    n_splits: int = 5,
    label_ends: np.ndarray | None = None,
    embargo_pct: float = 0.0,
    embargo_steps: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Purged K-Fold cross-validation with configurable post-test embargo."""
    if n_splits < 2 or n_splits > n_samples:
        raise ValueError(f"n_splits must be in [2, {n_samples}], got {n_splits}")
    ends = _validate_label_ends(n_samples, label_ends)
    embargo = _resolve_embargo(n_samples, embargo_pct, embargo_steps)

    groups = np.array_split(np.arange(n_samples, dtype=np.int64), n_splits)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for test_idx in groups:
        keep = _purge_and_embargo_mask(n_samples, [test_idx], ends, embargo)
        train_idx = np.nonzero(keep)[0].astype(np.int64)
        splits.append((train_idx, test_idx))
    return splits


def cpcv_num_paths(n_groups: int, n_test_groups: int) -> int:
    """Number of full backtest paths phi(N, k) = C(N - 1, k - 1)."""
    if not (1 <= n_test_groups < n_groups):
        raise ValueError(
            f"Need 1 <= n_test_groups < n_groups, got k={n_test_groups}, N={n_groups}"
        )
    return math.comb(n_groups - 1, n_test_groups - 1)


def cpcv_splits(
    n_samples: int,
    n_groups: int = 6,
    n_test_groups: int = 2,
    label_ends: np.ndarray | None = None,
    embargo_pct: float = 0.0,
    embargo_steps: int | None = None,
) -> list[CPCVSplit]:
    """Combinatorial Purged Cross-Validation (Lopez de Prado, AFML Ch. 12)."""
    if n_groups < 2 or n_groups > n_samples:
        raise ValueError(f"n_groups must be in [2, {n_samples}], got {n_groups}")
    if not (1 <= n_test_groups < n_groups):
        raise ValueError(
            f"Need 1 <= n_test_groups < n_groups, got k={n_test_groups}, N={n_groups}"
        )
    ends = _validate_label_ends(n_samples, label_ends)
    embargo = _resolve_embargo(n_samples, embargo_pct, embargo_steps)

    groups = np.array_split(np.arange(n_samples, dtype=np.int64), n_groups)
    result: list[CPCVSplit] = []
    for split_id, test_group_combo in enumerate(combinations(range(n_groups), n_test_groups)):
        test_blocks = [groups[g] for g in test_group_combo]
        keep = _purge_and_embargo_mask(n_samples, test_blocks, ends, embargo)
        train_idx = np.nonzero(keep)[0].astype(np.int64)
        test_idx = np.concatenate(test_blocks)
        group_map = {g: groups[g] for g in test_group_combo}
        result.append(
            CPCVSplit(
                split_id=split_id,
                test_groups=test_group_combo,
                train_idx=train_idx,
                test_idx=test_idx,
                test_group_indices=group_map,
            )
        )
    return result


def cpcv_backtest_paths(
    n_groups: int,
    n_test_groups: int,
    splits: list[CPCVSplit],
    group_oos_returns: dict[tuple[int, int], np.ndarray],
) -> np.ndarray:
    """Reconstruct phi(N, k) complete non-overlapping OOS backtest paths.

    ``group_oos_returns`` maps ``(split_id, group_id) -> 1D return array`` for
    every group appearing in ``split.test_groups``.
    """
    n_paths = cpcv_num_paths(n_groups, n_test_groups)
    group_slots: list[list[np.ndarray]] = [[] for _ in range(n_groups)]
    for split in splits:
        for g in split.test_groups:
            group_slots[g].append(np.asarray(group_oos_returns[(split.split_id, g)], dtype=np.float64))

    for g in range(n_groups):
        if len(group_slots[g]) != n_paths:
            raise ValueError(
                f"Group {g} has {len(group_slots[g])} OOS segments, expected {n_paths}"
            )

    paths = []
    for p in range(n_paths):
        paths.append(np.concatenate([group_slots[g][p] for g in range(n_groups)]))
    return np.vstack(paths)


# ---------------------------------------------------------------------------
# Backtest overfitting diagnostics: PBO, PSR, DSR
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PBOResult:
    """Output of Combinatorially Symmetric Cross-Validation (PBO)."""

    pbo: float
    prob_loss_oos: float
    degradation_slope: float
    degradation_intercept: float
    median_logit: float
    is_sharpes: np.ndarray
    oos_sharpes: np.ndarray
    omega: np.ndarray
    logits: np.ndarray
    n_combinations: int


def _average_ranks_1d(values: np.ndarray) -> np.ndarray:
    """1-indexed average ranks with proper tie handling (pure NumPy)."""
    n = values.shape[0]
    order = np.argsort(values, kind="mergesort")
    sorted_v = values[order]
    ranks = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_v[end] == sorted_v[start]:
            end += 1
        avg_rank = 0.5 * (float(start + 1) + float(end))
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def probability_of_backtest_overfitting(
    performance_matrix: np.ndarray,
    n_partitions: int = 8,
) -> PBOResult:
    """Probability of Backtest Overfitting via CSCV (Bailey et al., 2017).

    ``performance_matrix`` has shape ``(T, M)`` with T periods and M trials.
    """
    mat = _validate_returns_2d(performance_matrix)
    t_len, n_trials = mat.shape
    if n_trials < 2:
        raise ValueError(f"Need at least 2 strategy trials for PBO, got {n_trials}")
    if n_partitions < 2 or n_partitions % 2 != 0 or n_partitions > t_len:
        raise ValueError(
            f"n_partitions must be an even integer in [2, {t_len}], got {n_partitions}"
        )

    blocks = np.array_split(mat, n_partitions, axis=0)
    # Shift by column mean solely for variance computation to prevent cancellation
    col_shift = np.mean(mat, axis=0)
    block_n = np.array([b.shape[0] for b in blocks], dtype=np.float64)
    block_sum = np.vstack([np.sum(b, axis=0) for b in blocks])
    block_shift_sum = np.vstack([np.sum(b - col_shift, axis=0) for b in blocks])
    block_shift_sq = np.vstack([np.sum((b - col_shift) ** 2, axis=0) for b in blocks])

    total_n = float(t_len)
    total_sum = np.sum(block_sum, axis=0)
    total_shift_sum = np.sum(block_shift_sum, axis=0)
    total_shift_sq = np.sum(block_shift_sq, axis=0)

    def _subset_sharpe(n_sub: float, sum_sub: np.ndarray, s_shift: np.ndarray, sq_shift: np.ndarray) -> np.ndarray:
        mu = sum_sub / n_sub
        mean_shift = s_shift / n_sub
        ss = np.maximum(sq_shift - n_sub * mean_shift * mean_shift, 0.0)
        std = np.sqrt(ss / max(n_sub - 1.0, 1.0))
        sr = np.zeros(n_trials, dtype=np.float64)
        valid = std > 1e-30
        sr[valid] = mu[valid] / std[valid]
        return sr

    half = n_partitions // 2
    n_combos = math.comb(n_partitions, half)
    is_sharpes = np.empty(n_combos, dtype=np.float64)
    oos_sharpes = np.empty(n_combos, dtype=np.float64)
    omega = np.empty(n_combos, dtype=np.float64)
    logits = np.empty(n_combos, dtype=np.float64)

    for idx, combo in enumerate(combinations(range(n_partitions), half)):
        c = list(combo)
        n_is = float(np.sum(block_n[c]))
        sum_is = np.sum(block_sum[c], axis=0)
        sh_is = np.sum(block_shift_sum[c], axis=0)
        sq_is = np.sum(block_shift_sq[c], axis=0)

        n_oos = total_n - n_is
        sum_oos = total_sum - sum_is
        sh_oos = total_shift_sum - sh_is
        sq_oos = total_shift_sq - sq_is

        sr_is = _subset_sharpe(n_is, sum_is, sh_is, sq_is)
        sr_oos = _subset_sharpe(n_oos, sum_oos, sh_oos, sq_oos)

        best_is = int(np.argmax(sr_is))
        is_sharpes[idx] = float(sr_is[best_is])
        oos_sharpes[idx] = float(sr_oos[best_is])

        ranks = _average_ranks_1d(sr_oos)
        w = float(ranks[best_is]) / float(n_trials + 1)
        w = float(np.clip(w, _EPS, 1.0 - _EPS))
        omega[idx] = w
        logits[idx] = math.log(w / (1.0 - w))

    pbo = float(np.mean(logits < 0.0))
    prob_loss = float(np.mean(oos_sharpes < 0.0))

    x_var = float(np.var(is_sharpes))
    if x_var <= 1e-30:
        slope = 0.0
        intercept = float(np.mean(oos_sharpes))
    else:
        slope = float(np.cov(is_sharpes, oos_sharpes, ddof=0)[0, 1] / x_var)
        intercept = float(np.mean(oos_sharpes) - slope * np.mean(is_sharpes))

    return PBOResult(
        pbo=pbo,
        prob_loss_oos=prob_loss,
        degradation_slope=slope,
        degradation_intercept=intercept,
        median_logit=float(np.median(logits)),
        is_sharpes=is_sharpes,
        oos_sharpes=oos_sharpes,
        omega=omega,
        logits=logits,
        n_combinations=n_combos,
    )


@dataclass(frozen=True)
class PSRResult:
    """Probabilistic Sharpe Ratio output (per-period & annualized)."""

    prob: float
    sr_obs: float
    sr_obs_annualized: float
    sr_benchmark: float
    sr_benchmark_annualized: float
    skewness: float
    kurtosis: float
    n_obs: int


@dataclass(frozen=True)
class DSRResult:
    """Deflated Sharpe Ratio output (Bailey & Lopez de Prado, 2014)."""

    prob: float
    sr_obs: float
    sr_obs_annualized: float
    sr_expected_max: float
    sr_expected_max_annualized: float
    trial_sr_std: float
    skewness: float
    kurtosis: float
    n_obs: int
    n_trials: int


def probabilistic_sharpe_ratio_from_stats(
    sr_obs: float,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    sr_benchmark: float = 0.0,
) -> float:
    """PSR(SR*) = Phi((SR - SR*) * sqrt(T - 1) / sqrt(1 - g3*SR + (g4 - 1)/4 * SR^2))."""
    if n_obs < 2:
        raise ValueError(f"n_obs must be >= 2, got {n_obs}")
    denom_sq = 1.0 - skewness * sr_obs + 0.25 * (kurtosis - 1.0) * (sr_obs * sr_obs)
    denom_sq = max(denom_sq, _EPS)
    z = (sr_obs - sr_benchmark) * math.sqrt(float(n_obs - 1)) / math.sqrt(denom_sq)
    return _std_norm_cdf(z)


def probabilistic_sharpe_ratio(
    returns_1d: np.ndarray,
    sr_benchmark: float = 0.0,
    annualization_factor: float = 252.0,
) -> PSRResult:
    """Compute PSR from 1D per-period returns (benchmark SR is also per-period)."""
    r = np.asarray(returns_1d, dtype=np.float64)
    mu, std, skew, kurt = _sample_moments(r)
    sr_obs = 0.0 if std <= 1e-30 else mu / std
    prob = probabilistic_sharpe_ratio_from_stats(
        sr_obs=sr_obs,
        n_obs=r.shape[0],
        skewness=skew,
        kurtosis=kurt,
        sr_benchmark=sr_benchmark,
    )
    ann = math.sqrt(annualization_factor)
    return PSRResult(
        prob=prob,
        sr_obs=sr_obs,
        sr_obs_annualized=sr_obs * ann,
        sr_benchmark=sr_benchmark,
        sr_benchmark_annualized=sr_benchmark * ann,
        skewness=skew,
        kurtosis=kurt,
        n_obs=int(r.shape[0]),
    )


def expected_max_sharpe(trial_sr_std: float, n_trials: int) -> float:
    """Expected maximum Sharpe under M independent trials (Bailey & LdP 2014 eq. 6)."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if trial_sr_std < 0.0:
        raise ValueError(f"trial_sr_std must be >= 0, got {trial_sr_std}")
    if n_trials == 1 or trial_sr_std == 0.0:
        return 0.0
    z1 = _std_norm_ppf(1.0 - 1.0 / float(n_trials))
    z2 = _std_norm_ppf(1.0 - 1.0 / (float(n_trials) * math.e))
    return trial_sr_std * ((1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2)


def deflated_sharpe_ratio_from_stats(
    sr_obs: float,
    n_obs: int,
    skewness: float,
    kurtosis: float,
    trial_sr_std: float,
    n_trials: int,
) -> float:
    """DSR directly from summary moments and trial Sharpe dispersion."""
    sr0 = expected_max_sharpe(trial_sr_std=trial_sr_std, n_trials=n_trials)
    return probabilistic_sharpe_ratio_from_stats(
        sr_obs=sr_obs,
        n_obs=n_obs,
        skewness=skewness,
        kurtosis=kurtosis,
        sr_benchmark=sr0,
    )


def deflated_sharpe_ratio(
    returns_1d: np.ndarray,
    trial_sharpes: np.ndarray,
    n_trials: int | None = None,
    annualization_factor: float = 252.0,
) -> DSRResult:
    """Compute DSR for a selected strategy against per-period ``trial_sharpes``."""
    r = np.asarray(returns_1d, dtype=np.float64)
    trials = np.asarray(trial_sharpes, dtype=np.float64)
    if trials.ndim != 1 or trials.shape[0] < 1:
        raise ValueError("trial_sharpes must be a non-empty 1D array")
    m = int(trials.shape[0]) if n_trials is None else int(n_trials)
    if m < 1:
        raise ValueError(f"n_trials must be >= 1, got {m}")

    mu, std, skew, kurt = _sample_moments(r)
    sr_obs = 0.0 if std <= 1e-30 else mu / std
    trial_std = float(np.std(trials, ddof=1)) if trials.shape[0] >= 2 else 0.0
    sr0 = expected_max_sharpe(trial_sr_std=trial_std, n_trials=m)
    prob = probabilistic_sharpe_ratio_from_stats(
        sr_obs=sr_obs,
        n_obs=r.shape[0],
        skewness=skew,
        kurtosis=kurt,
        sr_benchmark=sr0,
    )
    ann = math.sqrt(annualization_factor)
    return DSRResult(
        prob=prob,
        sr_obs=sr_obs,
        sr_obs_annualized=sr_obs * ann,
        sr_expected_max=sr0,
        sr_expected_max_annualized=sr0 * ann,
        trial_sr_std=trial_std,
        skewness=skew,
        kurtosis=kurt,
        n_obs=int(r.shape[0]),
        n_trials=m,
    )


# ---------------------------------------------------------------------------
# Synthetic data generators & honest walk-forward research benchmark
# ---------------------------------------------------------------------------


def _clustered_covariance(n_assets: int = 8) -> np.ndarray:
    """Construct an SPD covariance matrix with two correlated blocks plus low-vol assets."""
    corr = np.full((n_assets, n_assets), 0.10, dtype=np.float64)
    half = n_assets // 2
    for i in range(half):
        for j in range(half):
            corr[i, j] = 0.72
    for i in range(half, n_assets):
        for j in range(half, n_assets):
            corr[i, j] = 0.62
    np.fill_diagonal(corr, 1.0)
    vols = np.linspace(0.008, 0.018, n_assets, dtype=np.float64)
    cov = np.outer(vols, vols) * corr
    return 0.5 * (cov + cov.T)


def simulate_regime_factor_data(
    n_samples: int = 1600,
    n_assets: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a two-regime switching multi-factor return panel with planted signal.

    Returns ``(returns, factor_signal, regimes)`` with shapes
    ``(T, N), (T, 3), (T,)``.
    """
    rng = np.random.default_rng(seed)
    cov_base = _clustered_covariance(n_assets)
    chol_base = np.linalg.cholesky(cov_base)

    # Regime transition matrix: persistent risk-on (0) and risk-off (1)
    p_stay = (0.96, 0.92)
    regimes = np.zeros(n_samples, dtype=np.int64)
    for t in range(1, n_samples):
        stay = p_stay[int(regimes[t - 1])]
        regimes[t] = regimes[t - 1] if rng.random() < stay else 1 - regimes[t - 1]

    # Causal factor states observed at t-1 driving return at t
    f_mom = np.zeros(n_samples, dtype=np.float64)
    f_rev = np.zeros(n_samples, dtype=np.float64)
    f_reg = np.zeros(n_samples, dtype=np.float64)
    for t in range(1, n_samples):
        f_mom[t] = 0.85 * f_mom[t - 1] + rng.normal(0.0, 0.55)
        f_rev[t] = -0.35 * f_rev[t - 1] + rng.normal(0.0, 0.90)
        f_reg[t] = 1.0 if regimes[t - 1] == 0 else -1.0

    # Asset exposures (positive tilt in regime 0, defensive rotation in regime 1)
    b_mom = np.linspace(0.0014, 0.0022, n_assets)
    b_rev = np.linspace(-0.0010, 0.0012, n_assets)
    b_reg = np.concatenate([np.full(n_assets // 2, 0.0010), np.full(n_assets - n_assets // 2, -0.0005)])

    returns = np.empty((n_samples, n_assets), dtype=np.float64)
    for t in range(n_samples):
        vol_mult = 1.0 if regimes[t] == 0 else 1.65
        drift = b_mom * f_mom[t] + b_rev * f_rev[t] + b_reg * f_reg[t]
        returns[t] = drift + vol_mult * (chol_base @ rng.standard_normal(n_assets))

    factors = np.column_stack([f_mom, f_rev, f_reg])
    return returns, factors, regimes


def simulate_random_walk_data(
    n_samples: int = 1600,
    n_assets: int = 8,
    seed: int = 123,
) -> np.ndarray:
    """Simulate zero-drift i.i.d. Gaussian returns matched in covariance."""
    rng = np.random.default_rng(seed)
    cov = _clustered_covariance(n_assets)
    chol = np.linalg.cholesky(cov)
    return rng.standard_normal((n_samples, n_assets)) @ chol.T


def _build_causal_features(market_ret: np.ndarray) -> np.ndarray:
    """Build causal (t-1 only) momentum, mean-reversion, and volatility features."""
    t_len = market_ret.shape[0]
    feats = np.zeros((t_len, 4), dtype=np.float64)
    for t in range(20, t_len):
        w20 = market_ret[t - 20 : t]
        w5 = market_ret[t - 5 : t]
        feats[t, 0] = float(np.mean(w20)) / (float(np.std(w20)) + 1e-6)  # 20d momentum
        feats[t, 1] = -float(np.mean(w5)) / (float(np.std(w20)) + 1e-6)  # 5d mean reversion
        feats[t, 2] = float(np.std(w20))  # trailing vol
        feats[t, 3] = market_ret[t - 1]  # 1d lag
    return feats


def _fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> tuple[np.ndarray, float]:
    """Closed-form ridge regression with unpenalized intercept."""
    x_mean = np.mean(x, axis=0)
    x_std = np.std(x, axis=0)
    x_std = np.where(x_std < 1e-8, 1.0, x_std)
    xs = (x - x_mean) / x_std
    y_mean = float(np.mean(y))
    yc = y - y_mean
    a = xs.T @ xs + alpha * np.eye(xs.shape[1], dtype=np.float64)
    w_s = np.linalg.solve(a, xs.T @ yc)
    w = w_s / x_std
    b = y_mean - float(x_mean @ w)
    return w, b


def _walk_forward_eval(
    features: np.ndarray,
    market_ret: np.ndarray,
    horizon: int = 5,
    embargo_steps: int = 5,
    train_window: int = 400,
    rebalance_step: int = 20,
) -> dict[str, dict[str, float]]:
    """Run purged walk-forward evaluation comparing signals vs baselines."""
    t_len = market_ret.shape[0]
    # Forward H-day cumulative return label for ridge target (overlapping labels)
    fwd_y = np.zeros(t_len, dtype=np.float64)
    for t in range(t_len - horizon):
        fwd_y[t] = float(np.sum(market_ret[t : t + horizon]))

    oos_slice_start = train_window + horizon + embargo_steps
    strat_names = ("zero_return", "buy_and_hold", "ridge_signal", "momentum_20d", "mean_rev_5d")
    oos_rets: dict[str, list[float]] = {k: [] for k in strat_names}

    for test_start in range(oos_slice_start, t_len - horizon, rebalance_step):
        test_end = min(test_start + rebalance_step, t_len - horizon)
        # Strict purge + embargo gap: training label ends strictly before test_start - embargo
        train_hi = test_start - horizon - embargo_steps
        train_lo = max(20, train_hi - train_window)
        if train_hi - train_lo < 50:
            continue

        x_tr = features[train_lo:train_hi]
        y_tr = fwd_y[train_lo:train_hi]
        w_r, b_r = _fit_ridge(x_tr, y_tr, alpha=25.0)

        for t in range(test_start, test_end):
            r_t = float(market_ret[t])
            pred_r = float(features[t] @ w_r + b_r)
            pos_ridge = math.tanh(pred_r * 80.0)
            pos_mom = math.tanh(float(features[t, 0]) * 1.5)
            pos_rev = math.tanh(float(features[t, 1]) * 1.5)

            oos_rets["zero_return"].append(0.0)
            oos_rets["buy_and_hold"].append(r_t)
            oos_rets["ridge_signal"].append(pos_ridge * r_t)
            oos_rets["momentum_20d"].append(pos_mom * r_t)
            oos_rets["mean_rev_5d"].append(pos_rev * r_t)

    summary: dict[str, dict[str, float]] = {}
    for name in strat_names:
        arr = np.asarray(oos_rets[name], dtype=np.float64)
        sr_ann = _annualized_sharpe(arr)
        mdd = _max_drawdown(arr)
        psr = probabilistic_sharpe_ratio(arr, sr_benchmark=0.0).prob if name != "zero_return" else 0.5
        ann_ret = float(np.mean(arr) * 252.0)
        summary[name] = {
            "ann_ret_pct": ann_ret * 100.0,
            "sharpe": sr_ann,
            "max_dd_pct": mdd * 100.0,
            "psr": psr,
            "n_obs": float(arr.shape[0]),
        }
    return summary


def _simulate_multiple_testing_panel(
    market_ret: np.ndarray,
    n_trials: int = 40,
    seed: int = 7,
) -> tuple[np.ndarray, int, float, DSRResult, PBOResult]:
    """Generate M candidate random timing rules to expose selection bias & overfitting."""
    rng = np.random.default_rng(seed)
    t_len = market_ret.shape[0]
    perf = np.empty((t_len, n_trials), dtype=np.float64)
    for m in range(n_trials):
        lookback = int(rng.integers(2, 60))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        # Randomized exposure matrix to mimic grid-searching noisy heuristics
        jitter = rng.normal(0.0, 0.35, size=t_len)
        pos = np.zeros(t_len, dtype=np.float64)
        for t in range(lookback, t_len):
            sig = sign * float(np.mean(market_ret[t - lookback : t])) * 120.0 + float(jitter[t])
            pos[t] = 1.0 if sig >= 0.0 else -1.0
        perf[:, m] = pos * market_ret

    trial_srs = np.array(
        [
            0.0 if np.std(perf[:, m], ddof=1) <= 1e-30 else float(np.mean(perf[:, m]) / np.std(perf[:, m], ddof=1))
            for m in range(n_trials)
        ],
        dtype=np.float64,
    )
    best_idx = int(np.argmax(trial_srs))
    best_sr_ann = float(trial_srs[best_idx] * math.sqrt(252.0))
    dsr = deflated_sharpe_ratio(perf[:, best_idx], trial_srs)
    pbo = probability_of_backtest_overfitting(perf, n_partitions=8)
    return perf, best_idx, best_sr_ann, dsr, pbo


def run_benchmark() -> str:
    """Execute the full synthetic research benchmark and return a markdown report."""
    n_samples = 1600
    n_assets = 8
    horizon = 5
    embargo = 5

    ret_reg, factors_reg, _ = simulate_regime_factor_data(n_samples=n_samples, n_assets=n_assets, seed=42)
    ret_rw = simulate_random_walk_data(n_samples=n_samples, n_assets=n_assets, seed=123)

    # 1. Portfolio allocation comparison (walk-forward out-of-sample on clustered regime panel)
    split_idx = 800
    train_panel = ret_reg[:split_idx]
    test_panel = ret_reg[split_idx:]
    cov_lw, lw_delta = ledoit_wolf_cov(train_panel)
    allocs = {
        "Equal Weight (1/N)": equal_weight(n_assets),
        "Min Variance (LW)": min_variance_weights(cov_lw, long_only=True),
        "Risk Parity (ERC)": risk_parity_weights(cov_lw),
        "HRP (NumPy)": hierarchical_risk_parity_weights(cov_lw),
    }

    # 2. Leakage audit: naive K-Fold vs Purged K-Fold vs CPCV
    label_ends = np.minimum(np.arange(n_samples) + horizon - 1, n_samples - 1)
    naive_groups = np.array_split(np.arange(n_samples, dtype=np.int64), 5)
    naive_leaks = 0
    for g in naive_groups:
        tr = np.setdiff1d(np.arange(n_samples, dtype=np.int64), g)
        naive_leaks += count_label_overlaps(tr, g, label_ends=label_ends, embargo_steps=0)

    pkf = purged_kfold_splits(n_samples, n_splits=5, label_ends=label_ends, embargo_steps=embargo)
    pkf_leaks = sum(
        count_label_overlaps(tr, te, label_ends=label_ends, embargo_steps=embargo)
        for tr, te in pkf
    )
    cpcv = cpcv_splits(n_samples, n_groups=6, n_test_groups=2, label_ends=label_ends, embargo_steps=embargo)
    cpcv_leaks = sum(
        count_label_overlaps(s.train_idx, s.test_idx, label_ends=label_ends, embargo_steps=embargo)
        for s in cpcv
    )

    # 3. Walk-forward signal vs random-walk honesty check
    mkt_reg = np.mean(ret_reg, axis=1)
    feats_reg = np.column_stack([_build_causal_features(mkt_reg), factors_reg])
    wf_reg = _walk_forward_eval(feats_reg, mkt_reg, horizon=horizon, embargo_steps=embargo)

    mkt_rw = np.mean(ret_rw, axis=1)
    feats_rw = _build_causal_features(mkt_rw)
    wf_rw = _walk_forward_eval(feats_rw, mkt_rw, horizon=horizon, embargo_steps=embargo)

    # 4. Multiple-testing overfitting trap on pure random walk (M=40 trials)
    _, best_rw_idx, best_rw_sr, dsr_rw, pbo_rw = _simulate_multiple_testing_panel(mkt_rw, n_trials=40, seed=7)

    # Compare against planted factor strategy inside a noisy trial grid
    planted_sig = np.column_stack(
        [np.tanh((0.8 * factors_reg[:, 0] + 0.5 * factors_reg[:, 2])) * mkt_reg]
    )
    noise_grid, _, _, _, _ = _simulate_multiple_testing_panel(mkt_reg, n_trials=39, seed=19)
    sig_panel = np.hstack([planted_sig, noise_grid])
    sig_trial_srs = np.array(
        [float(np.mean(sig_panel[:, m]) / (np.std(sig_panel[:, m], ddof=1) + 1e-30)) for m in range(sig_panel.shape[1])]
    )
    dsr_sig = deflated_sharpe_ratio(sig_panel[:, 0], sig_trial_srs)
    pbo_sig = probability_of_backtest_overfitting(sig_panel, n_partitions=8)

    lines: list[str] = [
        "### Portfolio Allocation & CPCV Benchmark",
        f"**Disclaimer:** {DISCLAIMER}",
        "",
        "### Out-of-Sample Portfolio Allocation (Clustered Regime Panel)",
        f"Train: 800 days | OOS Test: 800 days | Assets: {n_assets} | Ledoit-Wolf shrinkage delta: {lw_delta:.4f}",
        "",
        "| Allocator | OOS Ann. Vol (%) | OOS Sharpe | Max DD (%) | HHI Conc. | Max RC Dev |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, w in allocs.items():
        r_oos = test_panel @ w
        vol = float(np.std(r_oos, ddof=1) * math.sqrt(252.0) * 100.0)
        sr = _annualized_sharpe(r_oos)
        mdd = _max_drawdown(r_oos) * 100.0
        hhi = float(np.sum(w * w))
        rc = risk_contributions(w, cov_lw)
        max_rc_dev = float(np.max(np.abs(rc - 1.0 / n_assets)))
        lines.append(
            f"| {name} | {vol:.2f} | {sr:+.2f} | {mdd:.2f} | {hhi:.3f} | {max_rc_dev:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Label-Overlap Leakage Audit (H=5 Horizon, Embargo=5)",
            "| Scheme | Splits | Backtest Paths | Overlapping/Violating Pairs |",
            "| --- | ---: | ---: | ---: |",
            f"| Naive K-Fold (no purge) | 5 | 1 | {naive_leaks} |",
            f"| Purged K-Fold + Embargo | 5 | 1 | {pkf_leaks} |",
            f"| CPCV (N=6, k=2) + Embargo | {len(cpcv)} | {cpcv_num_paths(6, 2)} | {cpcv_leaks} |",
            "",
            "### Walk-Forward Comparison: Planted Regime/Factor Signal",
            "| Strategy | OOS Ann. Ret (%) | OOS Sharpe | Max DD (%) | PSR (vs 0) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, label in [
        ("zero_return", "Zero-Return Baseline"),
        ("buy_and_hold", "Buy & Hold (1/N)"),
        ("ridge_signal", "Ridge (Causal+Factor)"),
        ("momentum_20d", "Momentum (20d)"),
        ("mean_rev_5d", "Mean Reversion (5d)"),
    ]:
        m = wf_reg[key]
        lines.append(
            f"| {label} | {m['ann_ret_pct']:+.2f} | {m['sharpe']:+.2f} | {m['max_dd_pct']:.2f} | {m['psr']:.3f} |"
        )

    lines.extend(
        [
            "",
            "### Walk-Forward Comparison: Pure Random Walk (Zero True Edge)",
            "| Strategy | OOS Ann. Ret (%) | OOS Sharpe | Max DD (%) | PSR (vs 0) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, label in [
        ("zero_return", "Zero-Return Baseline"),
        ("buy_and_hold", "Buy & Hold (1/N)"),
        ("ridge_signal", "Ridge (Causal)"),
        ("momentum_20d", "Momentum (20d)"),
        ("mean_rev_5d", "Mean Reversion (5d)"),
    ]:
        m = wf_rw[key]
        lines.append(
            f"| {label} | {m['ann_ret_pct']:+.2f} | {m['sharpe']:+.2f} | {m['max_dd_pct']:.2f} | {m['psr']:.3f} |"
        )

    lines.extend(
        [
            "",
            "### Selection-Bias Diagnostics: PBO & Deflated Sharpe Ratio (M=40 Trials)",
            "| Scenario | Naive Best Ann. SR | E[max SR_0] Ann. | DSR | PBO (CSCV S=8) | P(OOS Loss) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| Pure Random Walk (trial #{best_rw_idx}) | {best_rw_sr:+.2f} | "
                f"{dsr_rw.sr_expected_max_annualized:+.2f} | {dsr_rw.prob:.3f} | "
                f"{pbo_rw.pbo:.3f} | {pbo_rw.prob_loss_oos:.3f} |"
            ),
            (
                f"| Planted Factor + 39 Noise Trials | {dsr_sig.sr_obs_annualized:+.2f} | "
                f"{dsr_sig.sr_expected_max_annualized:+.2f} | {dsr_sig.prob:.3f} | "
                f"{pbo_sig.pbo:.3f} | {pbo_sig.prob_loss_oos:.3f} |"
            ),
        ]
    )

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
