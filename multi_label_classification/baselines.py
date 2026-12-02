from __future__ import annotations

import math

import numpy as np
from scipy import sparse, special

from _pool.baseline_core import (
    EPS,
    LogLowRankKernel,
    LowRankKernel,
    SymmetricLowRankKernel,
)

def squared_dist(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.maximum(np.sum(x * x, axis=1)[:, None] + np.sum(y * y, axis=1)[None, :] - 2.0 * x @ y.T, 0.0)


def gaussian_positive_feature_kernel_from_supports(
    x: np.ndarray,
    y: np.ndarray,
    epsilon: float,
    target_s: int,
    rng: np.random.Generator,
    squared_cost_scale: float,
    rank_multiplier: float = 1.0,
    log_domain: bool = False,
) -> tuple[LowRankKernel | LogLowRankKernel, int, bool]:
    """Positive random features for exp(-||x-y||^2 / (scale * epsilon))."""
    if epsilon <= 0 or squared_cost_scale <= 0:
        raise ValueError("positive features require positive epsilon and squared-cost scale")
    if rank_multiplier <= 0:
        raise ValueError("positive-feature rank multiplier must be positive")
    if x.shape[1] != y.shape[1]:
        raise ValueError("source and target supports must have the same dimension")

    n, d = x.shape
    m = y.shape[0]
    # A cross-kernel feature map stores both Phi_x (n x r) and Phi_y (m x r).
    # Match the scalar-entry budget s by enforcing (n + m) r <= s.
    rank = max(1, int(math.floor(rank_multiplier * target_s / (n + m))))
    reg = epsilon * squared_cost_scale
    pooled_min = np.minimum(x.min(axis=0), y.min(axis=0))
    pooled_max = np.maximum(x.max(axis=0), y.max(axis=0))
    center = 0.5 * (pooled_min + pooled_max)
    centered_x = x - center
    centered_y = y - center
    radius = max(
        float(np.linalg.norm(centered_x, axis=1).max()),
        float(np.linalg.norm(centered_y, axis=1).max()),
    )
    lambert_arg = radius * radius / (reg * d)
    q = 0.5 * math.exp(float(np.real(special.lambertw(lambert_arg))))
    variance = q * reg / 4.0
    centers = rng.normal(0.0, math.sqrt(variance), size=(rank, d))
    center_norm = np.sum(centers * centers, axis=1)
    log_prefactor = (d / 4.0) * math.log(2.0 * q) - 0.5 * math.log(rank)
    def log_feature_map(z: np.ndarray) -> np.ndarray:
        distances = squared_dist(z, centers)
        return log_prefactor + center_norm[None, :] / (reg * q) - 2.0 * distances / reg

    log_phi_x = log_feature_map(centered_x)
    shared_features = x.shape == y.shape and np.array_equal(x, y)
    log_phi_y = log_phi_x if shared_features else log_feature_map(centered_y)
    if log_domain:
        return (
            LogLowRankKernel(log_left=log_phi_x, log_right=log_phi_y.T),
            rank,
            shared_features,
        )

    min_log = math.log(EPS)
    max_log = 0.5 * (math.log(np.finfo(float).max) - math.log(rank) - 2.0)
    phi_x = np.exp(np.clip(log_phi_x, min_log, max_log))
    phi_y = phi_x if shared_features else np.exp(np.clip(log_phi_y, min_log, max_log))
    return LowRankKernel(left=phi_x, right=phi_y.T), rank, shared_features


def blockwise_topk_flat_indices(
    flat: np.ndarray,
    k: int,
    block_entries: int,
    excluded_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Return exact global top-k finite flat indices using O(k + block_entries) memory."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    if block_entries <= 0:
        raise ValueError("block_entries must be positive")
    if k == 0:
        return np.empty(0, dtype=np.int64)

    excluded = (
        np.unique(np.asarray(excluded_indices, dtype=np.int64))
        if excluded_indices is not None
        else np.empty(0, dtype=np.int64)
    )
    best_indices = np.empty(0, dtype=np.int64)
    best_values = np.empty(0, dtype=float)
    finite_count = 0
    for start in range(0, flat.size, block_entries):
        stop = min(start + block_entries, flat.size)
        values = flat[start:stop]
        valid = np.isfinite(values)
        if excluded.size:
            lo = np.searchsorted(excluded, start, side="left")
            hi = np.searchsorted(excluded, stop, side="left")
            if hi > lo:
                valid[excluded[lo:hi] - start] = False
        local_indices = np.flatnonzero(valid)
        finite_count += int(local_indices.size)
        if local_indices.size > k:
            local_keep = np.argpartition(values[local_indices], -k)[-k:]
            local_indices = local_indices[local_keep]
        candidate_indices = np.concatenate(
            [best_indices, local_indices.astype(np.int64, copy=False) + start]
        )
        candidate_values = np.concatenate([best_values, values[local_indices]])
        if candidate_indices.size > k:
            keep = np.argpartition(candidate_values, -k)[-k:]
            best_indices = candidate_indices[keep]
            best_values = candidate_values[keep]
        else:
            best_indices = candidate_indices
            best_values = candidate_values
    if finite_count < k:
        raise ValueError(f"requested top-{k}, but only {finite_count} eligible finite entries exist")
    return best_indices


def dense_topk_flat_indices(
    flat: np.ndarray,
    k: int,
    excluded_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Return exact top-k indices using a materialized dense selection buffer."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    if k == 0:
        return np.empty(0, dtype=np.int64)
    values = np.asarray(flat, dtype=float).copy()
    values[~np.isfinite(values)] = -np.inf
    if excluded_indices is not None:
        values[np.asarray(excluded_indices, dtype=np.int64)] = -np.inf
    if int(np.count_nonzero(np.isfinite(values))) < k:
        raise ValueError(f"requested top-{k}, but fewer eligible finite entries exist")
    return np.argpartition(values, -k)[-k:].astype(np.int64, copy=False)


def topk_sparse_kernel_from_log(
    log_kernel: np.ndarray,
    target_s: int,
    block_entries: int = 1_000_000,
    reserve_support_cover: bool = False,
    construction_mode: str = "direct",
) -> tuple[sparse.csr_matrix, int, int, int, np.ndarray]:
    """Keep exactly ``target_s`` entries with valid row/column support.

    When ``reserve_support_cover`` is true, reserve a deterministic edge cover
    before selecting the remaining largest entries. This mirrors the
    ``s - N`` sampling-plus-repair accounting used by SparSROT.
    """
    if construction_mode not in {"direct", "dense-mask"}:
        raise ValueError(f"unknown TopK construction mode: {construction_mode}")
    n, m = log_kernel.shape
    if target_s < max(n, m):
        raise ValueError("TopK-SROT requires target_s >= max(n, m) for row/column support")

    flat = log_kernel.ravel()
    selector = dense_topk_flat_indices if construction_mode == "dense-mask" else blockwise_topk_flat_indices
    if construction_mode == "dense-mask":
        strict_selected = selector(flat, target_s)
    else:
        strict_selected = selector(flat, target_s, block_entries)
    strict_rows, strict_cols = np.unravel_index(strict_selected, log_kernel.shape)
    row_counts = np.bincount(strict_rows, minlength=n)
    col_counts = np.bincount(strict_cols, minlength=m)
    empty_rows = np.flatnonzero(row_counts == 0)
    empty_cols = np.flatnonzero(col_counts == 0)

    if empty_rows.size == 0 and empty_cols.size == 0 and not reserve_support_cover:
        selected = strict_selected
    else:
        if np.isfinite(log_kernel).all():
            # A cyclic edge cover uses exactly max(n, m) entries and is sufficient
            # for the dense Gaussian kernels used by the runtime experiment.
            if n >= m:
                mandatory_rows = np.arange(n, dtype=np.int64)
                mandatory_cols = mandatory_rows % m
            else:
                mandatory_cols = np.arange(m, dtype=np.int64)
                mandatory_rows = mandatory_cols % n
            mandatory_selected = np.ravel_multi_index(
                (mandatory_rows, mandatory_cols), log_kernel.shape
            ).astype(np.int64, copy=False)
        else:
            mandatory_indices: list[int] = []
            for i in range(n):
                finite_cols = np.flatnonzero(np.isfinite(log_kernel[i]))
                if finite_cols.size == 0:
                    raise ValueError(f"TopK-SROT found no finite support in row {i}")
                j = finite_cols[np.argmax(log_kernel[i, finite_cols])]
                mandatory_indices.append(int(np.ravel_multi_index((i, j), log_kernel.shape)))
            mandatory_selected = np.unique(np.asarray(mandatory_indices, dtype=np.int64))
            covered_cols = np.bincount(
                np.unravel_index(mandatory_selected, log_kernel.shape)[1], minlength=m
            )
            for j in np.flatnonzero(covered_cols == 0):
                finite_rows = np.flatnonzero(np.isfinite(log_kernel[:, j]))
                if finite_rows.size == 0:
                    raise ValueError(f"TopK-SROT found no finite support in column {j}")
                i = finite_rows[np.argmax(log_kernel[finite_rows, j])]
                mandatory_indices.append(int(np.ravel_multi_index((i, j), log_kernel.shape)))
            mandatory_selected = np.unique(np.asarray(mandatory_indices, dtype=np.int64))
        remaining_slots = target_s - mandatory_selected.size
        if remaining_slots < 0:
            raise ValueError("TopK-SROT budget is too small to repair row/column support")
        if construction_mode == "dense-mask":
            additional = selector(
                flat,
                remaining_slots,
                excluded_indices=mandatory_selected,
            )
        else:
            additional = selector(
                flat,
                remaining_slots,
                block_entries,
                excluded_indices=mandatory_selected,
            )
        selected = np.concatenate([mandatory_selected, additional])

    if construction_mode == "dense-mask":
        selected_mask = np.zeros(flat.size, dtype=bool)
        selected_mask[selected] = True
        dense_kernel = np.exp(np.maximum(log_kernel, math.log(EPS)))
        dense_kernel.ravel()[~selected_mask] = 0.0
        kernel = sparse.csr_matrix(dense_kernel)
    else:
        rows, cols = np.unravel_index(selected, log_kernel.shape)
        values = np.maximum(np.exp(np.maximum(flat[selected], math.log(EPS))), EPS)
        kernel = sparse.csr_matrix((values, (rows, cols)), shape=log_kernel.shape)
    kernel.sum_duplicates()
    kernel.eliminate_zeros()
    if kernel.nnz != target_s:
        raise RuntimeError(f"TopK-SROT constructed {kernel.nnz} entries, expected {target_s}")
    return kernel, kernel.nnz, int(empty_rows.size), int(empty_cols.size), empty_rows


def make_reference_sparsink_c1(n: int, d: int, rng: np.random.Generator):
    """Reference Spar-Sink C1 data: common uniform support and Gaussian weights."""
    x = rng.uniform(0.0, 1.0, size=(n, d))
    grid = np.arange(n, dtype=float)
    a = np.exp(-0.5 * ((grid - n / 3.0) / (n / 25.0)) ** 2)
    b = np.exp(-0.5 * ((grid - n / 2.0) / (n / 25.0)) ** 2)
    a /= a.sum()
    b /= b.sum()
    return x, x.copy(), a, b


def cross_nystrom_kernel_from_supports(
    x: np.ndarray,
    y: np.ndarray,
    epsilon: float,
    target_s: int,
    rng: np.random.Generator,
    squared_cost_scale: float | None = None,
    rank_multiplier: float = 1.0,
    source_weights: np.ndarray | None = None,
    landmark_mode: str = "pooled-uniform",
    coefficient_mode: str = "pinv",
    shared_log_kernel: np.ndarray | None = None,
    symmetric_ridge: float = 1e-20,
    symmetric_inverse: str = "inv",
    storage_accounting: str = "paper-dominant",
) -> tuple[LowRankKernel | SymmetricLowRankKernel, int]:
    n = x.shape[0]
    if rank_multiplier <= 0:
        raise ValueError("rank_multiplier must be positive")
    scaled_budget = rank_multiplier * target_s
    if storage_accounting == "paper-dominant":
        requested_rank = max(1, int(math.ceil(scaled_budget / n)))
    elif storage_accounting == "actual-factors":
        if landmark_mode == "symmetric-uniform":
            requested_rank = max(
                1,
                int(math.floor((math.sqrt(n * n + 4.0 * scaled_budget) - n) / 2.0)),
            )
        else:
            requested_rank = max(1, int(math.floor(scaled_budget / (x.shape[0] + y.shape[0]))))
    else:
        raise ValueError(f"unknown Nys storage accounting: {storage_accounting}")
    if landmark_mode == "symmetric-uniform":
        if x.shape != y.shape or not np.array_equal(x, y):
            raise ValueError("symmetric-uniform landmarks require identical supports")
        if coefficient_mode != "pinv":
            raise ValueError("symmetric-uniform landmarks require pinv coefficients")
        # Match the reference Nys-Sink protocol: sample with replacement, then
        # discard duplicated landmark indices before forming R A R^T.
        landmark_indices = np.unique(rng.choice(n, size=requested_rank, replace=True))
        rank = int(landmark_indices.size)
        if shared_log_kernel is not None:
            if shared_log_kernel.shape != (n, n):
                raise ValueError("shared_log_kernel must have shape (n, n)")
            kxz = np.exp(shared_log_kernel[:, landmark_indices])
            kzz = np.exp(shared_log_kernel[np.ix_(landmark_indices, landmark_indices)])
        else:
            anchors = x[landmark_indices]
    elif landmark_mode == "pooled-uniform":
        pooled = np.vstack([x, y])
        rank = requested_rank
        anchors = pooled[
            rng.choice(pooled.shape[0], size=rank, replace=rank > pooled.shape[0])
        ]
    elif landmark_mode == "source-mass":
        if source_weights is None:
            raise ValueError("source_weights are required for source-mass landmarks")
        rank = min(requested_rank, n)
        order = np.argsort(np.asarray(source_weights, dtype=float), kind="stable")
        anchors = x[order[-rank:]]
    else:
        raise ValueError(f"unknown Nys landmark mode: {landmark_mode}")

    if landmark_mode != "symmetric-uniform" or shared_log_kernel is None:
        scale = (
            max(float(squared_cost_scale), 1e-12)
            if squared_cost_scale is not None
            else max(float(np.max(squared_dist(x, y))), 1e-12)
        )
        kxz = np.exp(-(squared_dist(x, anchors) / scale) / epsilon)
        kzz = np.exp(-(squared_dist(anchors, anchors) / scale) / epsilon)
    if landmark_mode != "symmetric-uniform":
        kzy = np.exp(-(squared_dist(anchors, y) / scale) / epsilon)
    if landmark_mode == "symmetric-uniform":
        if symmetric_ridge < 0:
            raise ValueError("symmetric_ridge must be nonnegative")
        regularized = kzz + symmetric_ridge * np.eye(rank)
        if symmetric_inverse == "inv":
            core = np.linalg.inv(regularized)
        elif symmetric_inverse == "pinv":
            core = np.linalg.pinv(regularized)
        else:
            raise ValueError(f"unknown symmetric inverse: {symmetric_inverse}")
        return SymmetricLowRankKernel(basis=kxz, core=core), rank
    kzz = kzz + 1e-12 * np.eye(rank)
    try:
        left = kxz @ np.linalg.pinv(kzz)
    except np.linalg.LinAlgError:
        left = np.full((x.shape[0], rank), EPS)
    if coefficient_mode == "nonnegative":
        np.maximum(left, 0.0, out=left)
    elif coefficient_mode != "pinv":
        raise ValueError(f"unknown Nys coefficient mode: {coefficient_mode}")
    return LowRankKernel(left=left, right=kzy), rank
