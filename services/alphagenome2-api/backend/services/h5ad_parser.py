"""Memory-safe HDF5 AnnData (.h5ad) single-cell parser and sample H5AD generator.

Avoids sparse-to-dense conversion completely by computing per-cluster gene means
directly on CSR/CSC sparse arrays (O(n_vars) output memory) with strict file-size,
dimension, and index-bounds validation.
"""

from __future__ import annotations

import io
from typing import Any, Optional

import h5py
import numpy as np

from backend.engine.benchmark_cases import MARKER_GENES

MAX_H5AD_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_H5AD_OBS = 100_000
MAX_H5AD_VARS = 60_000
MAX_H5AD_NNZ = 50_000_000
MAX_PRECOMPUTED_CLUSTERS = 12
_DENSE_CHUNK_ROWS = 4096

_CANDIDATE_CLUSTER_COLS = (
    "cell_type",
    "celltype",
    "cell_state",
    "cluster",
    "leiden",
    "louvain",
    "seurat_clusters",
    "annotation",
)


def _decode_str_array(arr: Any) -> list[str]:
    result: list[str] = []
    for item in arr:
        if isinstance(item, (bytes, np.bytes_)):
            result.append(item.decode("utf-8", errors="replace"))
        else:
            result.append(str(item))
    return result


def _extract_var_names(f: h5py.File, n_vars: int) -> list[str]:
    if "var" not in f:
        return [f"GENE_{i}" for i in range(n_vars)]
    var_group = f["var"]
    if isinstance(var_group, h5py.Dataset):
        return [str(i) for i in range(n_vars)]
    for col in ("gene_symbol", "gene_symbols", "feature_name", "_index", "index"):
        if col in var_group:
            ds = var_group[col]
            if isinstance(ds, h5py.Dataset):
                vals = _decode_str_array(ds[:])
                if len(vals) == n_vars:
                    return vals
            elif isinstance(ds, h5py.Group) and "categories" in ds and "codes" in ds:
                cats = _decode_str_array(ds["categories"][:])
                codes = np.asarray(ds["codes"][:], dtype=np.int64)
                if len(codes) == n_vars:
                    return [cats[c] if 0 <= c < len(cats) else f"GENE_{i}" for i, c in enumerate(codes)]
    index_col = var_group.attrs.get("_index")
    if isinstance(index_col, bytes):
        index_col = index_col.decode("utf-8", errors="replace")
    if index_col and index_col in var_group and isinstance(var_group[index_col], h5py.Dataset):
        vals = _decode_str_array(var_group[index_col][:])
        if len(vals) == n_vars:
            return vals
    return [f"GENE_{i}" for i in range(n_vars)]


def _extract_obs_column(obs_group: h5py.Group, col_name: str, n_obs: int) -> Optional[list[str]]:
    if col_name not in obs_group:
        return None
    item = obs_group[col_name]
    if isinstance(item, h5py.Dataset):
        vals = _decode_str_array(item[:])
        return vals if len(vals) == n_obs else None
    if isinstance(item, h5py.Group) and "categories" in item and "codes" in item:
        cats = _decode_str_array(item["categories"][:])
        codes = np.asarray(item["codes"][:], dtype=np.int64)
        if len(codes) != n_obs:
            return None
        return [cats[c] if 0 <= c < len(cats) else "Unassigned" for c in codes]
    return None


def _locate_expression_node(f: h5py.File) -> Any:
    """Resolve expression matrix from 'X', falling back to 'layers/counts' or 'raw/X'."""
    if "X" in f:
        return f["X"]
    if "layers" in f and isinstance(f["layers"], h5py.Group):
        layers = f["layers"]
        if "counts" in layers:
            return layers["counts"]
        for key in layers.keys():
            return layers[key]
    if "raw" in f and isinstance(f["raw"], h5py.Group) and "X" in f["raw"]:
        return f["raw"]["X"]
    raise ValueError("H5AD 檔案缺少核心表達矩陣 'X'（亦無 layers/counts 或 raw/X）。")


def _inspect_x_shape(f: h5py.File) -> tuple[Any, int, int, str]:
    """Inspect expression matrix dimensions and storage layout without materializing dense data."""
    x_node = _locate_expression_node(f)

    if isinstance(x_node, h5py.Dataset):
        if x_node.ndim != 2:
            raise ValueError("H5AD 表達矩陣 'X' 維度不正確。")
        n_obs, n_vars = int(x_node.shape[0]), int(x_node.shape[1])
        layout = "dense"
    elif isinstance(x_node, h5py.Group):
        shape_attr = x_node.attrs.get("shape")
        encoding = x_node.attrs.get("encoding-type", "")
        if isinstance(encoding, bytes):
            encoding = encoding.decode("utf-8", errors="replace")
        if shape_attr is None or "data" not in x_node or "indices" not in x_node or "indptr" not in x_node:
            raise ValueError("不支援的 HDF5 稀疏矩陣 'X' 結構。")
        n_obs, n_vars = int(shape_attr[0]), int(shape_attr[1])
        layout = "csc" if "csc" in str(encoding).lower() else "csr"
    else:
        raise ValueError("無法解析 'X' 表達矩陣。")

    if n_obs <= 0 or n_vars <= 0:
        raise ValueError("H5AD 表達矩陣 'X' 維度不正確。")
    if n_obs > MAX_H5AD_OBS or n_vars > MAX_H5AD_VARS:
        raise ValueError(
            f"H5AD 矩陣維度 ({n_obs:,} × {n_vars:,}) 超過上限 ({MAX_H5AD_OBS:,} cells × {MAX_H5AD_VARS:,} genes)。"
        )
    return x_node, n_obs, n_vars, layout


def _compute_cluster_means_no_densify(
    x_node: Any,
    n_obs: int,
    n_vars: int,
    layout: str,
    cluster_rows_map: dict[str, list[int]],
) -> tuple[dict[str, np.ndarray], bool]:
    """Compute per-cluster mean gene expression vectors without ever densifying sparse matrices."""
    means: dict[str, np.ndarray] = {}
    has_negative = False

    if layout == "dense":
        row_to_cid = np.full(n_obs, -1, dtype=np.int32)
        cluster_names = list(cluster_rows_map.keys())
        sums = [np.zeros(n_vars, dtype=np.float64) for _ in cluster_names]
        valid_counts = [np.zeros(n_vars, dtype=np.int64) for _ in cluster_names]

        for cid, name in enumerate(cluster_names):
            row_to_cid[cluster_rows_map[name]] = cid

        for start in range(0, n_obs, _DENSE_CHUNK_ROWS):
            end = min(n_obs, start + _DENSE_CHUNK_ROWS)
            chunk_cids = row_to_cid[start:end]
            if not np.any(chunk_cids >= 0):
                continue
            chunk = np.asarray(x_node[start:end, :], dtype=np.float32)
            finite_mask = np.isfinite(chunk)
            safe_chunk = np.where(finite_mask, chunk, 0.0)
            if not has_negative and np.any(safe_chunk < 0.0):
                has_negative = True
            for cid in range(len(cluster_names)):
                mask = chunk_cids == cid
                if np.any(mask):
                    sums[cid] += safe_chunk[mask].sum(axis=0, dtype=np.float64)
                    valid_counts[cid] += finite_mask[mask].sum(axis=0)

        for cid, name in enumerate(cluster_names):
            denom = np.maximum(valid_counts[cid], 1)
            means[name] = sums[cid] / denom
        return means, has_negative

    # Guard against compressed H5AD sparse zip-bombs before materializing 1D arrays
    data_ds = x_node["data"]
    if len(data_ds.shape) != 1:
        raise ValueError("H5AD 稀疏矩陣資料結構維度異常。")
    if int(data_ds.shape[0]) > MAX_H5AD_NNZ:
        raise ValueError(
            f"H5AD 稀疏矩陣非零元素數 ({int(data_ds.shape[0]):,}) 超過上限 ({MAX_H5AD_NNZ:,})。"
        )

    data = np.asarray(data_ds[:], dtype=np.float32)
    indices = np.asarray(x_node["indices"][:], dtype=np.int64)
    indptr = np.asarray(x_node["indptr"][:], dtype=np.int64)

    if indices.ndim != 1 or indptr.ndim != 1:
        raise ValueError("H5AD 稀疏矩陣資料結構維度異常。")
    if len(data) != len(indices):
        raise ValueError("H5AD 稀疏矩陣 data 與 indices 長度不一致。")

    finite_data_mask = np.isfinite(data)
    safe_data = np.where(finite_data_mask, data, 0.0)
    if len(safe_data) > 0 and bool(np.any(safe_data < 0.0)):
        has_negative = True

    if layout == "csr":
        if len(indptr) < n_obs + 1:
            raise ValueError("H5AD CSR indptr 長度不足。")
        if int(indptr[0]) < 0:
            raise ValueError("H5AD CSR indptr 起始位移不可為負值。")
        if len(indices) > 0 and (int(indices.min()) < 0 or int(indices.max()) >= n_vars):
            raise ValueError("H5AD CSR 欄位索引超出範圍 (indices out of bounds)。")
        row_nnz = np.diff(indptr[: n_obs + 1])
        if np.any(row_nnz < 0) or int(indptr[n_obs]) > len(data):
            raise ValueError("H5AD CSR indptr 單調性或長度異常。")

        for name, row_idxs in cluster_rows_map.items():
            if not row_idxs:
                means[name] = np.zeros(n_vars, dtype=np.float64)
                continue
            acc = np.zeros(n_vars, dtype=np.float64)
            r_arr = np.asarray(row_idxs, dtype=np.int64)
            starts = indptr[r_arr]
            ends = indptr[r_arr + 1]
            lengths = ends - starts
            total_nnz = int(lengths.sum())
            if total_nnz > 0:
                nz_mask = lengths > 0
                starts_nz = starts[nz_mask]
                lengths_nz = lengths[nz_mask]
                offsets = np.cumsum(lengths_nz) - lengths_nz
                pos = np.repeat(starts_nz - offsets, lengths_nz) + np.arange(total_nnz, dtype=np.int64)
                acc = np.bincount(indices[pos], weights=safe_data[pos], minlength=n_vars).astype(np.float64)
            means[name] = acc / float(len(row_idxs))
        return means, has_negative

    # CSC layout
    if len(indptr) < n_vars + 1:
        raise ValueError("H5AD CSC indptr 長度不足。")
    if int(indptr[0]) < 0:
        raise ValueError("H5AD CSC indptr 起始位移不可為負值。")
    if len(indices) > 0 and (int(indices.min()) < 0 or int(indices.max()) >= n_obs):
        raise ValueError("H5AD CSC 列索引超出範圍 (indices out of bounds)。")
    col_nnz = np.diff(indptr[: n_vars + 1])
    if np.any(col_nnz < 0) or int(indptr[n_vars]) > len(data):
        raise ValueError("H5AD CSC indptr 單調性或長度異常。")

    nnz_total = int(indptr[n_vars])
    col_of_nnz = np.repeat(np.arange(n_vars, dtype=np.int64), col_nnz)
    row_indices_used = indices[:nnz_total]
    data_used = safe_data[:nnz_total]

    for name, row_idxs in cluster_rows_map.items():
        if not row_idxs or nnz_total == 0:
            means[name] = np.zeros(n_vars, dtype=np.float64)
            continue
        in_cluster = np.zeros(n_obs, dtype=bool)
        in_cluster[row_idxs] = True
        mask = in_cluster[row_indices_used]
        if np.any(mask):
            acc = np.bincount(col_of_nnz[mask], weights=data_used[mask], minlength=n_vars).astype(np.float64)
            means[name] = acc / float(len(row_idxs))
        else:
            means[name] = np.zeros(n_vars, dtype=np.float64)
    return means, has_negative


def _mean_vec_to_gene_map(
    var_names: list[str],
    mean_vec: np.ndarray,
    *,
    allow_negative: bool = False,
) -> dict[str, float]:
    gene_map: dict[str, float] = {}
    for g_name, val in zip(var_names, mean_vec):
        clean_g = g_name.strip().upper()
        if clean_g and np.isfinite(val):
            v = float(val) if allow_negative else float(max(0.0, val))
            gene_map[clean_g] = round(v, 4)
    return gene_map


def parse_h5ad_bytes(
    file_bytes: bytes,
    *,
    cluster_column: Optional[str] = None,
    selected_cluster: Optional[str] = None,
) -> dict[str, Any]:
    """Parse an AnnData .h5ad file and compute per-cluster marker expression profiles."""
    if not file_bytes or len(file_bytes) < 64:
        raise ValueError("上傳的 .h5ad 檔案為空或格式無效。")
    if len(file_bytes) > MAX_H5AD_BYTES:
        raise ValueError(
            f"上傳的 .h5ad 檔案大小超過上限 ({MAX_H5AD_BYTES // (1024 * 1024)} MB)。"
        )

    bio = io.BytesIO(file_bytes)
    try:
        with h5py.File(bio, "r") as f:
            x_node, n_obs, n_vars, layout = _inspect_x_shape(f)
            var_names = _extract_var_names(f, n_vars)

            chosen_col = "all_cells"
            cluster_labels = ["All_Cells"] * n_obs

            if "obs" in f and isinstance(f["obs"], h5py.Group):
                obs_group = f["obs"]
                available_cols = [k for k in obs_group.keys() if not k.startswith("_")]
                if cluster_column and cluster_column in available_cols:
                    extracted = _extract_obs_column(obs_group, cluster_column, n_obs)
                    if extracted is not None:
                        chosen_col = cluster_column
                        cluster_labels = extracted
                else:
                    for candidate in _CANDIDATE_CLUSTER_COLS:
                        if candidate in available_cols:
                            extracted = _extract_obs_column(obs_group, candidate, n_obs)
                            if extracted is not None:
                                chosen_col = candidate
                                cluster_labels = extracted
                                break
                    else:
                        for col in available_cols:
                            extracted = _extract_obs_column(obs_group, col, n_obs)
                            if extracted is not None:
                                chosen_col = col
                                cluster_labels = extracted
                                break

            cluster_indices: dict[str, list[int]] = {}
            for idx, label in enumerate(cluster_labels):
                cluster_indices.setdefault(label, []).append(idx)

            clusters = sorted(
                [{"name": name, "cell_count": len(idxs)} for name, idxs in cluster_indices.items()],
                key=lambda item: item["cell_count"],
                reverse=True,
            )

            target_cluster = (
                selected_cluster
                if selected_cluster and selected_cluster in cluster_indices
                else clusters[0]["name"]
            )

            # Precompute marker profiles for top-12 clusters + selected cluster in one pass
            summary_names = [c["name"] for c in clusters[:MAX_PRECOMPUTED_CLUSTERS]]
            if target_cluster not in summary_names:
                summary_names.append(target_cluster)

            rows_subset = {name: cluster_indices[name] for name in summary_names}
            cluster_mean_vecs, has_negative_values = _compute_cluster_means_no_densify(
                x_node, n_obs, n_vars, layout, rows_subset
            )
    except OSError as exc:
        raise ValueError(f"非標準 HDF5/AnnData (.h5ad) 格式: {exc}") from exc

    cluster_profiles: dict[str, dict[str, float]] = {
        name: _mean_vec_to_gene_map(var_names, vec, allow_negative=has_negative_values)
        for name, vec in cluster_mean_vecs.items()
    }
    gene_map = cluster_profiles[target_cluster]

    top_markers = sorted(
        [{"gene": g, "expression": v} for g, v in gene_map.items()],
        key=lambda item: item["expression"],
        reverse=True,
    )[:12]

    return {
        "n_obs": int(n_obs),
        "n_vars": int(n_vars),
        "cluster_column": chosen_col,
        "clusters": clusters,
        "selected_cluster": target_cluster,
        "marker_expression": gene_map,
        "top_markers": top_markers,
        "cluster_profiles": cluster_profiles,
        "has_negative_values": has_negative_values,
    }


def generate_sample_h5ad_bytes() -> bytes:
    """Create a valid miniature AnnData (.h5ad) file with 3 immune cell clusters."""
    genes = MARKER_GENES[:16]
    cluster_templates = [
        ("Inflammatory_Macrophage_Patient", 24, {"SPP1": 9.4, "IL1B": 9.2, "CD14": 8.0, "TNF": 8.5, "S100A8": 4.0}),
        ("Exhausted_CD8_TIL", 20, {"PDCD1": 9.5, "HAVCR2": 9.1, "TOX": 9.3, "GZMB": 4.9, "TNF": 5.2}),
        ("DAM_Microglia_Sample", 16, {"APOE": 9.4, "TREM2": 9.2, "SPP1": 6.8, "P2RY12": 3.5, "IL1B": 4.6}),
    ]

    rng = np.random.default_rng(42)
    rows: list[np.ndarray] = []
    obs_clusters: list[str] = []

    for cluster_name, count, weights in cluster_templates:
        base_vec = np.array([weights.get(g, 0.35) for g in genes], dtype=np.float32)
        for _ in range(count):
            noise = rng.normal(0.0, 0.35, size=len(genes)).astype(np.float32)
            rows.append(np.clip(base_vec + noise, 0.0, 12.0))
            obs_clusters.append(cluster_name)

    matrix = np.vstack(rows).astype(np.float32)
    n_obs, n_vars = matrix.shape

    bio = io.BytesIO()
    with h5py.File(bio, "w") as f:
        f.attrs["encoding-type"] = "anndata"
        f.attrs["encoding-version"] = "0.1.0"
        f.create_dataset("X", data=matrix)

        obs = f.create_group("obs")
        obs.attrs["_index"] = "_index"
        obs.attrs["column-order"] = np.array(["cell_type"], dtype="S10")
        obs.create_dataset("_index", data=np.array([f"cell_{i:03d}".encode("utf-8") for i in range(n_obs)]))
        obs.create_dataset("cell_type", data=np.array([c.encode("utf-8") for c in obs_clusters]))

        var = f.create_group("var")
        var.attrs["_index"] = "_index"
        var.create_dataset("_index", data=np.array([g.encode("utf-8") for g in genes]))
        var.create_dataset("gene_symbol", data=np.array([g.encode("utf-8") for g in genes]))

    return bio.getvalue()
