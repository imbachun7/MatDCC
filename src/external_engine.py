# Formal unified 5-seed JARVIS main+mechanism code generated from mechanism ablation clean version.
#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Standalone pilot code for materials federated regression client selection.

Method family:
  GHD + MSP Parallel Candidate Pool + PPO-based Set Selection

Baselines / methods implemented:
  1. random_k
  2. top_loss_oort
  3. fedppo_adapted
  + external candidate-pool baselines: profile_flpool_random, profile_clusteredpool_random, oort_pool_random
  4. pool_random
  5. pool_static
  6. pool_ppo
  7. pool_no_ghd_random
  8. pool_no_msp_random
  9. pool_no_ghd_ppo
 10. pool_no_msp_ppo
 11. fedppo_ghd_prior
 12. fedppo_msp_prior
 13. matfedppo_fixed_prior
 14. matfedppo_fixed_prior_eta0 / eta001 / eta002 / eta005 / eta010 / eta015 / eta020 / eta025

Design goals:
  - Single-file runnable script.
  - Same data split, model, local training, FedAvg aggregation for all methods.
  - Per-round, per-client, group-wise and candidate-pool logs.
  - Supports mixed heterogeneity stress switches.
  - Keeps interfaces for FedRLCS/FAVOR placeholders.

Example debug command on Windows PowerShell:
  python run_ghd_msp_fedppo_materials.py `
    --data_dir .\data\mate_data `
    --output_dir .\outputs\ghd_msp_debug `
    --mode debug `
    --max_files 1 `
    --max_samples 8000 `
    --num_clients 30 `
    --rounds 5 `
    --K 5 `
    --M 20 `
    --local_epochs 1 `
    --methods random_k,top_loss_oort,fedppo_adapted,pool_random,pool_static,pool_ppo,pool_no_ghd_random,pool_no_msp_random,pool_no_ghd_ppo,pool_no_msp_ppo

Example 3-seed pilot:
  python run_ghd_msp_fedppo_materials.py `
    --data_dir .\data\mate_data `
    --output_dir .\outputs\ghd_msp_pilot `
    --mode pilot `
    --seeds 2025,8888,6666 `
    --num_clients 60 `
    --rounds 50 `
    --K 5 `
    --M 30 `
    --local_epochs 5
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
except Exception as e:  # pragma: no cover
    raise RuntimeError("This script requires PyTorch. Please install torch first.") from e

try:
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.mixture import GaussianMixture
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
except Exception as e:  # pragma: no cover
    raise RuntimeError("This script requires scikit-learn. Please install scikit-learn first.") from e

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# =============================================================================
# Config
# =============================================================================


@dataclass
class StressConfig:
    composition_skew: bool = True
    structure_skew: bool = True
    target_skew: bool = True
    quantity_imbalance: bool = True
    missingness: bool = True
    target_noise: bool = True
    feature_noise: bool = True
    target_bias: bool = False

    stressed_client_ratio: float = 0.30
    missing_rate: float = 0.05
    lattice_modality_missing_rate: float = 0.00
    target_noise_std_ratio: float = 0.15
    target_bias_std_ratio: float = 0.00
    feature_noise_std_ratio: float = 0.05


@dataclass
class PoolWeights:
    w_reliability: float = 0.30
    w_material: float = 0.35
    w_high_potential: float = 0.20
    w_under_selected: float = 0.10
    w_risk: float = 0.20


@dataclass
class RewardWeights:
    a_delta_r2: float = 1.00
    b_worst_group_mae: float = 0.50
    c_instability: float = 0.20
    d_repetition: float = 0.10


@dataclass
class PPOConfig:
    actor_lr: float = 1e-3
    critic_lr: float = 1e-3
    gamma: float = 0.80
    clip_eps: float = 0.20
    entropy_coef: float = 0.01
    value_coef: float = 0.50
    update_interval: int = 5
    update_epochs: int = 4
    hidden_dim: int = 64
    max_buffer_size: int = 4096
    deterministic_after_round: int = 10**9  # keep sampling by default


@dataclass
class ExperimentConfig:
    data_dir: str = "./data/mate_data"
    output_dir: str = "./outputs/ghd_msp_pilot"
    mode: str = "debug"
    methods: List[str] = field(default_factory=lambda: [
        "random_k",
        "top_loss_oort",
        "fedppo_adapted",
        "fedppo_ghd_prior",
        "fedppo_msp_prior",
        "matfedppo_fixed_prior",
        "pool_random",
    ])
    seeds: List[int] = field(default_factory=lambda: [2025])

    max_files: Optional[int] = 1
    max_samples: Optional[int] = None
    num_clients: int = 60
    rounds: int = 10
    K: int = 5
    M: int = 30
    local_epochs: int = 1
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    val_fraction: float = 0.10
    test_fraction: float = 0.20
    device: str = "auto"
    dirichlet_alpha: float = 0.7

    input_dim: int = 108
    element_dim: int = 97
    lattice_dim: int = 9
    numeric_dim: int = 2
    target_col: str = "e_form"

    n_composition_clusters: int = 8
    n_structure_clusters: int = 8
    n_material_clusters: int = 10
    n_target_bins: int = 4
    rare_quantile: float = 0.20
    target_tail_quantile: float = 0.10

    pool_weights: PoolWeights = field(default_factory=PoolWeights)
    reward_weights: RewardWeights = field(default_factory=RewardWeights)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    stress: StressConfig = field(default_factory=StressConfig)

    fedppo_prefilter: bool = True
    fedppo_cluster_count: int = 3
    fedppo_pca_dim: int = 8
    fedppo_tau: float = 0.50
    fedppo_prefilter_local_epochs: int = 1

    eval_group_every: int = 1
    save_every_round: bool = True

    # MatFedPPO-Lite controls: FedPPO-regression backbone + lightweight action prior.
    reward_mode: str = "lite"  # "lite" or "v0"
    reward_mae_penalty: float = 0.20
    prior_lambda: float = 0.35      # MSP weight in fixed prior.
    prior_eta: float = 1.00         # logit prior strength: final_logit = actor_logit + eta * centered_prior.
    prior_beta_risk: float = 0.25   # GHD risk penalty.
    prior_gamma_under: float = 0.05 # small exploration/under-selection bonus.

    # MatDPCP paper-risk cleanup controls.
    # Stage-I pool is split into profile-utility slots and coverage-filling slots.
    # Default 0.45 reproduces the current 45% / 55% protocol; sensitivity can use 0.35/0.55/0.65.
    stage1_utility_fraction: float = 0.45
    matdpcp_metadata_mode: str = "coarse_non_target_profile_plus_lightweight_risk_history"


# =============================================================================
# Utilities
# =============================================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return default
        return v
    except Exception:
        return default


def minmax(values: Sequence[float], eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < eps:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / (hi - lo + eps)


def zscore(values: Sequence[float], eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    mu, sd = float(np.mean(arr)), float(np.std(arr))
    if sd < eps:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - mu) / (sd + eps)


def entropy_from_counts(counts: np.ndarray, eps: float = 1e-12) -> float:
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / (total + eps)
    p = p[p > 0]
    return float(-(p * np.log(p + eps)).sum())


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < eps or nb < eps:
        return 0.0
    return float(np.dot(a, b) / (na * nb + eps))


def model_to_vector(model_or_state: Any) -> np.ndarray:
    if isinstance(model_or_state, dict):
        tensors = [v.detach().cpu().reshape(-1).float() for v in model_or_state.values()]
    else:
        tensors = [p.detach().cpu().reshape(-1).float() for p in model_or_state.parameters()]
    if not tensors:
        return np.array([], dtype=np.float32)
    return torch.cat(tensors).numpy().astype(np.float32)


def state_dict_difference(local_state: Dict[str, torch.Tensor], global_state: Dict[str, torch.Tensor]) -> np.ndarray:
    chunks: List[torch.Tensor] = []
    for k in global_state.keys():
        chunks.append((local_state[k].detach().cpu().float() - global_state[k].detach().cpu().float()).reshape(-1))
    return torch.cat(chunks).numpy().astype(np.float32)


# =============================================================================
# Data loading and feature construction
# =============================================================================


def periodic_elements_97() -> List[str]:
    # First 97 chemical elements: H ... Bk.
    elements = [
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
        "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
        "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
        "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
        "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
        "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
        "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
        "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
        "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
    ]
    assert len(elements) == 97
    return elements


def flatten_lattice(lat: Any) -> np.ndarray:
    """Robustly flatten lattice into 9 numbers.

    Supports:
      - Original LeMat parquet format: lattice object array / list of 3 vectors.
      - JARVIS parquet format: lattice_mat_json string or nested list.
    """
    if isinstance(lat, str):
        lat = json.loads(lat)

    try:
        arr = np.vstack(lat).astype(np.float32).reshape(-1)
    except Exception:
        arr = np.asarray([np.asarray(row, dtype=np.float32) for row in lat], dtype=np.float32).reshape(-1)

    if arr.shape[0] != 9:
        raise ValueError(f"Expected flattened lattice length 9, got {arr.shape[0]}")
    return arr


def encode_elements(elements_obj: Any, elem_to_idx: Dict[str, int], element_dim: int = 97) -> np.ndarray:
    """Encode element list into the fixed 97-dimensional element one-hot vector.

    Supports both Python list/ndarray and JARVIS elements_json strings.
    """
    if isinstance(elements_obj, str):
        try:
            elements_obj = json.loads(elements_obj)
        except Exception:
            elements_obj = [elements_obj]

    vec = np.zeros(element_dim, dtype=np.float32)
    for el in list(elements_obj):
        el = str(el)
        if el in elem_to_idx:
            vec[elem_to_idx[el]] = 1.0
    return vec


def list_parquet_files(data_dir: str, max_files: Optional[int] = None) -> List[Path]:
    files = sorted(Path(data_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {data_dir}")
    if max_files is not None:
        files = files[: int(max_files)]
    return files


def load_material_dataframe(cfg: ExperimentConfig) -> pd.DataFrame:
    files = list_parquet_files(cfg.data_dir, cfg.max_files)
    dfs = []
    print(f"[Data] Loading {len(files)} parquet file(s) from {cfg.data_dir}")
    for fp in files:
        df = pd.read_parquet(fp)
        df["_source_file"] = fp.name
        dfs.append(df)
        print(f"  - {fp.name}: {len(df)} rows")
    out = pd.concat(dfs, ignore_index=True)
    if cfg.max_samples is not None and len(out) > cfg.max_samples:
        out = out.sample(n=int(cfg.max_samples), random_state=cfg.seeds[0]).reset_index(drop=True)
    print(f"[Data] Total rows used: {len(out)}")
    return out


def build_raw_features(df: pd.DataFrame, cfg: ExperimentConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Build 108D raw features for either LeMat-style or JARVIS-style parquet.

    LeMat expected columns:
      elements, lattice, e_form
    JARVIS expected columns:
      elements_json, lattice_mat_json, primary_target_value / formation_energy_peratom

    The feature contract remains 97 element one-hot + 9 lattice + 2 numeric
    [nsites, nelements] = 108 dimensions.
    """
    elems = periodic_elements_97()
    elem_to_idx = {e: i for i, e in enumerate(elems)}
    X = np.zeros((len(df), cfg.input_dim), dtype=np.float32)

    # Element column.
    if "elements" in df.columns:
        elements_col = "elements"
    elif "elements_json" in df.columns:
        elements_col = "elements_json"
    else:
        raise KeyError("No element column found. Expected 'elements' or 'elements_json'.")

    # Lattice column.
    if "lattice" in df.columns:
        lattice_col = "lattice"
    elif "lattice_mat_json" in df.columns:
        lattice_col = "lattice_mat_json"
    else:
        raise KeyError("No lattice column found. Expected 'lattice' or 'lattice_mat_json'.")

    # Target column. Keep cfg.target_col when present; otherwise fall back to
    # JARVIS conversion columns.
    target_col = cfg.target_col
    if target_col not in df.columns:
        if "primary_target_value" in df.columns:
            target_col = "primary_target_value"
        elif "formation_energy_peratom" in df.columns:
            target_col = "formation_energy_peratom"
        elif "e_form" in df.columns:
            target_col = "e_form"
        else:
            raise KeyError(
                f"Target column '{cfg.target_col}' not found, and no fallback "
                "'primary_target_value', 'formation_energy_peratom', or 'e_form' exists."
            )

    if "nsites" not in df.columns or "nelements" not in df.columns:
        raise KeyError("Expected numeric columns 'nsites' and 'nelements'.")

    for i, row in enumerate(df.itertuples(index=False)):
        row_dict = row._asdict()
        elem_vec = encode_elements(row_dict[elements_col], elem_to_idx, cfg.element_dim)
        lat_vec = flatten_lattice(row_dict[lattice_col])
        num_vec = np.asarray([row_dict["nsites"], row_dict["nelements"]], dtype=np.float32)
        X[i] = np.concatenate([elem_vec, lat_vec, num_vec], axis=0)

    y = df[target_col].to_numpy(dtype=np.float32)

    if "id" in df.columns:
        ids = df["id"].astype(str).tolist()
    elif "jid" in df.columns:
        ids = df["jid"].astype(str).tolist()
    else:
        ids = [str(i) for i in range(len(df))]

    print(f"[Data] Using columns: elements={elements_col}, lattice={lattice_col}, target={target_col}")
    return X, y, X[:, : cfg.element_dim].copy(), ids


# =============================================================================
# Partitioning, stress and groups
# =============================================================================


@dataclass
class PreparedData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    client_indices: List[np.ndarray]
    client_missing_rates: np.ndarray
    train_element_presence: np.ndarray
    val_element_presence: np.ndarray
    test_element_presence: np.ndarray
    train_groups: Dict[str, np.ndarray]
    val_groups: Dict[str, np.ndarray]
    test_groups: Dict[str, np.ndarray]
    train_material_clusters: np.ndarray
    material_cluster_count: int
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    stress_plan: Dict[int, Dict[str, Any]]
    partition_audit_rows: List[Dict[str, Any]]
    partition_audit_summary: Dict[str, Any]


def fit_kmeans_safe(X: np.ndarray, n_clusters: int, seed: int, name: str) -> KMeans:
    n_clusters = max(1, min(int(n_clusters), len(X)))
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    km.fit(X)
    return km


def make_target_bins(y: np.ndarray, n_bins: int = 4) -> np.ndarray:
    if len(np.unique(y)) <= 1:
        return np.zeros(len(y), dtype=int)
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = np.quantile(y, qs)
    edges = np.unique(edges)
    return np.digitize(y, edges, right=True).astype(int)


def apply_target_bin_edges(y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    if len(edges) == 0:
        return np.zeros(len(y), dtype=int)
    return np.digitize(y, edges, right=True).astype(int)


def compute_rare_sample_mask(element_presence: np.ndarray, rare_elements_mask: np.ndarray) -> np.ndarray:
    if rare_elements_mask.sum() == 0:
        return np.zeros(element_presence.shape[0], dtype=int)
    return ((element_presence[:, rare_elements_mask] > 0).sum(axis=1) > 0).astype(int)


def target_tail_labels(y: np.ndarray, low_edge: float, high_edge: float) -> np.ndarray:
    # 0 = non-tail, 1 = low-tail, 2 = high-tail
    labels = np.zeros(len(y), dtype=int)
    labels[y <= low_edge] = 1
    labels[y >= high_edge] = 2
    return labels


def partition_clients(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    comp_cluster: np.ndarray,
    structure_cluster: np.ndarray,
    target_bin: np.ndarray,
    cfg: ExperimentConfig,
    seed: int,
) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(y_train)
    C = cfg.num_clients
    if C <= 0:
        raise ValueError("num_clients must be positive")
    C = min(C, n)

    if cfg.stress.quantity_imbalance:
        # Dirichlet sizes produce quantity imbalance but still sum to n.
        alpha = float(getattr(cfg, "dirichlet_alpha", 0.7))
        alpha = max(alpha, 1e-6)
        props = rng.dirichlet(np.ones(C) * alpha)
        sizes = np.maximum(5, np.round(props * n).astype(int))
        diff = int(n - sizes.sum())
        while diff != 0:
            j = int(rng.integers(0, C))
            if diff > 0:
                sizes[j] += 1
                diff -= 1
            elif sizes[j] > 5:
                sizes[j] -= 1
                diff += 1
            else:
                continue
    else:
        sizes = np.ones(C, dtype=int) * (n // C)
        sizes[: n % C] += 1

    if not (cfg.stress.composition_skew or cfg.stress.structure_skew or cfg.stress.target_skew):
        perm = rng.permutation(n)
        out, start = [], 0
        for sz in sizes:
            out.append(perm[start : start + sz])
            start += sz
        return [np.asarray(x, dtype=int) for x in out]

    comp_focus = rng.integers(0, max(1, comp_cluster.max() + 1), size=C)
    struct_focus = rng.integers(0, max(1, structure_cluster.max() + 1), size=C)
    target_focus = rng.integers(0, max(1, target_bin.max() + 1), size=C)

    remaining = np.ones(n, dtype=bool)
    clients: List[np.ndarray] = []
    client_order = np.arange(C)
    rng.shuffle(client_order)
    tmp: Dict[int, np.ndarray] = {}

    for cid in client_order:
        rem_idx = np.where(remaining)[0]
        if len(rem_idx) == 0:
            tmp[cid] = np.array([], dtype=int)
            continue
        sz = min(int(sizes[cid]), len(rem_idx))
        weights = np.ones(len(rem_idx), dtype=np.float64)
        if cfg.stress.composition_skew:
            weights *= np.where(comp_cluster[rem_idx] == comp_focus[cid], 5.0, 1.0)
        if cfg.stress.structure_skew:
            weights *= np.where(structure_cluster[rem_idx] == struct_focus[cid], 4.0, 1.0)
        if cfg.stress.target_skew:
            weights *= np.where(target_bin[rem_idx] == target_focus[cid], 4.0, 1.0)
        weights = weights / weights.sum()
        chosen = rng.choice(rem_idx, size=sz, replace=False, p=weights)
        remaining[chosen] = False
        tmp[cid] = np.asarray(chosen, dtype=int)

    leftover = np.where(remaining)[0]
    if len(leftover) > 0:
        # Append leftovers to currently smallest clients.
        sizes_now = {cid: len(tmp.get(cid, [])) for cid in range(C)}
        for idx in leftover:
            cid = min(sizes_now, key=sizes_now.get)
            tmp[cid] = np.concatenate([tmp[cid], np.array([idx], dtype=int)])
            sizes_now[cid] += 1

    for cid in range(C):
        clients.append(np.asarray(tmp.get(cid, np.array([], dtype=int)), dtype=int))
    return clients



def _json_counts(labels: np.ndarray, n_bins: Optional[int] = None) -> str:
    labels = np.asarray(labels, dtype=int)
    if n_bins is None:
        n_bins = int(labels.max() + 1) if len(labels) else 0
    counts = np.bincount(labels, minlength=max(0, int(n_bins))).astype(int).tolist()
    return json.dumps(counts, ensure_ascii=False)


def build_partition_audit(
    client_indices: List[np.ndarray],
    comp_cluster: np.ndarray,
    structure_cluster: np.ndarray,
    target_bin: np.ndarray,
    cfg: ExperimentConfig,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Per-client and summary audit for the actual client partition."""
    C = len(client_indices)
    comp_K = int(np.max(comp_cluster) + 1) if len(comp_cluster) else 0
    struct_K = int(np.max(structure_cluster) + 1) if len(structure_cluster) else 0
    target_K = int(np.max(target_bin) + 1) if len(target_bin) else 0
    sizes = np.asarray([len(x) for x in client_indices], dtype=int)
    rows: List[Dict[str, Any]] = []
    target_entropies: List[float] = []
    structure_entropies: List[float] = []
    composition_entropies: List[float] = []

    for cid, idx in enumerate(client_indices):
        idx = np.asarray(idx, dtype=int)
        target_counts = np.bincount(target_bin[idx], minlength=max(1, target_K)) if len(idx) else np.zeros(max(1, target_K), dtype=int)
        struct_counts = np.bincount(structure_cluster[idx], minlength=max(1, struct_K)) if len(idx) else np.zeros(max(1, struct_K), dtype=int)
        comp_counts = np.bincount(comp_cluster[idx], minlength=max(1, comp_K)) if len(idx) else np.zeros(max(1, comp_K), dtype=int)
        t_ent = entropy_from_counts(target_counts) / max(1e-12, math.log(max(2, len(target_counts))))
        s_ent = entropy_from_counts(struct_counts) / max(1e-12, math.log(max(2, len(struct_counts))))
        c_ent = entropy_from_counts(comp_counts) / max(1e-12, math.log(max(2, len(comp_counts))))
        target_entropies.append(float(t_ent))
        structure_entropies.append(float(s_ent))
        composition_entropies.append(float(c_ent))
        rows.append({
            "seed": seed,
            "client_id": cid,
            "alpha": float(getattr(cfg, "dirichlet_alpha", 0.7)),
            "label_bins": int(cfg.n_target_bins),
            "structure_bins": int(cfg.n_structure_clusters),
            "composition_bins": int(cfg.n_composition_clusters),
            "num_clients": C,
            "client_size": int(len(idx)),
            "target_bin_entropy": float(t_ent),
            "structure_bin_entropy": float(s_ent),
            "composition_entropy": float(c_ent),
            "client_target_bin_distribution": json.dumps(target_counts.astype(int).tolist(), ensure_ascii=False),
            "client_structure_bin_distribution": json.dumps(struct_counts.astype(int).tolist(), ensure_ascii=False),
            "client_composition_distribution": json.dumps(comp_counts.astype(int).tolist(), ensure_ascii=False),
        })

    summary = {
        "seed": seed,
        "alpha": float(getattr(cfg, "dirichlet_alpha", 0.7)),
        "label_bins": int(cfg.n_target_bins),
        "structure_bins": int(cfg.n_structure_clusters),
        "composition_bins": int(cfg.n_composition_clusters),
        "num_clients": C,
        "client_size_min": int(sizes.min()) if len(sizes) else 0,
        "client_size_median": float(np.median(sizes)) if len(sizes) else 0.0,
        "client_size_mean": float(np.mean(sizes)) if len(sizes) else 0.0,
        "client_size_max": int(sizes.max()) if len(sizes) else 0,
        "target_bin_entropy_mean": float(np.mean(target_entropies)) if target_entropies else 0.0,
        "structure_bin_entropy_mean": float(np.mean(structure_entropies)) if structure_entropies else 0.0,
        "composition_entropy_mean": float(np.mean(composition_entropies)) if composition_entropies else 0.0,
        "quantity_imbalance": bool(cfg.stress.quantity_imbalance),
        "composition_skew": bool(cfg.stress.composition_skew),
        "structure_skew": bool(cfg.stress.structure_skew),
        "target_skew": bool(cfg.stress.target_skew),
    }
    return rows, summary


def apply_client_stress(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    client_indices: List[np.ndarray],
    cfg: ExperimentConfig,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, Dict[str, Any]]]:
    """Apply client-level data quality stress only to local train data.

    The 108-D feature contract is preserved. Missing values are first represented as
    NaN for audit, then imputed in prepare_data before StandardScaler/tensor creation.
    Element one-hot dimensions are never masked; lattice/numeric dimensions can be
    masked and stressed. Lattice modality missing masks all 9 lattice dimensions for
    a subset of samples from a stressed client.
    """
    rng = np.random.default_rng(seed + 12345)
    X = X_train_raw.copy().astype(np.float32)
    y = y_train.copy().astype(np.float32)
    C = len(client_indices)
    stressed_count = int(round(float(cfg.stress.stressed_client_ratio) * C))
    stressed_clients = set(rng.choice(np.arange(C), size=max(0, stressed_count), replace=False).tolist())
    missing_mask = np.zeros_like(X, dtype=bool)
    plan: Dict[int, Dict[str, Any]] = {}
    y_std = float(np.std(y_train)) if np.std(y_train) > 1e-12 else 1.0
    feature_std = np.nanstd(X, axis=0).astype(np.float32)
    feature_std[feature_std < 1e-12] = 1.0
    lattice_slice = slice(cfg.element_dim, cfg.element_dim + cfg.lattice_dim)
    non_element_cols = np.arange(cfg.element_dim, X.shape[1])

    for cid, idx in enumerate(client_indices):
        idx = np.asarray(idx, dtype=int)
        target_before = y[idx].copy() if len(idx) else np.array([], dtype=np.float32)
        is_stressed = cid in stressed_clients
        stress_types: List[str] = []
        feature_noise_values: List[float] = []
        target_noise_values: List[float] = []
        target_bias_value = 0.0
        lattice_missing_sample_ratio = 0.0
        has_lattice_modality_missing = False

        if len(idx) > 0 and is_stressed:
            if cfg.stress.missingness:
                sub = X[idx].copy()
                mask = np.zeros_like(sub, dtype=bool)
                # Feature-level missingness on lattice + numeric dimensions.
                if len(non_element_cols) > 0 and cfg.stress.missing_rate > 0:
                    mask_non_element = rng.random((len(idx), len(non_element_cols))) < float(cfg.stress.missing_rate)
                    mask[:, non_element_cols] = mask_non_element
                # Lattice modality missing: mask all 9 lattice dims for selected samples.
                if float(getattr(cfg.stress, "lattice_modality_missing_rate", 0.0)) > 0:
                    sample_mask = rng.random(len(idx)) < float(cfg.stress.lattice_modality_missing_rate)
                    if sample_mask.any():
                        mask[np.ix_(sample_mask, np.arange(cfg.element_dim, cfg.element_dim + cfg.lattice_dim))] = True
                    lattice_missing_sample_ratio = float(sample_mask.mean()) if len(sample_mask) else 0.0
                    has_lattice_modality_missing = bool(sample_mask.any())
                sub[mask] = np.nan
                X[idx] = sub
                missing_mask[idx] = mask
                stress_types.append("missingness")

            if cfg.stress.feature_noise:
                sub = X[idx].copy()
                noise = rng.normal(0.0, float(cfg.stress.feature_noise_std_ratio), size=sub.shape).astype(np.float32) * feature_std
                noise[:, : cfg.element_dim] = 0.0
                # Do not add noise into missing entries; they remain NaN for imputation audit.
                noise[np.isnan(sub)] = 0.0
                sub = sub + noise
                X[idx] = sub
                vals = noise[:, cfg.element_dim:].reshape(-1)
                vals = vals[np.abs(vals) > 0]
                if len(vals):
                    feature_noise_values.extend(vals.astype(float).tolist())
                stress_types.append("feature_noise")

            if cfg.stress.target_noise:
                noise_y = rng.normal(
                    0.0,
                    float(cfg.stress.target_noise_std_ratio) * y_std,
                    size=len(idx),
                ).astype(np.float32)
                y[idx] = y[idx] + noise_y
                target_noise_values.extend(noise_y.astype(float).tolist())
                stress_types.append("target_noise")

            if bool(getattr(cfg.stress, "target_bias", False)):
                target_bias_value = float(rng.normal(0.0, float(cfg.stress.target_bias_std_ratio) * y_std))
                y[idx] = y[idx] + target_bias_value
                stress_types.append("target_bias")

        target_after = y[idx].copy() if len(idx) else np.array([], dtype=np.float32)
        actual_missing_rate = float(missing_mask[idx].mean()) if len(idx) else 0.0
        actual_feature_noise_std = float(np.std(feature_noise_values)) if len(feature_noise_values) else 0.0
        actual_target_noise_std = float(np.std(target_noise_values)) if len(target_noise_values) else 0.0
        info = {
            "seed": seed,
            "client_id": cid,
            "client_size": int(len(idx)),
            "is_stressed": bool(is_stressed),
            "stressed": bool(is_stressed),  # backward-compatible alias
            "stress_type": "+".join(stress_types) if stress_types else "none",
            "configured_missing_rate": float(cfg.stress.missing_rate),
            "actual_missing_rate": actual_missing_rate,
            "configured_feature_noise_std_ratio": float(cfg.stress.feature_noise_std_ratio),
            "actual_feature_noise_std": actual_feature_noise_std,
            "configured_target_noise_std_ratio": float(cfg.stress.target_noise_std_ratio),
            "actual_target_noise_std": actual_target_noise_std,
            "configured_target_bias_std_ratio": float(getattr(cfg.stress, "target_bias_std_ratio", 0.0)),
            "target_bias": float(target_bias_value),
            "has_lattice_modality_missing": bool(has_lattice_modality_missing),
            "configured_lattice_modality_missing_rate": float(getattr(cfg.stress, "lattice_modality_missing_rate", 0.0)),
            "lattice_missing_sample_ratio": float(lattice_missing_sample_ratio),
            "target_mean_before": float(np.mean(target_before)) if len(target_before) else 0.0,
            "target_mean_after": float(np.mean(target_after)) if len(target_after) else 0.0,
            "target_std_before": float(np.std(target_before)) if len(target_before) else 0.0,
            "target_std_after": float(np.std(target_after)) if len(target_after) else 0.0,
            "feature_noise_applied": bool("feature_noise" in stress_types),
            "target_noise_applied": bool("target_noise" in stress_types),
            "target_bias_applied": bool("target_bias" in stress_types),
            "missingness_applied": bool("missingness" in stress_types),
        }
        plan[cid] = info

    client_missing_rates = np.zeros(C, dtype=np.float32)
    for cid, idx in enumerate(client_indices):
        idx = np.asarray(idx, dtype=int)
        client_missing_rates[cid] = float(missing_mask[idx].mean()) if len(idx) else 0.0
    return X, y, client_missing_rates, plan

def prepare_data(cfg: ExperimentConfig, seed: int) -> PreparedData:
    set_seed(seed)
    df = load_material_dataframe(cfg)
    X_raw_all, y_all, elem_presence_all, _ids = build_raw_features(df, cfg)
    n = len(y_all)
    all_idx = np.arange(n)

    train_val_idx, test_idx = train_test_split(
        all_idx, test_size=cfg.test_fraction, random_state=seed, shuffle=True
    )
    rel_val = cfg.val_fraction / max(1e-12, (1.0 - cfg.test_fraction))
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=rel_val, random_state=seed + 1, shuffle=True
    )

    X_train_raw = X_raw_all[train_idx].astype(np.float32)
    y_train = y_all[train_idx].astype(np.float32)
    X_val_raw = X_raw_all[val_idx].astype(np.float32)
    y_val = y_all[val_idx].astype(np.float32)
    X_test_raw = X_raw_all[test_idx].astype(np.float32)
    y_test = y_all[test_idx].astype(np.float32)
    train_elem = elem_presence_all[train_idx].astype(np.float32)
    val_elem = elem_presence_all[val_idx].astype(np.float32)
    test_elem = elem_presence_all[test_idx].astype(np.float32)

    # Preliminary clustering for client partition.
    comp_km_pre = fit_kmeans_safe(X_train_raw[:, : cfg.element_dim], cfg.n_composition_clusters, seed, "composition_pre")
    struct_raw_train = X_train_raw[:, cfg.element_dim :]
    struct_km_pre = fit_kmeans_safe(struct_raw_train, cfg.n_structure_clusters, seed, "structure_pre")
    target_bin_pre = make_target_bins(y_train, cfg.n_target_bins)

    client_indices = partition_clients(
        X_train_raw=X_train_raw,
        y_train=y_train,
        comp_cluster=comp_km_pre.labels_,
        structure_cluster=struct_km_pre.labels_,
        target_bin=target_bin_pre,
        cfg=cfg,
        seed=seed,
    )

    partition_audit_rows, partition_audit_summary = build_partition_audit(
        client_indices=client_indices,
        comp_cluster=comp_km_pre.labels_,
        structure_cluster=struct_km_pre.labels_,
        target_bin=target_bin_pre,
        cfg=cfg,
        seed=seed,
    )

    X_train_stressed, y_train_stressed, client_missing_rates, stress_plan = apply_client_stress(
        X_train_raw, y_train, client_indices, cfg, seed
    )

    # Impute train missing with train means before standardization.
    train_means = np.nanmean(X_train_stressed, axis=0)
    train_means = np.nan_to_num(train_means, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    inds = np.where(np.isnan(X_train_stressed))
    X_train_imputed = X_train_stressed.copy()
    X_train_imputed[inds] = np.take(train_means, inds[1])

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_imputed).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    # Group builders fit on train only.
    material_km = fit_kmeans_safe(X_train, cfg.n_material_clusters, seed, "material")
    structure_km = fit_kmeans_safe(X_train[:, cfg.element_dim :], cfg.n_structure_clusters, seed, "structure")

    train_material_clusters = material_km.predict(X_train).astype(int)
    val_material_clusters = material_km.predict(X_val).astype(int)
    test_material_clusters = material_km.predict(X_test).astype(int)
    train_structure_clusters = structure_km.predict(X_train[:, cfg.element_dim :]).astype(int)
    val_structure_clusters = structure_km.predict(X_val[:, cfg.element_dim :]).astype(int)
    test_structure_clusters = structure_km.predict(X_test[:, cfg.element_dim :]).astype(int)

    target_edges = np.quantile(y_train_stressed, np.linspace(0, 1, cfg.n_target_bins + 1)[1:-1])
    target_edges = np.unique(target_edges)
    train_target_bins = apply_target_bin_edges(y_train_stressed, target_edges)
    val_target_bins = apply_target_bin_edges(y_val, target_edges)
    test_target_bins = apply_target_bin_edges(y_test, target_edges)

    low_edge = float(np.quantile(y_train_stressed, cfg.target_tail_quantile))
    high_edge = float(np.quantile(y_train_stressed, 1.0 - cfg.target_tail_quantile))

    elem_freq = train_elem.sum(axis=0)
    positive_freq = elem_freq[elem_freq > 0]
    if len(positive_freq) == 0:
        rare_elements_mask = np.zeros(cfg.element_dim, dtype=bool)
    else:
        rare_threshold = float(np.quantile(positive_freq, cfg.rare_quantile))
        rare_elements_mask = (elem_freq > 0) & (elem_freq <= rare_threshold)

    train_groups = {
        "target_bin": train_target_bins,
        "target_tail": target_tail_labels(y_train_stressed, low_edge, high_edge),
        "material_cluster": train_material_clusters,
        "structure_cluster": train_structure_clusters,
        "rare_element": compute_rare_sample_mask(train_elem, rare_elements_mask),
    }
    val_groups = {
        "target_bin": val_target_bins,
        "target_tail": target_tail_labels(y_val, low_edge, high_edge),
        "material_cluster": val_material_clusters,
        "structure_cluster": val_structure_clusters,
        "rare_element": compute_rare_sample_mask(val_elem, rare_elements_mask),
    }
    test_groups = {
        "target_bin": test_target_bins,
        "target_tail": target_tail_labels(y_test, low_edge, high_edge),
        "material_cluster": test_material_clusters,
        "structure_cluster": test_structure_clusters,
        "rare_element": compute_rare_sample_mask(test_elem, rare_elements_mask),
    }

    print(
        f"[Data] split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}, "
        f"clients={len(client_indices)}, feature_dim={X_train.shape[1]}"
    )
    sizes = np.array([len(x) for x in client_indices])
    print(
        f"[Data] client sizes: min={sizes.min()}, median={np.median(sizes):.1f}, "
        f"mean={sizes.mean():.1f}, max={sizes.max()}"
    )

    return PreparedData(
        X_train=X_train,
        y_train=y_train_stressed,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        client_indices=client_indices,
        client_missing_rates=client_missing_rates,
        train_element_presence=train_elem,
        val_element_presence=val_elem,
        test_element_presence=test_elem,
        train_groups=train_groups,
        val_groups=val_groups,
        test_groups=test_groups,
        train_material_clusters=train_material_clusters,
        material_cluster_count=int(material_km.n_clusters),
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
        stress_plan=stress_plan,
        partition_audit_rows=partition_audit_rows,
        partition_audit_summary=partition_audit_summary,
    )


# =============================================================================
# Model, train, eval, FedAvg
# =============================================================================


class MaterialMLP(nn.Module):
    def __init__(self, input_dim: int = 108, hidden1: int = 128, hidden2: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def make_tensor_dataset(X: np.ndarray, y: np.ndarray) -> TensorDataset:
    return TensorDataset(torch.from_numpy(X.astype(np.float32)), torch.from_numpy(y.astype(np.float32)))


def make_client_datasets(data: PreparedData) -> List[TensorDataset]:
    out: List[TensorDataset] = []
    for idx in data.client_indices:
        out.append(make_tensor_dataset(data.X_train[idx], data.y_train[idx]))
    return out


def predict_numpy(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    ds = TensorDataset(torch.from_numpy(X.astype(np.float32)))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (xb,) in dl:
            xb = xb.to(device)
            p = model(xb).detach().cpu().numpy()
            preds.append(p)
    return np.concatenate(preds, axis=0) if preds else np.array([], dtype=np.float32)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if len(y_true) == 0:
        return {"r2": np.nan, "mae": np.nan, "rmse": np.nan}
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred) if len(y_true) >= 2 else np.nan
    return {"r2": safe_float(r2, np.nan), "mae": float(mae), "rmse": float(rmse)}


def evaluate_model(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> Dict[str, float]:
    pred = predict_numpy(model, X, device, batch_size=batch_size)
    return regression_metrics(y, pred)


def evaluate_group_metrics(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    groups: Dict[str, np.ndarray],
    device: torch.device,
    method: str,
    seed: int,
    round_idx: int,
    split: str,
    batch_size: int = 512,
) -> List[Dict[str, Any]]:
    pred = predict_numpy(model, X, device, batch_size=batch_size)
    rows: List[Dict[str, Any]] = []
    for gtype, labels in groups.items():
        labels = np.asarray(labels)
        for gid in sorted(np.unique(labels).tolist()):
            mask = labels == gid
            if mask.sum() == 0:
                continue
            m = regression_metrics(y[mask], pred[mask])
            rows.append({
                "method": method,
                "seed": seed,
                "round": round_idx,
                "split": split,
                "group_type": gtype,
                "group_id": gid,
                "group_mae": m["mae"],
                "group_rmse": m["rmse"],
                "group_r2": m["r2"],
                "n_samples": int(mask.sum()),
            })
    return rows


def evaluate_client_loss(
    model: nn.Module,
    dataset: TensorDataset,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[float, float, np.ndarray]:
    model.eval()
    dl = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    losses: List[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            per = (pred - yb) ** 2
            losses.append(per.detach().cpu().numpy())
    if not losses:
        return 0.0, 0.0, np.array([], dtype=np.float32)
    arr = np.concatenate(losses, axis=0).astype(np.float32)
    return float(arr.mean()), float(arr.std()), arr


def local_train(
    global_model: nn.Module,
    dataset: TensorDataset,
    cfg: ExperimentConfig,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float], np.ndarray, np.ndarray]:
    local_model = copy.deepcopy(global_model).to(device)
    local_model.train()
    dl = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.Adam(local_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_values: List[float] = []
    sample_losses: List[np.ndarray] = []

    for _epoch in range(cfg.local_epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = local_model(xb)
            per = (pred - yb) ** 2
            loss = per.mean()
            loss.backward()
            opt.step()
            loss_values.append(float(loss.detach().cpu().item()))
            sample_losses.append(per.detach().cpu().numpy())

    local_state = {k: v.detach().cpu().clone() for k, v in local_model.state_dict().items()}
    global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    update_vec = state_dict_difference(local_state, global_state)
    sample_loss_arr = np.concatenate(sample_losses, axis=0).astype(np.float32) if sample_losses else np.array([], dtype=np.float32)
    info = {
        "train_loss": float(np.mean(loss_values)) if loss_values else 0.0,
        "train_loss_std": float(np.std(loss_values)) if loss_values else 0.0,
        "update_norm": float(np.linalg.norm(update_vec)),
        "n_samples": int(len(dataset)),
    }
    return local_state, info, update_vec, sample_loss_arr


def fedavg_aggregate(
    global_model: nn.Module,
    local_states: List[Dict[str, torch.Tensor]],
    weights: List[int],
    device: torch.device,
) -> np.ndarray:
    if not local_states:
        return np.zeros_like(model_to_vector(global_model), dtype=np.float32)
    total = float(np.sum(weights))
    if total <= 0:
        weights = [1 for _ in local_states]
        total = float(len(local_states))
    new_state: Dict[str, torch.Tensor] = {}
    keys = local_states[0].keys()
    for k in keys:
        acc = torch.zeros_like(local_states[0][k], dtype=torch.float32)
        for st, w in zip(local_states, weights):
            acc += st[k].float() * (float(w) / total)
        new_state[k] = acc
    old_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    global_model.load_state_dict(new_state, strict=True)
    global_model.to(device)
    update_vec = state_dict_difference(new_state, old_state)
    return update_vec


# =============================================================================
# MSP and GHD profiles
# =============================================================================


@dataclass
class ClientHistory:
    selection_counts: np.ndarray
    historical_gain_ema: np.ndarray
    last_update_norm: np.ndarray
    last_update_cosine: np.ndarray
    last_local_train_loss: np.ndarray
    previous_local_eval_loss: np.ndarray
    client_val_r2_proxy: np.ndarray
    client_val_mae_proxy: np.ndarray


def init_history(num_clients: int) -> ClientHistory:
    return ClientHistory(
        selection_counts=np.zeros(num_clients, dtype=np.int64),
        historical_gain_ema=np.zeros(num_clients, dtype=np.float32),
        last_update_norm=np.zeros(num_clients, dtype=np.float32),
        last_update_cosine=np.zeros(num_clients, dtype=np.float32),
        last_local_train_loss=np.zeros(num_clients, dtype=np.float32),
        previous_local_eval_loss=np.zeros(num_clients, dtype=np.float32),
        client_val_r2_proxy=np.zeros(num_clients, dtype=np.float32),
        client_val_mae_proxy=np.zeros(num_clients, dtype=np.float32),
    )


def compute_static_msp(data: PreparedData, cfg: ExperimentConfig) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    material_K = data.material_cluster_count
    elem_dim = cfg.element_dim
    struct_slice = slice(cfg.element_dim, cfg.input_dim)

    for cid, idx in enumerate(data.client_indices):
        row: Dict[str, Any] = {"client_id": cid, "sample_size": int(len(idx))}
        if len(idx) == 0:
            # Fill empty client profile.
            row.update({
                "rare_element_ratio": 0.0,
                "target_mean": 0.0,
                "target_std": 0.0,
                "target_min": 0.0,
                "target_max": 0.0,
                "target_q25": 0.0,
                "target_q50": 0.0,
                "target_q75": 0.0,
                "target_tail_ratio": 0.0,
                "material_cluster_entropy": 0.0,
                "material_value_raw": 0.0,
            })
            for j in range(elem_dim):
                row[f"composition_{j}"] = 0.0
            for j in range(cfg.lattice_dim + cfg.numeric_dim):
                row[f"structure_mean_{j}"] = 0.0
                row[f"structure_var_{j}"] = 0.0
            for k in range(material_K):
                row[f"material_cluster_dist_{k}"] = 0.0
                row[f"coverage_{k}"] = 0.0
            rows.append(row)
            continue

        elem = data.train_element_presence[idx]
        Xc = data.X_train[idx]
        yc = data.y_train[idx]
        comp_mean = elem.mean(axis=0)
        struct = Xc[:, struct_slice]
        struct_mean = struct.mean(axis=0)
        struct_var = struct.var(axis=0)

        rare_labels = data.train_groups["rare_element"][idx]
        target_tail = data.train_groups["target_tail"][idx]
        mat_labels = data.train_material_clusters[idx]
        mat_counts = np.bincount(mat_labels, minlength=material_K).astype(np.float64)
        mat_dist = mat_counts / max(1.0, mat_counts.sum())
        mat_entropy = entropy_from_counts(mat_counts) / max(1e-12, math.log(max(2, material_K)))
        coverage = (mat_counts > 0).astype(float)
        target_std = float(np.std(yc))
        target_tail_ratio = float((target_tail > 0).mean())
        rare_ratio = float(rare_labels.mean())

        row.update({
            "rare_element_ratio": rare_ratio,
            "target_mean": float(np.mean(yc)),
            "target_std": target_std,
            "target_min": float(np.min(yc)),
            "target_max": float(np.max(yc)),
            "target_q25": float(np.quantile(yc, 0.25)),
            "target_q50": float(np.quantile(yc, 0.50)),
            "target_q75": float(np.quantile(yc, 0.75)),
            "target_tail_ratio": target_tail_ratio,
            "material_cluster_entropy": float(mat_entropy),
        })
        for j in range(elem_dim):
            row[f"composition_{j}"] = float(comp_mean[j])
        for j in range(struct.shape[1]):
            row[f"structure_mean_{j}"] = float(struct_mean[j])
            row[f"structure_var_{j}"] = float(struct_var[j])
        for k in range(material_K):
            row[f"material_cluster_dist_{k}"] = float(mat_dist[k])
            row[f"coverage_{k}"] = float(coverage[k])
        row["material_value_raw"] = (
            0.40 * rare_ratio + 0.30 * target_tail_ratio + 0.20 * float(mat_entropy) + 0.10 * target_std
        )
        rows.append(row)

    df = pd.DataFrame(rows)
    df["material_value_score"] = minmax(df["material_value_raw"].values)
    return df


def compute_round_profiles(
    model: nn.Module,
    client_datasets: List[TensorDataset],
    static_msp: pd.DataFrame,
    data: PreparedData,
    history: ClientHistory,
    cfg: ExperimentConfig,
    device: torch.device,
    round_idx: int,
) -> pd.DataFrame:
    C = len(client_datasets)
    local_losses = np.zeros(C, dtype=np.float32)
    loss_stds = np.zeros(C, dtype=np.float32)
    for cid, ds in enumerate(client_datasets):
        loss_mean, loss_std, _ = evaluate_client_loss(model, ds, device, batch_size=cfg.batch_size * 4)
        local_losses[cid] = loss_mean
        loss_stds[cid] = loss_std

    sample_sizes = static_msp["sample_size"].values.astype(np.float64)
    size_score = minmax(np.log1p(sample_sizes))
    loss_norm = minmax(local_losses)
    inv_loss_score = 1.0 - loss_norm
    loss_std_norm = minmax(loss_stds)
    update_norm_norm = minmax(history.last_update_norm)
    hist_gain_score = minmax(history.historical_gain_ema)
    selection_freq = history.selection_counts.astype(np.float64) / max(1, round_idx)
    selection_freq_norm = minmax(selection_freq)
    missing_rate = data.client_missing_rates.astype(np.float64)

    # GHD: soft diagnosis, not hard filtering.
    risk_score = (
        0.35 * missing_rate
        + 0.25 * loss_std_norm
        + 0.20 * update_norm_norm
        + 0.20 * (1.0 - hist_gain_score)
    )
    risk_score = minmax(risk_score)
    reliability_score = (
        0.35 * size_score + 0.25 * inv_loss_score + 0.25 * hist_gain_score + 0.15 * (1.0 - risk_score)
    )
    reliability_score = minmax(reliability_score)
    high_potential_score = minmax(loss_norm * (1.0 - risk_score) * (0.5 + 0.5 * hist_gain_score))
    under_selected_score = 1.0 - selection_freq_norm

    w = cfg.pool_weights
    material_value = static_msp["material_value_score"].values.astype(np.float64)
    combined_score = (
        w.w_reliability * reliability_score
        + w.w_material * material_value
        + w.w_high_potential * high_potential_score
        + w.w_under_selected * under_selected_score
        - w.w_risk * risk_score
    )
    combined_score = minmax(combined_score)

    dynamic = pd.DataFrame({
        "client_id": np.arange(C),
        "round": round_idx,
        "size_score": size_score,
        "missing_rate": missing_rate,
        "local_loss": local_losses,
        "loss_std": loss_stds,
        "update_norm": history.last_update_norm,
        "update_cosine": history.last_update_cosine,
        "historical_gain": history.historical_gain_ema,
        "selection_freq": selection_freq,
        "reliability_score": reliability_score,
        "risk_score": risk_score,
        "high_potential_score": high_potential_score,
        "under_selected_score": under_selected_score,
        "combined_score": combined_score,
        "client_val_r2_proxy": history.client_val_r2_proxy,
        "client_val_mae_proxy": history.client_val_mae_proxy,
        "loss_drop_proxy": history.previous_local_eval_loss - local_losses,
    })
    out = static_msp.merge(dynamic, on="client_id", how="left")

    # Attach actual per-client stress audit fields to round profiles so that
    # candidate_pool / prior_debug / selection summaries can explain behavior.
    stress_df = pd.DataFrame(list(data.stress_plan.values())) if getattr(data, "stress_plan", None) else pd.DataFrame()
    if not stress_df.empty and "client_id" in stress_df.columns:
        keep_cols = [
            "client_id", "is_stressed", "stress_type", "actual_missing_rate",
            "actual_feature_noise_std", "actual_target_noise_std", "target_bias",
            "lattice_missing_sample_ratio", "feature_noise_applied", "target_noise_applied",
            "target_bias_applied", "missingness_applied",
        ]
        keep_cols = [c for c in keep_cols if c in stress_df.columns]
        out = out.merge(stress_df[keep_cols], on="client_id", how="left")
    for c, default in [
        ("is_stressed", False), ("stress_type", "none"), ("actual_missing_rate", 0.0),
        ("actual_feature_noise_std", 0.0), ("actual_target_noise_std", 0.0),
        ("target_bias", 0.0), ("lattice_missing_sample_ratio", 0.0),
    ]:
        if c not in out.columns:
            out[c] = default
    return out


# =============================================================================
# Method aliases for clean experiment reporting
# =============================================================================


METHOD_ALIAS: Dict[str, str] = {
    "random_k": "random_k",
    "top_loss_oort": "top_loss_oort",
    "fedppo_adapted": "fedppo_regression",
    "fedppo_ghd_prior": "fedppo_ghd_prior",
    "fedppo_msp_prior": "fedppo_msp_prior",
    "matfedppo_fixed_prior": "matfedppo_fixed_prior",
    "matfedppo_fixed_prior_eta0": "matfedppo_fixed_prior_eta0",
    "matfedppo_fixed_prior_eta001": "matfedppo_fixed_prior_eta001",
    "matfedppo_fixed_prior_eta002": "matfedppo_fixed_prior_eta002",
    "matfedppo_fixed_prior_eta005": "matfedppo_fixed_prior_eta005",
    "matfedppo_fixed_prior_eta010": "matfedppo_fixed_prior_eta010",
    "matfedppo_fixed_prior_eta015": "matfedppo_fixed_prior_eta015",
    "matfedppo_fixed_prior_eta020": "matfedppo_fixed_prior_eta020",
    "matfedppo_fixed_prior_eta025": "matfedppo_fixed_prior_eta025",
    "pool_random": "ghd_msp_space_random",
    "pool_static": "ghd_msp_space_topk",
    "pool_ppo": "ghd_msp_fedppo_v0",
    "pool_no_ghd_random": "msp_space_random",
    "pool_no_msp_random": "ghd_space_random",
    "pool_no_ghd_ppo": "msp_space_ppo_v0",
    "pool_no_msp_ppo": "ghd_space_ppo_v0",
    "stage1_profile7_cover8_random": "stage1_profile7_cover8_random",
    "stage1_profile7_cover8_fixedtopk": "stage1_profile7_cover8_fixedtopk",
    "stage1_profile7_cover8_matfedppo_eta015": "stage1_profile7_cover8_matfedppo_eta015",
    "stage1_profile7_cover8_oort": "stage1_profile7_cover8_oort",
    "stage1_coarsebin_random": "stage1_coarsebin_random",
    "stage1_coarsebin_oort": "stage1_coarsebin_oort",
    "stage1_coarsebin_matfedppo_eta015": "stage1_coarsebin_matfedppo_eta015",
    "stage1_notarget_random": "stage1_notarget_random",
    "stage1_notarget_stratified_random": "stage1_notarget_stratified_random",
    "stage1_notarget_utility_only_random": "stage1_notarget_utility_only_random",
    "stage1_notarget_coverage_only_random": "stage1_notarget_coverage_only_random",
    "stage1_notarget_norisk_random": "stage1_notarget_norisk_random",
    "stage1_notarget_dimshuffle_random": "stage1_notarget_dimshuffle_random",
    "stage1_notarget_staticpool_random": "stage1_notarget_staticpool_random",
    "stage1_notarget_dimshuffle_staticpool_random": "stage1_notarget_dimshuffle_staticpool_random",
    "stage1_notarget_dimshuffle_oort": "stage1_notarget_dimshuffle_oort",
    "stage1_notarget_oort": "stage1_notarget_oort",
    "stage1_notarget_matfedppo_eta015": "stage1_notarget_matfedppo_eta015",
    "profile_flpool_random": "profile_flpool_random",
    "profile_clusteredpool_random": "profile_clusteredpool_random",
    "oort_pool_random": "oort_pool_random",
    "fedrlcs_adapted": "fedrlcs_adapted",
    "favor_adapted": "favor_adapted",
}

METHOD_ROLE: Dict[str, str] = {
    "random_k": "baseline_random",
    "top_loss_oort": "baseline_loss_driven",
    "fedppo_adapted": "baseline_fedppo_regression",
    "fedppo_ghd_prior": "ablation_fedppo_plus_ghd_prior",
    "fedppo_msp_prior": "ablation_fedppo_plus_msp_prior",
    "matfedppo_fixed_prior": "main_lite_fixed_prior",
    "matfedppo_fixed_prior_eta0": "sanity_eta0_fixed_prior",
    "matfedppo_fixed_prior_eta001": "sanity_eta001_fixed_prior",
    "matfedppo_fixed_prior_eta002": "sanity_eta002_fixed_prior",
    "matfedppo_fixed_prior_eta005": "sanity_eta005_fixed_prior",
    "matfedppo_fixed_prior_eta010": "sanity_eta010_fixed_prior",
    "matfedppo_fixed_prior_eta015": "sanity_eta015_fixed_prior",
    "matfedppo_fixed_prior_eta020": "sanity_eta020_fixed_prior",
    "matfedppo_fixed_prior_eta025": "sanity_eta025_fixed_prior",
    "pool_random": "aux_action_space_random_v0",
    "pool_static": "aux_action_space_topk_v0",
    "pool_ppo": "legacy_main_v0",
    "pool_no_ghd_random": "aux_msp_space_random",
    "pool_no_msp_random": "aux_ghd_space_random",
    "pool_no_ghd_ppo": "legacy_msp_space_ppo_v0",
    "pool_no_msp_ppo": "legacy_ghd_space_ppo_v0",
    "stage1_profile7_cover8_random": "stage1_profile7_cover8_random_readout",
    "stage1_profile7_cover8_fixedtopk": "stage1_profile7_cover8_fixedtopk_readout",
    "stage1_profile7_cover8_matfedppo_eta015": "stage1_profile7_cover8_matfedppo_eta015_readout",
    "stage1_profile7_cover8_oort": "stage1_profile7_cover8_oort_loss_readout",
    "stage1_coarsebin_random": "stage1_coarsebin_random_readout",
    "stage1_coarsebin_oort": "stage1_coarsebin_oort_loss_readout",
    "stage1_coarsebin_matfedppo_eta015": "stage1_coarsebin_matfedppo_eta015_readout",
    "stage1_notarget_random": "stage1_notarget_random_readout",
    "stage1_notarget_stratified_random": "profile_stratified_random_no_target_readout",
    "stage1_notarget_utility_only_random": "mechanism_utility_only_no_target_readout",
    "stage1_notarget_coverage_only_random": "mechanism_coverage_only_no_target_readout",
    "stage1_notarget_norisk_random": "mechanism_risk_free_matdpcp_nt_readout",
    "stage1_notarget_dimshuffle_random": "stage1_notarget_dimshuffle_random_readout",
    "stage1_notarget_staticpool_random": "stage1_notarget_staticpool_random_readout",
    "stage1_notarget_dimshuffle_staticpool_random": "stage1_notarget_dimshuffle_staticpool_random_readout",
    "stage1_notarget_dimshuffle_oort": "stage1_notarget_dimshuffle_oort_loss_readout",
    "stage1_notarget_oort": "stage1_notarget_oort_loss_readout",
    "stage1_notarget_matfedppo_eta015": "stage1_notarget_matfedppo_eta015_readout",
    "profile_flpool_random": "external_candidate_pool_facility_location_stochastic_readout",
    "profile_clusteredpool_random": "external_candidate_pool_clustered_stochastic_readout",
    "oort_pool_random": "external_candidate_pool_loss_utility_stochastic_readout",
}


PAPER_METHOD: Dict[str, str] = {
    "random_k": "Random-K",
    "top_loss_oort": "Oort",
    "fedppo_adapted": "FedPPO-Reg",
    "stage1_profile7_cover8_random": "MatDPCP-Full",
    "stage1_coarsebin_random": "MatDPCP-Coarse",
    "stage1_notarget_random": "MatDPCP-NT",
    "stage1_notarget_stratified_random": "Profile-Stratified Random",
    "stage1_notarget_utility_only_random": "Utility-only",
    "stage1_notarget_coverage_only_random": "Coverage-only",
    "stage1_notarget_norisk_random": "Risk-free MatDPCP-NT",
    "stage1_profile7_cover8_oort": "MatDPCP-Full-Oort",
    "stage1_coarsebin_oort": "MatDPCP-Coarse-Oort",
    "stage1_notarget_oort": "MatDPCP-NT-Oort",
    "stage1_notarget_dimshuffle_random": "MatDPCP-NT-DimShuffle",
    "stage1_notarget_staticpool_random": "MatDPCP-NT-StaticPool",
    "stage1_notarget_dimshuffle_staticpool_random": "MatDPCP-NT-DimShuffle-StaticPool",
    "profile_flpool_random": "Profile-FLPool",
    "profile_clusteredpool_random": "Profile-ClusteredPool",
    "oort_pool_random": "OortPool-Stoch",
}


def paper_method_name(method_internal: str) -> str:
    return PAPER_METHOD.get(str(method_internal), method_alias(str(method_internal)))


def method_alias(method_internal: str) -> str:
    return METHOD_ALIAS.get(str(method_internal), str(method_internal))


def method_role(method_internal: str) -> str:
    return METHOD_ROLE.get(str(method_internal), "unspecified")


def add_method_alias_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep method_internal and expose clean method alias in every output CSV."""
    if df is None or df.empty or "method" not in df.columns:
        return df
    out = df.copy()
    if "method_internal" in out.columns:
        internal = out["method_internal"].astype(str)
    else:
        internal = out["method"].astype(str)
        insert_at = list(out.columns).index("method")
        out.insert(insert_at, "method_internal", internal)
    out["method"] = internal.map(method_alias)
    if "paper_method" not in out.columns:
        insert_at = list(out.columns).index("method") + 1
        out.insert(insert_at, "paper_method", internal.map(paper_method_name))
    else:
        out["paper_method"] = internal.map(paper_method_name)
    if "method_role" not in out.columns:
        insert_at = list(out.columns).index("paper_method") + 1
        out.insert(insert_at, "method_role", internal.map(method_role))
    else:
        out["method_role"] = internal.map(method_role)
    return out


# =============================================================================
# Candidate pool and readouts
# =============================================================================


POOL_METHOD_VARIANTS: Dict[str, str] = {
    "pool_random": "full",
    "pool_static": "full",
    "pool_ppo": "full",
    "pool_no_ghd_random": "no_ghd",
    "pool_no_msp_random": "no_msp",
    "pool_no_ghd_ppo": "no_ghd",
    "pool_no_msp_ppo": "no_msp",
}
POOL_RANDOM_METHODS = {"pool_random", "pool_no_ghd_random", "pool_no_msp_random"}
POOL_STATIC_METHODS = {"pool_static"}
POOL_PPO_METHODS = {"pool_ppo", "pool_no_ghd_ppo", "pool_no_msp_ppo"}
POOL_METHODS = set(POOL_METHOD_VARIANTS.keys())

# MatFedPPO-Lite methods: same FedPPO-regression PPO backbone, with lightweight logit priors.
FEDPPO_PRIOR_METHODS = {
    "fedppo_ghd_prior",
    "fedppo_msp_prior",
    "matfedppo_fixed_prior",
    "matfedppo_fixed_prior_eta0",
    "matfedppo_fixed_prior_eta001",
    "matfedppo_fixed_prior_eta002",
    "matfedppo_fixed_prior_eta005",
    "matfedppo_fixed_prior_eta010",
    "matfedppo_fixed_prior_eta015",
    "matfedppo_fixed_prior_eta020",
    "matfedppo_fixed_prior_eta025",
}
FEDPPO_STYLE_METHODS = {"fedppo_adapted"} | FEDPPO_PRIOR_METHODS

# Stage-I profile-utility + coverage-anchor diagnostic methods.
# These methods are deliberately small-scope: they only replace the candidate-pool
# construction / action space, and keep model, local training and FedAvg unchanged.
STAGE1_PROFILE_COVER_RANDOM_METHODS = {
    "stage1_profile7_cover8_random",
    "stage1_coarsebin_random",
    "stage1_notarget_random",
    "stage1_notarget_stratified_random",
    "stage1_notarget_utility_only_random",
    "stage1_notarget_coverage_only_random",
    "stage1_notarget_norisk_random",
    "stage1_notarget_dimshuffle_random",
    "stage1_notarget_staticpool_random",
    "stage1_notarget_dimshuffle_staticpool_random",
}
STAGE1_PROFILE_COVER_FIXED_METHODS = {"stage1_profile7_cover8_fixedtopk"}
STAGE1_PROFILE_COVER_MATFEDPPO_METHODS = {
    "stage1_profile7_cover8_matfedppo_eta015",
    "stage1_coarsebin_matfedppo_eta015",
    "stage1_notarget_matfedppo_eta015",
}
# Oort-rescue diagnostic: keep Stage-I fixed, consume its pool with a pure
# Oort-style high-local-loss readout. No additional risk penalty or pool score is used.
STAGE1_PROFILE_COVER_OORT_METHODS = {
    "stage1_profile7_cover8_oort",
    "stage1_coarsebin_oort",
    "stage1_notarget_oort",
    "stage1_notarget_dimshuffle_oort",
}
STAGE1_PROFILE_COVER_METHODS = (
    STAGE1_PROFILE_COVER_RANDOM_METHODS
    | STAGE1_PROFILE_COVER_FIXED_METHODS
    | STAGE1_PROFILE_COVER_MATFEDPPO_METHODS
    | STAGE1_PROFILE_COVER_OORT_METHODS
)

# External candidate-pool construction baselines.
# These are intentionally small-scope, no-target profile-space pool constructors:
#   - profile_flpool_random: facility-location / submodular-inspired representative pool.
#   - profile_clusteredpool_random: profile-clustered representative pool.
#   - oort_pool_random: loss/utility top-M pool with stochastic readout.
# They do not modify the model, local training, optimizer, FedAvg, or MatDPCP itself.
EXTERNAL_CANDIDATE_POOL_METHODS = {
    "profile_flpool_random",
    "profile_clusteredpool_random",
    "oort_pool_random",
}


def stage1_method_spec(method: str) -> Tuple[str, str, str, bool]:
    """Return (privacy_mode, readout_type, coverage_policy, static_pool) for Stage-I methods."""
    method = str(method)
    static_pool = False
    coverage_policy = "global_deficit"

    if method.startswith("stage1_coarsebin_"):
        privacy_mode = "coarse_bin"
    elif method.startswith("stage1_notarget_"):
        privacy_mode = "no_target"
    elif method.startswith("stage1_profile7_cover8_"):
        privacy_mode = "full"
    else:
        raise ValueError(f"Unknown Stage-I method: {method}")

    if "dimshuffle" in method:
        coverage_policy = "dimshuffle_minbin"
    if "staticpool" in method:
        static_pool = True
        # Paper-risk cleanup: MatDPCP-NT-StaticPool must freeze the round-1
        # pool constructed by the main global-deficit policy.  The old behavior
        # is kept only under the explicit DimShuffle-StaticPool method name.
        if method == "stage1_notarget_staticpool_random":
            coverage_policy = "global_deficit"
        elif "dimshuffle_staticpool" in method:
            coverage_policy = "dimshuffle_minbin"

    if method.endswith("_random"):
        readout_type = "random"
    elif method.endswith("_oort"):
        readout_type = "oort"
    elif method.endswith("_fixedtopk"):
        readout_type = "fixedtopk"
    elif method.endswith("_matfedppo_eta015"):
        readout_type = "matfedppo_eta015"
    else:
        raise ValueError(f"Cannot infer Stage-I readout type for method: {method}")
    return privacy_mode, readout_type, coverage_policy, static_pool


def pool_variant_for_method(method: str) -> str:
    return POOL_METHOD_VARIANTS.get(method, "full")


def _allocate_counts(M: int, specs: List[Tuple[str, str, float, bool]]) -> List[Tuple[str, str, int, bool]]:
    """Allocate sub-pool sizes from ratios while keeping total exactly M."""
    if M <= 0:
        return []
    raw = [(name, col, max(1, int(round(M * ratio))), asc) for name, col, ratio, asc in specs]
    total = sum(x[2] for x in raw)
    # Trim from the largest buckets until total <= M.
    while total > M:
        idx = max(range(len(raw)), key=lambda i: raw[i][2])
        name, col, n, asc = raw[idx]
        if n > 1:
            raw[idx] = (name, col, n - 1, asc)
            total -= 1
        else:
            break
    # Add to the first bucket until total == M.
    while total < M:
        name, col, n, asc = raw[0]
        raw[0] = (name, col, n + 1, asc)
        total += 1
    return raw


def build_stratified_union_candidate_pool(
    profiles: pd.DataFrame,
    cfg: ExperimentConfig,
    variant: str = "full",
) -> pd.DataFrame:
    """Build candidate pool for full and module-ablation variants.

    variant='full':     GHD + MSP + high-potential + under-selected.
    variant='no_ghd':   MSP + under-selected only; GHD-derived reliability/risk/local-loss/history signals
                        are not used for pool scoring or PPO state.
    variant='no_msp':   GHD + high-potential + under-selected only; material semantic value/coverage
                        are not used for pool scoring or PPO state.
    """
    M = min(cfg.M, len(profiles))
    if M <= 0:
        out = profiles.iloc[[]].copy()
        out["pool_variant"] = variant
        return out

    df = profiles.copy()
    if "full_combined_score" not in df.columns:
        df["full_combined_score"] = df.get("combined_score", 0.0)

    if variant == "full":
        # Use the configured full GHD+MSP score computed in compute_round_profiles.
        df["pool_combined_score"] = df["full_combined_score"].values.astype(float)
        sub_specs = _allocate_counts(M, [
            ("reliable", "reliability_score", 0.30, False),
            ("material", "material_value_score", 0.30, False),
            ("high_potential", "high_potential_score", 0.20, False),
            ("under_selected", "under_selected_score", 0.20, False),
        ])
    elif variant == "no_ghd":
        # MSP-only candidate construction, plus the neutral under-selected exploration term.
        mat = df["material_value_score"].values.astype(float) if "material_value_score" in df else np.zeros(len(df))
        under = df["under_selected_score"].values.astype(float) if "under_selected_score" in df else np.zeros(len(df))
        df["pool_combined_score"] = minmax(0.85 * mat + 0.15 * under)
        sub_specs = _allocate_counts(M, [
            ("material_no_ghd", "material_value_score", 0.70, False),
            ("under_selected_no_ghd", "under_selected_score", 0.30, False),
        ])
    elif variant == "no_msp":
        # GHD-only candidate construction, plus high-potential and under-selected.
        rel = df["reliability_score"].values.astype(float) if "reliability_score" in df else np.zeros(len(df))
        pot = df["high_potential_score"].values.astype(float) if "high_potential_score" in df else np.zeros(len(df))
        under = df["under_selected_score"].values.astype(float) if "under_selected_score" in df else np.zeros(len(df))
        risk = df["risk_score"].values.astype(float) if "risk_score" in df else np.zeros(len(df))
        df["pool_combined_score"] = minmax(0.45 * rel + 0.35 * pot + 0.20 * under - 0.25 * risk)
        sub_specs = _allocate_counts(M, [
            ("reliable_no_msp", "reliability_score", 0.40, False),
            ("high_potential_no_msp", "high_potential_score", 0.40, False),
            ("under_selected_no_msp", "under_selected_score", 0.20, False),
        ])
    else:
        raise ValueError(f"Unknown candidate pool variant: {variant}")

    # For readout and logs, combined_score always means the score actually used by this pool variant.
    df["combined_score"] = df["pool_combined_score"].values.astype(float)
    df["pool_variant"] = variant

    source_map: Dict[int, List[str]] = {}
    for name, col, n_take, asc in sub_specs:
        if col not in df.columns or n_take <= 0:
            continue
        top = df.sort_values(col, ascending=asc).head(n_take)
        for cid in top["client_id"].astype(int).tolist():
            source_map.setdefault(cid, []).append(name)

    pool_ids = list(source_map.keys())
    if len(pool_ids) < M:
        for cid in df.sort_values("combined_score", ascending=False)["client_id"].astype(int).tolist():
            if cid not in source_map:
                source_map[cid] = [f"fill_{variant}_combined"]
                pool_ids.append(cid)
                if len(pool_ids) >= M:
                    break

    pool_df = df[df["client_id"].isin(pool_ids)].copy()
    pool_df["source_pool"] = pool_df["client_id"].astype(int).map(lambda x: "+".join(source_map.get(x, ["unknown"])))

    if len(pool_df) > M:
        pool_df = pool_df.sort_values("combined_score", ascending=False).head(M).copy()
    pool_df = pool_df.sort_values("combined_score", ascending=False).reset_index(drop=True)
    return pool_df


def _stage1_col(df: pd.DataFrame, name: str, default: float = 0.0) -> np.ndarray:
    if name in df.columns:
        return df[name].values.astype(float)
    return np.full(len(df), float(default), dtype=float)



def _stage1_three_bins(values: Sequence[float], n_bins: int = 3) -> np.ndarray:
    """Low/mid/high-style quantile bins used by privacy-light Stage-I."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.zeros(0, dtype=int)
    finite = values[np.isfinite(values)]
    fill = float(np.median(finite)) if len(finite) else 0.0
    values = np.nan_to_num(values, nan=fill, posinf=fill, neginf=fill)
    if float(np.std(values)) < 1e-12:
        return np.zeros(len(values), dtype=int)
    cuts = np.unique(np.quantile(values, np.linspace(0.0, 1.0, int(n_bins) + 1)[1:-1]))
    if len(cuts) == 0:
        return np.zeros(len(values), dtype=int)
    return np.digitize(values, cuts, right=True).astype(int)


def _stage1_bin_score(bins: Sequence[int]) -> np.ndarray:
    bins = np.asarray(bins, dtype=float)
    if len(bins) == 0:
        return np.zeros(0, dtype=float)
    max_bin = max(float(np.nanmax(bins)), 1.0)
    return np.nan_to_num(bins / max_bin, nan=0.0, posinf=0.0, neginf=0.0).astype(float)


def make_stage1_privacy_view(profiles: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Build the dataframe consumed by Stage-I under a privacy-light mode.

    This is not differential privacy. In the centralized simulator we still compute
    the full profile for audit/baselines, but Stage-I consumes only the fields
    exposed by this view. For privacy-light modes, exact sensitive fields are not
    consumed by Stage-I and are also masked in candidate_pool.csv logging.
    """
    mode = str(mode or "full").strip().lower()
    if mode not in {"full", "coarse_bin", "no_target"}:
        raise ValueError(f"Unknown stage1_privacy_mode={mode}")

    # copy() defragments the wide profile table enough to avoid repeated pandas
    # PerformanceWarning when we add the Stage-I audit columns below.
    out = profiles.copy(deep=True)
    n = len(out)

    if n == 0:
        meta = pd.DataFrame({
            "stage1_privacy_mode": pd.Series(dtype="object"),
            "stage1_sensitive_fields_masked": pd.Series(dtype="bool"),
            "stage1_target_features_removed": pd.Series(dtype="bool"),
        }, index=out.index)
        return pd.concat([out, meta], axis=1).copy()

    def col(name: str, default: float = 0.0) -> np.ndarray:
        return _stage1_col(out, name, default=default)

    sample_size = col("sample_size", 1.0)
    target_mean = col("target_mean")
    target_std = col("target_std")
    rare = col("rare_element_ratio")
    entropy = col("material_cluster_entropy")
    risk = col("risk_score")

    struct_cols = [c for c in out.columns if c.startswith("structure_mean_") or c.startswith("structure_var_")]
    if struct_cols:
        struct_mat = out[struct_cols].to_numpy(dtype=float)
        structure_anchor = np.nanmean(np.abs(struct_mat), axis=1)
    else:
        structure_anchor = np.zeros(n, dtype=float)
    structure_anchor = np.nan_to_num(structure_anchor, nan=0.0, posinf=0.0, neginf=0.0)

    size_bin = _stage1_three_bins(sample_size, 3)
    target_mean_bin = _stage1_three_bins(target_mean, 3)
    target_std_bin = _stage1_three_bins(target_std, 3)
    rare_bin = _stage1_three_bins(rare, 3)
    entropy_bin = _stage1_three_bins(entropy, 3)
    structure_bin = _stage1_three_bins(structure_anchor, 3)
    risk_bin = _stage1_three_bins(risk, 3)

    size_bin_score = _stage1_bin_score(size_bin)
    target_mean_bin_score = _stage1_bin_score(target_mean_bin)
    target_std_bin_score = _stage1_bin_score(target_std_bin)
    rare_bin_score = _stage1_bin_score(rare_bin)
    entropy_bin_score = _stage1_bin_score(entropy_bin)
    structure_bin_score = _stage1_bin_score(structure_bin)
    risk_bin_score = _stage1_bin_score(risk_bin)

    notarget_raw = (
        0.40 * entropy_bin_score
        + 0.35 * rare_bin_score
        + 0.15 * structure_bin_score
        + 0.10 * size_bin_score
    )

    stage1_cols = pd.DataFrame({
        "stage1_structure_anchor": structure_anchor,
        "stage1_size_bin": size_bin,
        "stage1_target_mean_bin": target_mean_bin,
        "stage1_target_std_bin": target_std_bin,
        "stage1_rare_bin": rare_bin,
        "stage1_entropy_bin": entropy_bin,
        "stage1_structure_bin": structure_bin,
        "stage1_risk_bin": risk_bin,
        "stage1_size_bin_score": size_bin_score,
        "stage1_target_mean_bin_score": target_mean_bin_score,
        "stage1_target_std_bin_score": target_std_bin_score,
        "stage1_rare_bin_score": rare_bin_score,
        "stage1_entropy_bin_score": entropy_bin_score,
        "stage1_structure_bin_score": structure_bin_score,
        "stage1_risk_bin_score": risk_bin_score,
        "material_value_notarget_score": minmax(notarget_raw),
        "stage1_privacy_mode": mode,
        "stage1_sensitive_fields_masked": bool(mode != "full"),
        "stage1_target_features_removed": bool(mode == "no_target"),
    }, index=out.index)

    # Replace any existing Stage-I columns atomically to avoid fragmented frames
    # from repeated column insertion across rounds.
    out = out.drop(columns=[c for c in stage1_cols.columns if c in out.columns], errors="ignore")
    out = pd.concat([out, stage1_cols], axis=1).copy()

    # Stage-I consumption view: overwrite only the scalar fields Stage-I may use.
    # For privacy-light modes this ensures downstream scoring / deficit filling
    # sees bin-derived surrogates rather than exact profile values.
    if mode == "coarse_bin":
        updates = pd.DataFrame({
            "sample_size": out["stage1_size_bin_score"].values,
            "target_mean": np.full(n, np.nan),
            "target_std": out["stage1_target_std_bin_score"].values,
            "rare_element_ratio": out["stage1_rare_bin_score"].values,
            "material_cluster_entropy": out["stage1_entropy_bin_score"].values,
            "stage1_structure_anchor": out["stage1_structure_bin_score"].values,
            "risk_score": out["stage1_risk_bin_score"].values,
            "stage1_target_mean_bin": np.full(n, -1, dtype=int),
            "stage1_target_mean_bin_score": np.zeros(n, dtype=float),
            "material_value_score": minmax(
                0.30 * out["stage1_entropy_bin_score"].values.astype(float)
                + 0.25 * out["stage1_rare_bin_score"].values.astype(float)
                + 0.20 * out["stage1_target_std_bin_score"].values.astype(float)
                + 0.15 * out["stage1_size_bin_score"].values.astype(float)
                + 0.10 * out["stage1_structure_bin_score"].values.astype(float)
            ),
        }, index=out.index)
        for c in updates.columns:
            out[c] = updates[c].values

    elif mode == "no_target":
        updates = pd.DataFrame({
            "sample_size": out["stage1_size_bin_score"].values,
            "rare_element_ratio": out["stage1_rare_bin_score"].values,
            "material_cluster_entropy": out["stage1_entropy_bin_score"].values,
            "stage1_structure_anchor": out["stage1_structure_bin_score"].values,
            "risk_score": out["stage1_risk_bin_score"].values,
            "material_value_score": out["material_value_notarget_score"].values,
            "target_mean": np.full(n, np.nan),
            "target_std": np.full(n, np.nan),
            "target_min": np.full(n, np.nan),
            "target_max": np.full(n, np.nan),
            "target_q25": np.full(n, np.nan),
            "target_q50": np.full(n, np.nan),
            "target_q75": np.full(n, np.nan),
            "target_tail_ratio": np.full(n, np.nan),
            "material_value_raw": np.full(n, np.nan),
            "stage1_target_mean_bin": np.full(n, -1, dtype=int),
            "stage1_target_std_bin": np.full(n, -1, dtype=int),
            "stage1_target_mean_bin_score": np.zeros(n, dtype=float),
            "stage1_target_std_bin_score": np.zeros(n, dtype=float),
        }, index=out.index)
        for c in updates.columns:
            if c in out.columns:
                out[c] = updates[c].values
            else:
                out = pd.concat([out, updates[[c]]], axis=1)

    # Do not physically blank thousands of high-dimensional columns here; the
    # saved candidate_pool.csv is constructed from a whitelist and now masks exact
    # sensitive scalar fields based on stage1_privacy_mode. Avoiding the in-memory
    # blanking keeps the experiment fast and eliminates fragmentation warnings.
    return out.copy()

def compute_stage1_profile_cover_scores(profiles: pd.DataFrame, privacy_mode: str = "full") -> pd.DataFrame:
    """Compute Stage-I profile and anchor scores under a privacy-light mode."""
    out = make_stage1_privacy_view(profiles, privacy_mode)
    n = len(out)
    if n == 0:
        score_cols = pd.DataFrame({
            "stage1_profile_score_raw": pd.Series(dtype=float),
            "stage1_profile_score": pd.Series(dtype=float),
            "stage1_anchor_score": pd.Series(dtype=float),
        }, index=out.index)
        return pd.concat([out, score_cols], axis=1).copy()

    mode = str(privacy_mode or "full").strip().lower()
    under = _stage1_col(out, "under_selected_score")

    if mode == "coarse_bin":
        raw = (
            0.30 * out["stage1_entropy_bin_score"].values.astype(float)
            + 0.25 * out["stage1_rare_bin_score"].values.astype(float)
            + 0.20 * out["stage1_target_std_bin_score"].values.astype(float)
            + 0.15 * out["stage1_size_bin_score"].values.astype(float)
            + 0.10 * out["stage1_structure_bin_score"].values.astype(float)
        )
        risk_for_anchor = out["stage1_risk_bin_score"].values.astype(float)
    elif mode == "no_target":
        raw = (
            0.35 * out["stage1_entropy_bin_score"].values.astype(float)
            + 0.30 * out["stage1_rare_bin_score"].values.astype(float)
            + 0.20 * out["stage1_size_bin_score"].values.astype(float)
            + 0.15 * out["stage1_structure_bin_score"].values.astype(float)
        )
        risk_for_anchor = out["stage1_risk_bin_score"].values.astype(float)
    else:
        rare = _stage1_col(out, "rare_element_ratio")
        mat_value = _stage1_col(out, "material_value_score")
        entropy = _stage1_col(out, "material_cluster_entropy")
        target_std = _stage1_col(out, "target_std")
        log_size = np.log1p(_stage1_col(out, "sample_size", 1.0))
        struct_raw = _stage1_col(out, "stage1_structure_anchor")
        raw = (
            0.30 * zscore(entropy)
            + 0.25 * zscore(rare + 0.50 * mat_value)
            + 0.20 * zscore(target_std)
            + 0.15 * zscore(log_size)
            + 0.10 * zscore(struct_raw)
        )
        risk_for_anchor = _stage1_col(out, "risk_score")

    score = minmax(raw)
    anchor_score = minmax(0.55 * under + 0.35 * score - 0.10 * risk_for_anchor)
    score_cols = pd.DataFrame({
        "stage1_profile_score_raw": raw,
        "stage1_profile_score": score,
        "stage1_anchor_score": anchor_score,
    }, index=out.index)
    out = out.drop(columns=[c for c in score_cols.columns if c in out.columns], errors="ignore")
    return pd.concat([out, score_cols], axis=1).copy()

def _stage1_quantile_groups(df: pd.DataFrame, col: str, source_prefix: str, n_bins: int = 4) -> List[Tuple[str, List[int]]]:
    if col not in df.columns or len(df) == 0:
        return []
    vals = df[col].values.astype(float)
    if np.nanstd(vals) < 1e-12:
        return [(f"{source_prefix}_all", df["client_id"].astype(int).tolist())]
    qs = np.unique(np.nanquantile(vals, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
    bins = np.digitize(vals, qs, right=True)
    groups: List[Tuple[str, List[int]]] = []
    for b in sorted(np.unique(bins).tolist()):
        ids = df.loc[bins == b, "client_id"].astype(int).tolist()
        if ids:
            groups.append((f"{source_prefix}_bin{int(b)}", ids))
    return groups



def build_stage1_notarget_stratified_random_pool(
    profiles: pd.DataFrame,
    cfg: ExperimentConfig,
    round_idx: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Profile-Stratified Random candidate pool using only no-target profile bins.

    This is a deliberately simple baseline for MatDPCP-NT:
      - uses only size / rare / entropy / structure profile bins;
      - does not use utility score, anchor score, risk proxy, loss instability,
        update norm, historical gain, exact target statistics, or stressed labels;
      - builds an M-client candidate pool by round-wise dimension cycling and
        random selection inside the least-covered bin of the scheduled dimension;
      - applies the same stochastic readout as MatDPCP-NT outside this function.

    The implementation still preserves original audit columns such as risk_score
    and local_loss in the returned dataframe so evaluation summaries can compare
    selected risk/loss exposure. These columns are not consumed by the baseline.
    """
    M = min(int(cfg.M), len(profiles))
    if M <= 0:
        out = profiles.iloc[[]].copy()
        out["source_pool"] = "profile_stratified_random_empty"
        out["pool_variant"] = "profile_stratified_random_no_target"
        out["stage1_privacy_mode"] = "no_target"
        out["stage1_sensitive_fields_masked"] = True
        out["stage1_target_features_removed"] = True
        out["stage1_uses_target_features"] = False
        out["stage1_uses_lightweight_risk_history"] = False
        out["matdpcp_metadata_mode"] = "profile_stratified_no_target_bins_no_utility_no_risk"
        return out

    # Use the existing no-target view only to obtain the same no-target bins as
    # MatDPCP-NT. Restore dynamic/evaluation columns afterward so that this
    # baseline does not consume risk/loss but the logs can still analyze them.
    work = make_stage1_privacy_view(profiles, "no_target").copy()
    for col in [
        "risk_score", "local_loss", "loss_std", "update_norm", "update_cosine",
        "historical_gain", "selection_freq", "under_selected_score",
        "reliability_score", "high_potential_score", "is_stressed",
        "stress_type", "actual_missing_rate", "lattice_missing_sample_ratio",
        "actual_feature_noise_std", "actual_target_noise_std", "target_bias",
    ]:
        if col in profiles.columns:
            mapper = profiles.set_index("client_id")[col]
            work[col] = work["client_id"].map(mapper)

    # Only no-target profile dimensions are allowed for this baseline.
    raw_bin_specs = [
        ("size", "stage1_size_bin"),
        ("rare", "stage1_rare_bin"),
        ("entropy", "stage1_entropy_bin"),
        ("structure", "stage1_structure_bin"),
    ]
    skipped_bin_dims: List[Dict[str, Any]] = []
    active_bin_specs: List[Tuple[str, str]] = []
    for label, bcol in raw_bin_specs:
        if bcol not in work.columns:
            skipped_bin_dims.append({
                "label": str(label),
                "column": str(bcol),
                "reason": "missing_column",
                "active_bins": "",
            })
            continue
        vals = pd.to_numeric(work[bcol], errors="coerce").fillna(0).astype(int).to_numpy()
        active_bins = sorted(np.unique(vals).astype(int).tolist())
        if len(active_bins) < 2:
            skipped_bin_dims.append({
                "label": str(label),
                "column": str(bcol),
                "reason": "fewer_than_two_active_bins",
                "active_bins": "|".join(map(str, active_bins)),
            })
            continue
        active_bin_specs.append((label, bcol))

    active_dim_names = [label for label, _ in active_bin_specs]
    skipped_dim_names = [x["label"] for x in skipped_bin_dims]
    selected: List[int] = []
    used: set[int] = set()
    source_map: Dict[int, str] = {}
    order_map: Dict[int, int] = {}
    meta_map: Dict[int, Dict[str, Any]] = {}

    cid_to_row_idx = {int(cid): i for i, cid in enumerate(work["client_id"].astype(int).tolist())}

    def _add(cid: int, source: str, meta: Optional[Dict[str, Any]] = None) -> bool:
        cid = int(cid)
        if cid in used or len(selected) >= M:
            return False
        used.add(cid)
        selected.append(cid)
        source_map[cid] = source
        order_map[cid] = len(selected) - 1
        base = {
            "stage1_coverage_mode": "profile_stratified_random",
            "stage1_coverage_policy": "profile_stratified_random",
            "stage1_dimension_schedule": "roundwise_random_dimension_cycle",
            "stage1_dimension_order": "",
            "stage1_bin_choice_rule": "least_covered_bin_within_scheduled_dimension_random_client",
            "stage1_deficit_dimension": "none",
            "stage1_deficit_bin": -1,
            "stage1_deficit_before": 0.0,
            "stage1_bin_count_before": 0,
            "stage1_bin_quota": 0.0,
            "stage1_coverage_gain": 0.0,
        }
        if meta:
            base.update(meta)
        meta_map[cid] = base
        return True

    def selected_bin_count(bcol: str, b: int) -> int:
        if not selected:
            return 0
        rows = [cid_to_row_idx[int(cid)] for cid in selected if int(cid) in cid_to_row_idx]
        if not rows:
            return 0
        vals = work.iloc[rows][bcol].astype(int).values
        return int(np.sum(vals == int(b)))

    # Round-wise randomized dimension order avoids fixed priority, while keeping
    # the baseline simple and non-adaptive.
    dim_order = list(range(len(active_bin_specs)))
    if dim_order:
        rng.shuffle(dim_order)
    dim_order_label = "|".join([active_bin_specs[i][0] for i in dim_order]) if dim_order else ""

    slot_idx = 0
    while len(selected) < M and active_bin_specs:
        choice: Optional[Tuple[str, str, int, int, float]] = None
        tried = 0
        while tried < len(active_bin_specs) and choice is None:
            dim_i = dim_order[(slot_idx + tried) % len(dim_order)] if dim_order else tried
            label, bcol = active_bin_specs[dim_i]
            bins = sorted(work[bcol].dropna().astype(int).unique().tolist())
            candidates_info: List[Tuple[int, int, List[int], float]] = []
            quota = float(M) / float(max(1, len(bins)))
            for b in bins:
                mask = work[bcol].astype(int).values == int(b)
                candidate_ids = work.loc[mask, "client_id"].astype(int).tolist()
                candidate_ids = [cid for cid in candidate_ids if cid not in used]
                if not candidate_ids:
                    continue
                cnt = selected_bin_count(bcol, int(b))
                candidates_info.append((int(cnt), int(b), candidate_ids, quota))
            if candidates_info:
                min_cnt = min(x[0] for x in candidates_info)
                tied = [x for x in candidates_info if x[0] == min_cnt]
                # Randomly choose among equally least-covered bins.
                cnt_before, b, candidate_ids, quota = tied[int(rng.integers(0, len(tied)))]
                choice = (label, bcol, int(b), int(cnt_before), float(quota))
            tried += 1
        if choice is None:
            break
        label, bcol, b, cnt_before, quota = choice
        mask = work[bcol].astype(int).values == int(b)
        candidate_ids = work.loc[mask, "client_id"].astype(int).tolist()
        candidate_ids = [cid for cid in candidate_ids if cid not in used]
        if not candidate_ids:
            break
        cid = int(candidate_ids[int(rng.integers(0, len(candidate_ids)))])
        _add(cid, f"profile_stratified_{label}_bin{int(b)}", {
            "stage1_dimension_order": dim_order_label,
            "stage1_deficit_dimension": str(label),
            "stage1_deficit_bin": int(b),
            "stage1_deficit_before": float(max(0.0, quota - float(cnt_before))),
            "stage1_bin_count_before": int(cnt_before),
            "stage1_bin_quota": float(quota),
            "stage1_coverage_gain": float(max(0.0, quota - float(cnt_before)) / max(quota, 1e-12)),
        })
        slot_idx += 1

    # If all active profile bins are exhausted, fill randomly from unused clients.
    all_ids = work["client_id"].astype(int).tolist()
    while len(selected) < M:
        remaining = [cid for cid in all_ids if cid not in used]
        if not remaining:
            break
        cid = int(remaining[int(rng.integers(0, len(remaining)))])
        _add(cid, "profile_stratified_fill_random", {
            "stage1_coverage_mode": "profile_stratified_random_fill",
            "stage1_bin_choice_rule": "random_unused_client_after_profile_bins_exhausted",
        })

    pool = work[work["client_id"].astype(int).isin(selected)].copy()
    pool["source_pool"] = pool["client_id"].astype(int).map(source_map)
    pool["stage1_slot_source"] = pool["source_pool"]
    pool["stage1_slot_order"] = pool["client_id"].astype(int).map(order_map).astype(int)
    pool["stage1_utility_fraction"] = 0.0
    pool["stage1_utility_count"] = 0
    pool["stage1_anchor_count"] = int(len(pool))
    pool["stage1_pool_size"] = int(M)
    pool["stage1_privacy_mode"] = "no_target"
    pool["stage1_sensitive_fields_masked"] = True
    pool["stage1_target_features_removed"] = True
    pool["stage1_coverage_policy"] = "profile_stratified_random"
    pool["stage1_dimension_schedule"] = "roundwise_random_dimension_cycle"
    pool["stage1_dimension_order"] = dim_order_label
    pool["stage1_bin_choice_rule"] = "least_covered_bin_within_scheduled_dimension_random_client"
    pool["stage1_active_bin_dimensions"] = "|".join(active_dim_names)
    pool["stage1_num_active_bin_dimensions"] = int(len(active_dim_names))
    pool["stage1_skipped_bin_dimensions"] = "|".join(skipped_dim_names)
    pool["stage1_uses_target_features"] = False
    pool["stage1_uses_lightweight_risk_history"] = False
    pool["matdpcp_metadata_mode"] = "profile_stratified_no_target_bins_no_utility_no_risk"
    pool["pool_variant"] = "profile_stratified_random_no_target"

    # These are audit placeholders only; the baseline does not score by them.
    pool["stage1_profile_score"] = np.nan
    pool["stage1_anchor_score"] = np.nan
    pool["stage1_pool_score"] = np.nan
    pool["combined_score"] = np.nan
    if "full_combined_score" not in pool.columns:
        pool["full_combined_score"] = np.nan

    meta_df = pd.DataFrame([{"client_id": cid, **vals} for cid, vals in meta_map.items()])
    if not meta_df.empty:
        pool = pool.merge(meta_df, on="client_id", how="left")
    for col, default in [
        ("stage1_coverage_mode", "profile_stratified_random"),
        ("stage1_coverage_policy", "profile_stratified_random"),
        ("stage1_dimension_schedule", "roundwise_random_dimension_cycle"),
        ("stage1_dimension_order", dim_order_label),
        ("stage1_bin_choice_rule", "least_covered_bin_within_scheduled_dimension_random_client"),
        ("stage1_deficit_dimension", "none"),
        ("stage1_deficit_bin", -1),
        ("stage1_deficit_before", 0.0),
        ("stage1_bin_count_before", 0),
        ("stage1_bin_quota", 0.0),
        ("stage1_coverage_gain", 0.0),
    ]:
        if col not in pool.columns:
            pool[col] = default
        else:
            pool[col] = pool[col].fillna(default)

    pool = pool.sort_values("stage1_slot_order", ascending=True).reset_index(drop=True)
    return pool


def _stage1_notarget_active_bin_metadata(work: pd.DataFrame) -> Tuple[str, int, str]:
    raw_bin_specs = [
        ("size", "stage1_size_bin"),
        ("rare", "stage1_rare_bin"),
        ("entropy", "stage1_entropy_bin"),
        ("structure", "stage1_structure_bin"),
    ]
    active_dim_names: List[str] = []
    skipped_dim_names: List[str] = []
    for label, bcol in raw_bin_specs:
        if bcol not in work.columns:
            skipped_dim_names.append(str(label))
            continue
        vals = pd.to_numeric(work[bcol], errors="coerce").fillna(0).astype(int).to_numpy()
        if len(sorted(np.unique(vals).astype(int).tolist())) < 2:
            skipped_dim_names.append(str(label))
        else:
            active_dim_names.append(str(label))
    return "|".join(active_dim_names), int(len(active_dim_names)), "|".join(skipped_dim_names)



def build_notarget_profile_vector_for_external_pool(profiles: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Return no-target material-profile vectors for external pool baselines.

    The vector intentionally uses the same deployment-safe dimensions available to
    MatDPCP-NT: coarse size, rare-element, entropy, and structure bins.  It does
    not use exact target/property statistics, stressed labels, stress type, or
    test-set information.
    """
    work = make_stage1_privacy_view(profiles, mode="no_target").copy()
    feature_cols = [
        "stage1_size_bin_score",
        "stage1_rare_bin_score",
        "stage1_entropy_bin_score",
        "stage1_structure_bin_score",
    ]
    for col in feature_cols:
        if col not in work.columns:
            work[col] = 0.0
    V = work[feature_cols].to_numpy(dtype=float)
    V = np.nan_to_num(V, nan=0.0, posinf=0.0, neginf=0.0)
    # Each column is already in [0, 1] after bin scoring, but min-max again to
    # keep the implementation robust if future profile views change.
    if V.size:
        V = np.column_stack([minmax(V[:, j]) for j in range(V.shape[1])])
    return work, V.astype(float), feature_cols


def _external_pool_attach_common(
    pool: pd.DataFrame,
    source_pool: str,
    pool_variant: str,
    readout_type: str,
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    """Attach audit columns expected by candidate_pool.csv for external pools."""
    pool = pool.copy().reset_index(drop=True)
    pool["source_pool"] = source_pool
    pool["pool_variant"] = pool_variant
    pool["stage1_readout_type"] = readout_type
    pool["stage1_privacy_mode"] = "no_target"
    pool["stage1_sensitive_fields_masked"] = True
    pool["stage1_target_features_removed"] = True
    pool["stage1_uses_target_features"] = False
    pool["stage1_uses_lightweight_risk_history"] = False
    pool["matdpcp_metadata_mode"] = "external_no_target_profile_pool_baseline"
    pool["stage1_active_bin_dimensions"] = "size|rare|entropy|structure"
    pool["stage1_num_active_bin_dimensions"] = 4
    pool["stage1_skipped_bin_dimensions"] = ""
    pool["stage1_coverage_policy"] = pool_variant
    pool["stage1_dimension_schedule"] = "external_pool_constructor"
    pool["stage1_bin_choice_rule"] = pool_variant
    pool["stage1_static_pool_round"] = np.nan
    pool["stage1_static_pool_reused"] = False
    pool["stage1_slot_source"] = source_pool
    pool["stage1_slot_order"] = np.arange(len(pool), dtype=int)
    pool["stage1_utility_fraction"] = np.nan
    pool["stage1_utility_count"] = np.nan
    pool["stage1_anchor_count"] = np.nan
    pool["stage1_pool_size"] = int(len(pool))
    pool["external_pool_feature_cols"] = "|".join([str(c) for c in feature_cols])
    if "combined_score" not in pool.columns:
        pool["combined_score"] = 0.0
    if "full_combined_score" not in pool.columns:
        pool["full_combined_score"] = pool["combined_score"].values.astype(float)
    if "stage1_pool_score" not in pool.columns:
        pool["stage1_pool_score"] = pool["combined_score"].values.astype(float)
    return pool


def build_profile_facility_location_pool(
    profiles: pd.DataFrame,
    cfg: ExperimentConfig,
    round_idx: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Facility-location/submodular-inspired no-target profile candidate pool.

    This is not a reproduction of SUBTRUNC/UNIONFL.  It is an external
    representative-subset baseline that greedily maximizes
        F(P) = sum_i max_{j in P} exp(-||v_i - v_j||^2 / tau)
    in the no-target material-profile space, then uses stochastic readout.
    """
    M = min(int(cfg.M), len(profiles))
    work, V, feature_cols = build_notarget_profile_vector_for_external_pool(profiles)
    if M <= 0 or len(work) == 0:
        return _external_pool_attach_common(
            work.iloc[[]].copy(),
            "external_profile_flpool_empty",
            "profile_facility_location_no_target",
            "random_k_in_profile_flpool",
            feature_cols,
        )
    N = len(work)
    diff = V[:, None, :] - V[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    off_diag = dist2[~np.eye(N, dtype=bool)] if N > 1 else np.array([], dtype=float)
    positive = off_diag[np.isfinite(off_diag) & (off_diag > 1e-12)]
    tau = float(np.median(positive)) if len(positive) else 1.0
    tau = max(tau, 1e-12)
    sim = np.exp(-dist2 / tau)

    selected_pos: List[int] = []
    selected_set: set[int] = set()
    coverage = np.zeros(N, dtype=float)
    marginal_by_pos: Dict[int, float] = {}
    for _ in range(M):
        best_pos = None
        best_gain = -np.inf
        for pos in range(N):
            if pos in selected_set:
                continue
            new_cov = np.maximum(coverage, sim[:, pos])
            gain = float(np.sum(new_cov - coverage))
            # Deterministic tie-breaking keeps the baseline reproducible.
            tie_key = -int(work.iloc[pos]["client_id"])
            if (gain > best_gain + 1e-12) or (
                abs(gain - best_gain) <= 1e-12 and best_pos is not None and tie_key > -int(work.iloc[best_pos]["client_id"])
            ) or best_pos is None:
                best_gain = gain
                best_pos = pos
        if best_pos is None:
            break
        selected_set.add(int(best_pos))
        selected_pos.append(int(best_pos))
        coverage = np.maximum(coverage, sim[:, best_pos])
        marginal_by_pos[int(best_pos)] = float(best_gain)

    pool = work.iloc[selected_pos].copy().reset_index(drop=True)
    pool["external_fl_tau"] = tau
    pool["external_fl_marginal_gain"] = [marginal_by_pos.get(int(pos), 0.0) for pos in selected_pos]
    pool["external_fl_order"] = np.arange(len(pool), dtype=int)
    pool["external_fl_objective"] = float(np.sum(coverage))
    pool["combined_score"] = minmax(pool["external_fl_marginal_gain"].values.astype(float)) if len(pool) else []
    pool["stage1_pool_score"] = pool["combined_score"]
    pool["stage1_coverage_gain"] = pool["external_fl_marginal_gain"].values.astype(float)
    pool["stage1_coverage_mode"] = "facility_location_representative_subset"
    pool["stage1_deficit_dimension"] = "facility_location"
    return _external_pool_attach_common(
        pool,
        "external_profile_flpool",
        "profile_facility_location_no_target",
        "random_k_in_profile_flpool",
        feature_cols,
    )


def build_profile_clustered_pool(
    profiles: pd.DataFrame,
    cfg: ExperimentConfig,
    round_idx: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Profile-clustered no-target representative candidate pool.

    Clients are clustered in the no-target material-profile space.  The pool is
    filled by round-wise rotating through clusters and selecting representatives
    close to each centroid.  Stochastic readout is applied after pool construction.
    This is a cluster-aware candidate-pool baseline, not a reproduction of FedLECC.
    """
    M = min(int(cfg.M), len(profiles))
    work, V, feature_cols = build_notarget_profile_vector_for_external_pool(profiles)
    if M <= 0 or len(work) == 0:
        return _external_pool_attach_common(
            work.iloc[[]].copy(),
            "external_profile_clusteredpool_empty",
            "profile_clustered_no_target",
            "random_k_in_profile_clusteredpool",
            feature_cols,
        )
    N = len(work)
    unique_rows = np.unique(np.round(V, decimals=10), axis=0)
    G = max(1, min(M, N, len(unique_rows)))
    if G <= 1:
        labels = np.zeros(N, dtype=int)
        centers = np.asarray([np.mean(V, axis=0)])
    else:
        km = KMeans(n_clusters=G, random_state=0, n_init=10)
        labels = km.fit_predict(V).astype(int)
        centers = km.cluster_centers_
    dist_to_centroid = np.linalg.norm(V - centers[labels], axis=1)

    cluster_to_positions: Dict[int, List[int]] = {}
    for pos, lab in enumerate(labels.tolist()):
        cluster_to_positions.setdefault(int(lab), []).append(int(pos))
    for lab in list(cluster_to_positions.keys()):
        cluster_to_positions[lab] = sorted(
            cluster_to_positions[lab],
            key=lambda p: (float(dist_to_centroid[p]), int(work.iloc[p]["client_id"])),
        )

    selected_pos: List[int] = []
    used: set[int] = set()
    cluster_order = sorted(cluster_to_positions.keys())
    if cluster_order:
        offset = (int(round_idx) - 1) % len(cluster_order)
        cluster_order = cluster_order[offset:] + cluster_order[:offset]

    cycle = 0
    while len(selected_pos) < M and len(used) < N:
        progressed = False
        for lab in cluster_order:
            members = cluster_to_positions.get(int(lab), [])
            available = [p for p in members if p not in used]
            if not available:
                continue
            # Rotate within the cluster to avoid a completely static representative pool.
            pick_idx = (int(round_idx) + cycle - 1) % len(available)
            pos = int(available[pick_idx])
            used.add(pos)
            selected_pos.append(pos)
            progressed = True
            if len(selected_pos) >= M:
                break
        cycle += 1
        if not progressed:
            break
    if len(selected_pos) < M:
        remaining = [p for p in range(N) if p not in used]
        remaining = sorted(remaining, key=lambda p: (float(dist_to_centroid[p]), int(work.iloc[p]["client_id"])))
        selected_pos.extend(remaining[: max(0, M - len(selected_pos))])

    pool = work.iloc[selected_pos].copy().reset_index(drop=True)
    pos_to_label = {int(p): int(labels[p]) for p in selected_pos}
    pos_to_dist = {int(p): float(dist_to_centroid[p]) for p in selected_pos}
    pool["external_cluster_id"] = [pos_to_label[int(p)] for p in selected_pos]
    pool["external_cluster_distance"] = [pos_to_dist[int(p)] for p in selected_pos]
    pool["external_cluster_count"] = int(G)
    pool["combined_score"] = minmax(-pool["external_cluster_distance"].values.astype(float)) if len(pool) else []
    pool["stage1_pool_score"] = pool["combined_score"]
    pool["stage1_coverage_gain"] = 0.0
    pool["stage1_coverage_mode"] = "profile_cluster_representative_subset"
    pool["stage1_deficit_dimension"] = "profile_cluster"
    return _external_pool_attach_common(
        pool,
        "external_profile_clusteredpool",
        "profile_clustered_no_target",
        "random_k_in_profile_clusteredpool",
        feature_cols,
    )


def build_oort_pool_stoch(
    profiles: pd.DataFrame,
    cfg: ExperimentConfig,
    round_idx: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Top-M loss/utility candidate pool with stochastic readout.

    This isolates whether simply using Oort-style utility to form a candidate
    pool, instead of directly selecting final K clients, can replace MatDPCP.
    """
    M = min(int(cfg.M), len(profiles))
    work = profiles.copy()
    if M <= 0 or len(work) == 0:
        return work.iloc[[]].copy()
    oort_score = work["local_loss"].values.astype(float) * np.sqrt(np.maximum(1.0, work["sample_size"].values.astype(float)))
    oort_score = oort_score / (1.0 + work["selection_freq"].values.astype(float))
    work["oort_like_score"] = np.nan_to_num(oort_score, nan=0.0, posinf=0.0, neginf=0.0)
    pool = work.sort_values("oort_like_score", ascending=False).head(M).copy().reset_index(drop=True)
    pool["combined_score"] = minmax(pool["oort_like_score"].values.astype(float))
    pool["stage1_pool_score"] = pool["combined_score"]
    pool["source_pool"] = "external_oort_topm_pool"
    pool["pool_variant"] = "oort_loss_utility_topm_stochastic_readout"
    pool["stage1_readout_type"] = "random_k_in_oort_topm_pool"
    pool["stage1_privacy_mode"] = "loss_utility_history"
    pool["stage1_sensitive_fields_masked"] = False
    pool["stage1_target_features_removed"] = False
    pool["stage1_uses_target_features"] = False
    pool["stage1_uses_lightweight_risk_history"] = False
    pool["matdpcp_metadata_mode"] = "external_loss_utility_pool_baseline"
    pool["stage1_active_bin_dimensions"] = "none"
    pool["stage1_num_active_bin_dimensions"] = 0
    pool["stage1_skipped_bin_dimensions"] = ""
    pool["stage1_coverage_policy"] = "oort_topm_loss_utility"
    pool["stage1_dimension_schedule"] = "external_pool_constructor"
    pool["stage1_bin_choice_rule"] = "top_m_oort_like_score"
    pool["stage1_static_pool_round"] = np.nan
    pool["stage1_static_pool_reused"] = False
    pool["stage1_slot_source"] = "oort_topm_pool"
    pool["stage1_slot_order"] = np.arange(len(pool), dtype=int)
    pool["stage1_utility_fraction"] = 1.0
    pool["stage1_utility_count"] = int(len(pool))
    pool["stage1_anchor_count"] = 0
    pool["stage1_pool_size"] = int(len(pool))
    pool["stage1_coverage_mode"] = "loss_utility_topm_pool"
    pool["stage1_deficit_dimension"] = "none"
    pool["stage1_coverage_gain"] = 0.0
    return pool


def build_stage1_notarget_utility_only_pool(
    profiles: pd.DataFrame,
    cfg: ExperimentConfig,
    round_idx: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Utility-only ablation for MatDPCP-NT.

    Builds an M-client candidate pool only by no-target utility/profile-history score,
    without deficit-aware profile-bin completion.  It keeps the same stochastic
    readout outside this function.  No stressed-client labels or exact target
    statistics are consumed.
    """
    M = min(int(cfg.M), len(profiles))
    work = compute_stage1_profile_cover_scores(profiles, privacy_mode="no_target").copy()
    if M <= 0 or len(work) == 0:
        return work.iloc[[]].copy()

    # Keep lightweight risk/history treatment close to MatDPCP-NT while removing
    # coverage completion: anchor_score already combines under-selection, no-target
    # profile score, and the lightweight risk proxy under the current code contract.
    work["stage1_utility_only_score"] = minmax(
        0.70 * work["stage1_profile_score"].values.astype(float)
        + 0.30 * work["stage1_anchor_score"].values.astype(float)
    )
    pool = work.sort_values("stage1_utility_only_score", ascending=False).head(M).copy()
    pool = pool.reset_index(drop=True)
    pool["source_pool"] = "stage1_notarget_utility_only"
    pool["stage1_slot_source"] = "utility_only"
    pool["stage1_slot_order"] = np.arange(len(pool), dtype=int)
    pool["stage1_utility_fraction"] = 1.0
    pool["stage1_utility_count"] = int(len(pool))
    pool["stage1_anchor_count"] = 0
    pool["stage1_pool_size"] = int(M)
    pool["stage1_privacy_mode"] = "no_target"
    pool["stage1_sensitive_fields_masked"] = True
    pool["stage1_target_features_removed"] = True
    pool["stage1_coverage_policy"] = "utility_only_no_coverage"
    pool["stage1_dimension_schedule"] = "none"
    pool["stage1_dimension_order"] = ""
    pool["stage1_bin_choice_rule"] = "top_m_no_target_utility_only_score"
    active, n_active, skipped = _stage1_notarget_active_bin_metadata(work)
    pool["stage1_active_bin_dimensions"] = active
    pool["stage1_num_active_bin_dimensions"] = int(n_active)
    pool["stage1_skipped_bin_dimensions"] = skipped
    pool["stage1_uses_target_features"] = False
    pool["stage1_uses_lightweight_risk_history"] = True
    pool["matdpcp_metadata_mode"] = "utility_only_no_target_profile_plus_lightweight_risk_history"
    pool["pool_variant"] = "utility_only_no_target_no_coverage"
    pool["stage1_coverage_mode"] = "utility_only"
    pool["stage1_deficit_dimension"] = "none"
    pool["stage1_deficit_bin"] = -1
    pool["stage1_deficit_before"] = 0.0
    pool["stage1_bin_count_before"] = 0
    pool["stage1_bin_quota"] = 0.0
    pool["stage1_coverage_gain"] = 0.0
    pool["stage1_pool_score"] = pool["stage1_utility_only_score"].values.astype(float)
    pool["combined_score"] = pool["stage1_pool_score"]
    if "full_combined_score" not in pool.columns:
        pool["full_combined_score"] = pool["stage1_pool_score"]
    return pool


def build_stage1_notarget_coverage_only_pool(
    profiles: pd.DataFrame,
    cfg: ExperimentConfig,
    round_idx: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Coverage-only ablation: M slots are filled by coverage completion.

    No high-utility backbone is inserted before coverage filling.  The coverage
    completion rule and anchor score otherwise follow MatDPCP-NT, so this isolates
    the contribution of utility-preserving slots.
    """
    pool = build_stage1_profile7_cover8_pool(
        profiles=profiles,
        cfg=cfg,
        round_idx=round_idx,
        rng=rng,
        utility_fraction=0.0,
        privacy_mode="no_target",
        coverage_policy="global_deficit",
        risk_free=False,
        force_utility_count=0,
    )
    pool["source_pool"] = pool["source_pool"].astype(str).str.replace("stage1_profile_utility", "coverage_only_unexpected_utility", regex=False)
    pool["pool_variant"] = "coverage_only_no_target_deficit_completion"
    pool["stage1_coverage_policy"] = "coverage_only_global_deficit"
    pool["stage1_utility_fraction"] = 0.0
    pool["stage1_utility_count"] = 0
    pool["stage1_anchor_count"] = int(len(pool))
    pool["stage1_readout_type"] = "random_k_in_coverage_only_no_target_pool"
    return pool


def build_stage1_notarget_norisk_pool(
    profiles: pd.DataFrame,
    cfg: ExperimentConfig,
    round_idx: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Risk-free MatDPCP-NT: same utility/coverage split without risk terms.

    Keeps no-target profile dimensions, utility-preserving slots, coverage-completion
    slots, under-selection history, and stochastic readout, but removes risk proxy
    use from anchor scoring and coverage dimensions.
    """
    pool = build_stage1_profile7_cover8_pool(
        profiles=profiles,
        cfg=cfg,
        round_idx=round_idx,
        rng=rng,
        utility_fraction=cfg.stage1_utility_fraction,
        privacy_mode="no_target",
        coverage_policy="global_deficit",
        risk_free=True,
    )
    pool["pool_variant"] = "risk_free_matdpcp_nt_no_target"
    pool["stage1_coverage_policy"] = "global_deficit_norisk"
    pool["stage1_readout_type"] = "random_k_in_risk_free_matdpcp_nt_pool"
    return pool

def build_stage1_profile7_cover8_pool(
    profiles: pd.DataFrame,
    cfg: ExperimentConfig,
    round_idx: int,
    rng: np.random.Generator,
    utility_fraction: float = 0.45,
    privacy_mode: str = "full",
    coverage_policy: str = "global_deficit",
    risk_free: bool = False,
    force_utility_count: Optional[int] = None,
) -> pd.DataFrame:
    """Build M-client Stage-I pool with profile-utility slots + deficit-aware coverage filling.

    For M=15 and utility_fraction=cfg.stage1_utility_fraction, this gives 7 profile-utility clients and
    8 coverage-filling clients. The second part is not random. It first checks
    which low/mid/high profile bins are under-covered in the current pool, then
    fills the most deficient bin with the highest anchor-score unused client.

    Deficit-aware dimensions:
      - sample size: low / mid / high
      - target mean: low / mid / high
      - target std: low / mid / high
      - rare ratio: low / mid / high
      - entropy / material-cluster entropy: low / mid / high
      - structure anchor: low / mid / high

    The output keeps the old Stage-I audit columns and adds deficit-specific
    columns so candidate_pool.csv can explain why each coverage client was added.
    """
    M = min(int(cfg.M), len(profiles))
    if M <= 0:
        out = profiles.iloc[[]].copy()
        out["source_pool"] = "stage1_empty"
        out["stage1_privacy_mode"] = str(privacy_mode)
        out["stage1_sensitive_fields_masked"] = str(privacy_mode) != "full"
        out["stage1_target_features_removed"] = str(privacy_mode) == "no_target"
        out["stage1_active_bin_dimensions"] = ""
        out["stage1_num_active_bin_dimensions"] = 0
        out["stage1_skipped_bin_dimensions"] = ""
        out["stage1_uses_target_features"] = str(privacy_mode) != "no_target"
        out["stage1_uses_lightweight_risk_history"] = True
        out["matdpcp_metadata_mode"] = str(getattr(cfg, "matdpcp_metadata_mode", "coarse_non_target_profile_plus_lightweight_risk_history"))
        return out

    privacy_mode = str(privacy_mode or "full").strip().lower()
    coverage_policy = str(coverage_policy or "global_deficit").strip().lower()
    if coverage_policy not in {"global_deficit", "dimshuffle_minbin"}:
        raise ValueError(f"Unknown stage1 coverage_policy={coverage_policy}")
    df = compute_stage1_profile_cover_scores(profiles, privacy_mode=privacy_mode)
    if bool(risk_free):
        # Risk-free MatDPCP-NT keeps the no-target profile score and under-selection
        # history but removes all risk-related penalties from the anchor score.
        under_rf = _stage1_col(df, "under_selected_score")
        df["stage1_anchor_score"] = minmax(
            0.60 * under_rf + 0.40 * df["stage1_profile_score"].values.astype(float)
        )
        df["stage1_anchor_score_risk_free"] = True
    if force_utility_count is None:
        utility_count = int(round(M * float(utility_fraction)))
    else:
        utility_count = int(force_utility_count)
    utility_count = max(0, min(utility_count, M))

    selected: List[int] = []
    used: set[int] = set()
    source_map: Dict[int, str] = {}
    order_map: Dict[int, int] = {}
    deficit_meta: Dict[int, Dict[str, Any]] = {}

    def add(cid: int, source: str, meta: Optional[Dict[str, Any]] = None) -> bool:
        cid = int(cid)
        if cid in used or len(selected) >= M:
            return False
        used.add(cid)
        selected.append(cid)
        source_map[cid] = source
        order_map[cid] = len(selected) - 1
        m = {
            "stage1_coverage_mode": "utility" if source == "stage1_profile_utility" else "deficit_aware_profile_bins",
            "stage1_coverage_policy": str(coverage_policy),
            "stage1_dimension_schedule": "dimshuffle_minbin" if coverage_policy == "dimshuffle_minbin" else "global_deficit",
            "stage1_dimension_order": "",
            "stage1_bin_choice_rule": "min_count_within_random_dimension" if coverage_policy == "dimshuffle_minbin" else "max_global_deficit",
            "stage1_deficit_dimension": "utility" if source == "stage1_profile_utility" else "none",
            "stage1_deficit_bin": -1,
            "stage1_deficit_before": 0.0,
            "stage1_bin_count_before": 0,
            "stage1_bin_quota": 0.0,
            "stage1_coverage_gain": 0.0,
        }
        if meta:
            m.update(meta)
        deficit_meta[cid] = m
        return True

    # 45% profile-utility slots.
    for cid in df.sort_values("stage1_profile_score", ascending=False)["client_id"].astype(int).tolist():
        if len(selected) >= utility_count:
            break
        add(cid, "stage1_profile_utility")

    # ------------------------------------------------------------------
    # 55% deficit-aware coverage slots.
    # ------------------------------------------------------------------
    work = df.copy()
    struct_cols = [c for c in work.columns if c.startswith("structure_mean_") or c.startswith("structure_var_")]
    # Full mode can recompute the exact structure anchor. Privacy-light modes keep
    # the bin-derived structure surrogate created by make_stage1_privacy_view().
    if privacy_mode == "full" and struct_cols:
        work["stage1_structure_anchor"] = np.nanmean(np.abs(work[struct_cols].to_numpy(dtype=float)), axis=1)
    elif "stage1_structure_anchor" not in work.columns:
        work["stage1_structure_anchor"] = 0.0
    work["stage1_structure_anchor"] = np.nan_to_num(
        pd.to_numeric(work["stage1_structure_anchor"], errors="coerce").to_numpy(dtype=float),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    def _make_profile_bins(values: np.ndarray, n_bins: int = 3) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        values = np.nan_to_num(values, nan=float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0)
        if len(values) == 0 or float(np.nanstd(values)) < 1e-12:
            return np.zeros(len(values), dtype=int)
        # Quantile bins may collapse when values repeat. np.digitize then returns
        # effective low/mid/high-like bins from the remaining unique cut points.
        cuts = np.unique(np.nanquantile(values, np.linspace(0.0, 1.0, int(n_bins) + 1)[1:-1]))
        if len(cuts) == 0:
            return np.zeros(len(values), dtype=int)
        return np.digitize(values, cuts, right=True).astype(int)

    # Deficit dimensions are selected from the privacy-mode view.
    # full: current exact-profile logic; coarse_bin: bin-only target_std + non-target bins;
    # no_target: no target/property distribution dimensions.
    if privacy_mode == "coarse_bin":
        bin_specs = [
            ("size", "stage1_size_bin"),
            ("target_std", "stage1_target_std_bin"),
            ("rare", "stage1_rare_bin"),
            ("entropy", "stage1_entropy_bin"),
            ("structure", "stage1_structure_bin"),
        ]
        if not bool(risk_free):
            bin_specs.append(("risk", "stage1_risk_bin"))
    elif privacy_mode == "no_target":
        bin_specs = [
            ("size", "stage1_size_bin"),
            ("rare", "stage1_rare_bin"),
            ("entropy", "stage1_entropy_bin"),
            ("structure", "stage1_structure_bin"),
        ]
        if not bool(risk_free):
            bin_specs.append(("risk", "stage1_risk_bin"))
    else:
        bin_specs = [
            ("size", "stage1_size_bin"),
            ("target_mean", "stage1_target_mean_bin"),
            ("target_std", "stage1_target_std_bin"),
            ("rare", "stage1_rare_bin"),
            ("entropy", "stage1_entropy_bin"),
            ("structure", "stage1_structure_bin"),
        ]
    raw_bin_specs = [(label, bcol) for label, bcol in bin_specs if bcol in work.columns]
    skipped_bin_dims: List[Dict[str, Any]] = []
    active_bin_specs: List[Tuple[str, str]] = []
    for label, bcol in raw_bin_specs:
        vals = pd.to_numeric(work[bcol], errors="coerce").fillna(0).astype(int).to_numpy()
        active_bins = sorted(np.unique(vals).astype(int).tolist())
        # Skip non-informative dimensions.  Constant dimensions should not
        # participate in deficit, dimension-shuffle, coverage-gain, or quota.
        if len(active_bins) < 2:
            skipped_bin_dims.append({
                "label": str(label),
                "column": str(bcol),
                "reason": "fewer_than_two_active_bins",
                "active_bins": "|".join(map(str, active_bins)),
            })
            continue
        active_bin_specs.append((label, bcol))
    bin_specs = active_bin_specs
    active_dim_names = [label for label, _ in bin_specs]
    skipped_dim_names = [x["label"] for x in skipped_bin_dims]

    # Precompute bin values and target quotas. Quotas are defined for the final
    # M-client pool, so after the first 7 utility clients, the next 8 clients are
    # explicitly chosen to reduce current pool deficits.
    bin_values: Dict[str, List[int]] = {}
    bin_quota: Dict[Tuple[str, int], float] = {}
    for label, bcol in bin_specs:
        vals = sorted(work[bcol].dropna().astype(int).unique().tolist())
        if not vals:
            vals = [0]
        bin_values[label] = vals
        quota = float(M) / float(max(1, len(vals)))
        for b in vals:
            bin_quota[(label, int(b))] = quota

    cid_to_row_idx = {int(cid): i for i, cid in enumerate(work["client_id"].astype(int).tolist())}

    def selected_bin_count(label: str, bcol: str, b: int) -> int:
        if not selected:
            return 0
        rows = [cid_to_row_idx[int(cid)] for cid in selected if int(cid) in cid_to_row_idx]
        if not rows:
            return 0
        vals = work.iloc[rows][bcol].astype(int).values
        return int(np.sum(vals == int(b)))

    def candidate_coverage_gain(cid: int) -> float:
        """How much this client reduces deficits across all profile dimensions."""
        if int(cid) not in cid_to_row_idx:
            return 0.0
        row = work.iloc[cid_to_row_idx[int(cid)]]
        gain = 0.0
        for label, bcol in bin_specs:
            b = int(row[bcol])
            q = float(bin_quota.get((label, b), 1.0))
            c = selected_bin_count(label, bcol, b)
            # Positive gain when this bin is under-covered; tiny gain otherwise
            # favors bins with fewer current clients without forcing them.
            gain += max(0.0, q - float(c)) / max(q, 1e-12)
            if c >= q:
                gain += 0.02 / (1.0 + float(c))
        return float(gain)

    def choose_most_deficient_bin(slot_idx: int) -> Optional[Tuple[str, str, int, float, int, float]]:
        """Return (label, bcol, bin_id, deficit, count, quota)."""
        if not bin_specs:
            return None
        # Mild deterministic rotation avoids always resolving ties by the same
        # dimension, but the choice is still driven by measured coverage deficits.
        dim_order = list(range(len(bin_specs)))
        shift = int((round_idx + slot_idx) % max(1, len(dim_order)))
        dim_order = dim_order[shift:] + dim_order[:shift]
        dim_rank = {dim_i: rank for rank, dim_i in enumerate(dim_order)}

        best: Optional[Tuple[Tuple[float, float, float, float], str, str, int, float, int, float]] = None
        for dim_i, (label, bcol) in enumerate(bin_specs):
            for b in bin_values.get(label, [0]):
                # Must have at least one unused candidate in this bin.
                mask = (work[bcol].astype(int).values == int(b))
                candidate_ids = work.loc[mask, "client_id"].astype(int).tolist()
                candidate_ids = [cid for cid in candidate_ids if cid not in used]
                if not candidate_ids:
                    continue
                cnt = selected_bin_count(label, bcol, int(b))
                quota = float(bin_quota.get((label, int(b)), 1.0))
                deficit = quota - float(cnt)
                deficit_ratio = deficit / max(quota, 1e-12)
                # Sort by: largest relative deficit, largest absolute deficit,
                # smallest current count, then rotated dimension priority.
                key = (float(deficit_ratio), float(deficit), float(-cnt), float(-dim_rank.get(dim_i, dim_i)))
                if best is None or key > best[0]:
                    best = (key, label, bcol, int(b), float(deficit), int(cnt), quota)
        if best is None:
            return None
        _, label, bcol, b, deficit, cnt, quota = best
        return label, bcol, b, deficit, cnt, quota

    def make_round_dimension_order() -> List[int]:
        dim_order = list(range(len(bin_specs)))
        if dim_order:
            rng.shuffle(dim_order)
        return dim_order

    def choose_minbin_within_dimension(dim_i: int) -> Optional[Tuple[str, str, int, float, int, float]]:
        """Return (label, bcol, bin_id, deficit, count, quota) within one dimension.

        Unlike global_deficit, this does not compare deficits across dimensions.
        It only finds the least-covered bin inside the scheduled dimension.
        """
        if dim_i < 0 or dim_i >= len(bin_specs):
            return None
        label, bcol = bin_specs[dim_i]
        candidates_info: List[Tuple[int, float, int, float, int, float]] = []
        for b in bin_values.get(label, [0]):
            mask = (work[bcol].astype(int).values == int(b))
            candidate_ids = work.loc[mask, "client_id"].astype(int).tolist()
            candidate_ids = [cid for cid in candidate_ids if cid not in used]
            if not candidate_ids:
                continue
            cnt = selected_bin_count(label, bcol, int(b))
            quota = float(bin_quota.get((label, int(b)), 1.0))
            deficit = quota - float(cnt)
            candidates_info.append((int(cnt), float(-deficit), int(b), float(deficit), int(cnt), float(quota)))
        if not candidates_info:
            return None
        min_count = min(x[0] for x in candidates_info)
        tied = [x for x in candidates_info if x[0] == min_count]
        max_deficit = max(x[3] for x in tied)
        tied = [x for x in tied if abs(x[3] - max_deficit) < 1e-12]
        chosen = tied[int(rng.integers(0, len(tied)))]
        _, _, b, deficit, cnt, quota = chosen
        return label, bcol, int(b), float(deficit), int(cnt), float(quota)

    dim_order: List[int] = make_round_dimension_order() if coverage_policy == "dimshuffle_minbin" else []
    dim_order_label = "|".join([bin_specs[i][0] for i in dim_order]) if dim_order else ""
    coverage_slot_idx = 0

    while len(selected) < M:
        if coverage_policy == "global_deficit":
            choice = choose_most_deficient_bin(slot_idx=len(selected))
        elif coverage_policy == "dimshuffle_minbin":
            choice = None
            if dim_order:
                tried = 0
                while tried < len(bin_specs):
                    dim_i = dim_order[(coverage_slot_idx + tried) % len(dim_order)]
                    choice = choose_minbin_within_dimension(dim_i)
                    if choice is not None:
                        break
                    tried += 1
        else:
            choice = None
        if choice is None:
            break
        label, bcol, b, deficit, cnt_before, quota = choice
        mask = (work[bcol].astype(int).values == int(b))
        candidates = work.loc[mask, "client_id"].astype(int).tolist()
        candidates = [cid for cid in candidates if cid not in used]
        if not candidates:
            break

        # Within the chosen bin, choose a good representative: primarily
        # anchor_score, with a small gain term for clients that also cover other
        # deficient bins. This keeps the ablation focused on dimension/bin choice.
        best_cid = None
        best_key = None
        for cid in candidates:
            row = work.iloc[cid_to_row_idx[int(cid)]]
            gain = candidate_coverage_gain(int(cid))
            key = (
                float(row.get("stage1_anchor_score", 0.0)) + 0.05 * gain,
                float(row.get("stage1_profile_score", 0.0)),
                float(-row.get("risk_score", 0.0)),
                float(-int(cid)),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_cid = int(cid)
        if best_cid is None:
            break
        meta = {
            "stage1_coverage_mode": "deficit_aware_profile_bins",
            "stage1_coverage_policy": str(coverage_policy),
            "stage1_dimension_schedule": "dimshuffle_minbin" if coverage_policy == "dimshuffle_minbin" else "global_deficit",
            "stage1_dimension_order": dim_order_label if coverage_policy == "dimshuffle_minbin" else "",
            "stage1_bin_choice_rule": "min_count_within_random_dimension" if coverage_policy == "dimshuffle_minbin" else "max_global_deficit",
            "stage1_deficit_dimension": str(label),
            "stage1_deficit_bin": int(b),
            "stage1_deficit_before": float(deficit),
            "stage1_bin_count_before": int(cnt_before),
            "stage1_bin_quota": float(quota),
            "stage1_coverage_gain": float(candidate_coverage_gain(best_cid)),
        }
        if add(best_cid, f"stage1_deficit_{label}_bin{int(b)}", meta=meta):
            coverage_slot_idx += 1

    # Fill with remaining profile score if coverage bins are exhausted.
    for cid in df.sort_values("stage1_profile_score", ascending=False)["client_id"].astype(int).tolist():
        if len(selected) >= M:
            break
        if cid in used:
            continue
        add(cid, "stage1_fill_profile", meta={
            "stage1_coverage_mode": "fill_profile_after_deficit",
            "stage1_deficit_dimension": "fill",
            "stage1_deficit_bin": -1,
            "stage1_deficit_before": 0.0,
            "stage1_bin_count_before": 0,
            "stage1_bin_quota": 0.0,
            "stage1_coverage_gain": 0.0,
        })

    pool = work[work["client_id"].astype(int).isin(selected)].copy()
    pool["source_pool"] = pool["client_id"].astype(int).map(source_map)
    pool["stage1_slot_source"] = pool["source_pool"]
    pool["stage1_slot_order"] = pool["client_id"].astype(int).map(order_map).astype(int)
    pool["stage1_utility_fraction"] = float(utility_fraction)
    pool["stage1_utility_count"] = int(utility_count)
    pool["stage1_anchor_count"] = int(max(0, M - utility_count))
    pool["stage1_pool_size"] = int(M)
    pool["stage1_privacy_mode"] = str(privacy_mode)
    pool["stage1_sensitive_fields_masked"] = bool(privacy_mode != "full")
    pool["stage1_target_features_removed"] = bool(privacy_mode == "no_target")
    pool["stage1_coverage_policy"] = str(coverage_policy)
    pool["stage1_dimension_schedule"] = "dimshuffle_minbin" if coverage_policy == "dimshuffle_minbin" else "global_deficit"
    pool["stage1_dimension_order"] = dim_order_label if coverage_policy == "dimshuffle_minbin" else ""
    pool["stage1_bin_choice_rule"] = "min_count_within_random_dimension" if coverage_policy == "dimshuffle_minbin" else "max_global_deficit"
    pool["stage1_active_bin_dimensions"] = "|".join(active_dim_names)
    pool["stage1_num_active_bin_dimensions"] = int(len(active_dim_names))
    pool["stage1_skipped_bin_dimensions"] = "|".join(skipped_dim_names)
    pool["stage1_uses_target_features"] = bool(privacy_mode != "no_target")
    pool["stage1_uses_lightweight_risk_history"] = bool(not risk_free)
    pool["matdpcp_metadata_mode"] = (
        "no_target_profile_plus_underselection_no_risk"
        if bool(risk_free) else
        str(getattr(cfg, "matdpcp_metadata_mode", "coarse_non_target_profile_plus_lightweight_risk_history"))
    )
    pool["pool_variant"] = f"profile7_cover8_deficit_aware_{privacy_mode}_{coverage_policy}" + ("_norisk" if bool(risk_free) else "")

    # Attach deficit-audit fields.
    meta_df = pd.DataFrame([
        {"client_id": cid, **vals} for cid, vals in deficit_meta.items()
    ])
    if not meta_df.empty:
        pool = pool.merge(meta_df, on="client_id", how="left")
    for col, default in [
        ("stage1_coverage_mode", "unknown"),
        ("stage1_coverage_policy", str(coverage_policy)),
        ("stage1_dimension_schedule", "dimshuffle_minbin" if coverage_policy == "dimshuffle_minbin" else "global_deficit"),
        ("stage1_dimension_order", dim_order_label if coverage_policy == "dimshuffle_minbin" else ""),
        ("stage1_bin_choice_rule", "min_count_within_random_dimension" if coverage_policy == "dimshuffle_minbin" else "max_global_deficit"),
        ("stage1_deficit_dimension", "none"),
        ("stage1_deficit_bin", -1),
        ("stage1_deficit_before", 0.0),
        ("stage1_bin_count_before", 0),
        ("stage1_bin_quota", 0.0),
        ("stage1_coverage_gain", 0.0),
    ]:
        if col not in pool.columns:
            pool[col] = default
        else:
            pool[col] = pool[col].fillna(default)

    # Use a coverage-aware score for deterministic fixed-topk consumption; it is
    # still deliberately expected to be a brittle deterministic ablation.
    pool["stage1_pool_score"] = minmax(
        0.65 * pool["stage1_profile_score"].values.astype(float)
        + 0.25 * pool["stage1_anchor_score"].values.astype(float)
        + 0.10 * pool["stage1_coverage_gain"].values.astype(float)
    )
    pool["combined_score"] = pool["stage1_pool_score"]
    if "full_combined_score" not in pool.columns:
        pool["full_combined_score"] = pool.get("combined_score", 0.0)
    pool = pool.sort_values("stage1_slot_order", ascending=True).reset_index(drop=True)
    return pool


class PPOAgent:
    def __init__(self, input_dim: int, cfg: PPOConfig, device: torch.device, name: str = "ppo"):
        self.input_dim = input_dim
        self.cfg = cfg
        self.device = device
        self.name = name
        h = cfg.hidden_dim
        self.actor = nn.Sequential(
            nn.Linear(input_dim, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1)
        ).to(device)
        self.critic = nn.Sequential(
            nn.Linear(input_dim, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1)
        ).to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.buffer: List[Dict[str, Any]] = []
        self.pending_indices: List[int] = []

    def _dist_value(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        prior_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.distributions.Categorical, torch.Tensor]:
        logits = self.actor(features).squeeze(-1)
        if prior_logits is not None:
            logits = logits + prior_logits.to(logits.device).float()
        logits = logits.masked_fill(~mask, -1e9)
        dist = torch.distributions.Categorical(logits=logits)
        if mask.any():
            mean_feat = features[mask].mean(dim=0)
        else:
            mean_feat = features.mean(dim=0)
        value = self.critic(mean_feat).squeeze(-1)
        return dist, value

    def act(
        self,
        features_np: np.ndarray,
        mask_np: np.ndarray,
        deterministic: bool = False,
        prior_logits_np: Optional[np.ndarray] = None,
    ) -> Tuple[int, float, float]:
        features = torch.from_numpy(features_np.astype(np.float32)).to(self.device)
        mask = torch.from_numpy(mask_np.astype(bool)).to(self.device)
        prior_logits = None
        if prior_logits_np is not None:
            prior_logits = torch.from_numpy(prior_logits_np.astype(np.float32)).to(self.device)
        with torch.no_grad():
            dist, value = self._dist_value(features, mask, prior_logits=prior_logits)
            if deterministic:
                masked_logits = dist.logits.detach().clone()
                action = int(torch.argmax(masked_logits).item())
            else:
                action = int(dist.sample().item())
            log_prob = float(dist.log_prob(torch.tensor(action, device=self.device)).detach().cpu().item())
            val = float(value.detach().cpu().item())
        self.buffer.append({
            "features": features_np.astype(np.float32),
            "mask": mask_np.astype(bool),
            "action": action,
            "old_log_prob": log_prob,
            "value": val,
            "reward": None,
            "prior_logits": None if prior_logits_np is None else prior_logits_np.astype(np.float32),
        })
        self.pending_indices.append(len(self.buffer) - 1)
        if len(self.buffer) > self.cfg.max_buffer_size:
            self.buffer = self.buffer[-self.cfg.max_buffer_size :]
            self.pending_indices = [i for i in self.pending_indices if i >= len(self.buffer) - self.cfg.max_buffer_size]
        return action, log_prob, val

    def assign_pending_reward(self, reward: float) -> None:
        for i in self.pending_indices:
            if 0 <= i < len(self.buffer):
                self.buffer[i]["reward"] = float(reward)
        self.pending_indices.clear()

    def update(self) -> Dict[str, float]:
        transitions = [tr for tr in self.buffer if tr["reward"] is not None]
        if len(transitions) == 0:
            return {"ppo_actor_loss": 0.0, "ppo_critic_loss": 0.0, "ppo_entropy": 0.0, "ppo_n": 0}

        rewards = np.asarray([tr["reward"] for tr in transitions], dtype=np.float32)
        if len(rewards) >= 2 and float(np.std(rewards)) > 1e-8:
            norm_rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        else:
            norm_rewards = rewards

        actor_losses, critic_losses, entropies = [], [], []
        for _ in range(self.cfg.update_epochs):
            order = np.random.permutation(len(transitions))
            for j in order:
                tr = transitions[int(j)]
                reward = float(norm_rewards[int(j)])
                features = torch.from_numpy(tr["features"]).to(self.device)
                mask = torch.from_numpy(tr["mask"].astype(bool)).to(self.device)
                action = torch.tensor(int(tr["action"]), dtype=torch.long, device=self.device)
                old_log_prob = torch.tensor(float(tr["old_log_prob"]), dtype=torch.float32, device=self.device)
                ret = torch.tensor(reward, dtype=torch.float32, device=self.device)

                prior_logits = None
                if tr.get("prior_logits") is not None:
                    prior_logits = torch.from_numpy(tr["prior_logits"].astype(np.float32)).to(self.device)
                dist, value = self._dist_value(features, mask, prior_logits=prior_logits)
                log_prob = dist.log_prob(action)
                entropy = dist.entropy()
                advantage = (ret - value).detach()
                ratio = torch.exp(log_prob - old_log_prob)
                surr1 = ratio * advantage
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * advantage
                actor_loss = -torch.min(surr1, surr2) - self.cfg.entropy_coef * entropy
                critic_loss = F.mse_loss(value, ret)
                loss = actor_loss + self.cfg.value_coef * critic_loss

                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0)
                self.actor_opt.step()
                self.critic_opt.step()

                actor_losses.append(float(actor_loss.detach().cpu().item()))
                critic_losses.append(float(critic_loss.detach().cpu().item()))
                entropies.append(float(entropy.detach().cpu().item()))

        # Keep recent transitions only, and drop consumed old rewards to avoid overweighting stale rounds.
        self.buffer = self.buffer[-self.cfg.max_buffer_size // 2 :]
        return {
            "ppo_actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "ppo_critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "ppo_entropy": float(np.mean(entropies)) if entropies else 0.0,
            "ppo_n": int(len(transitions)),
        }


class PoolPPOReadout:
    def __init__(self, input_dim: int, cfg: ExperimentConfig, device: torch.device, name: str, variant: str = "full"):
        self.agent = PPOAgent(input_dim=input_dim, cfg=cfg.ppo, device=device, name=name)
        self.cfg = cfg
        self.variant = variant

    def select(
        self,
        pool_df: pd.DataFrame,
        round_idx: int,
        global_context: Dict[str, float],
        material_cluster_count: int,
        deterministic: bool = False,
    ) -> List[int]:
        candidate_ids = pool_df["client_id"].astype(int).tolist()
        selected: List[int] = []
        valid_mask = np.ones(len(pool_df), dtype=bool)

        base = build_pool_ppo_base_features(pool_df, round_idx, global_context, self.cfg, material_cluster_count, variant=self.variant)
        for step in range(min(self.cfg.K, len(candidate_ids))):
            summary = selected_set_summary(pool_df, selected, material_cluster_count, self.cfg.K, variant=self.variant)
            summary_mat = np.repeat(summary.reshape(1, -1), len(pool_df), axis=0)
            selected_flag = np.asarray([1.0 if cid in selected else 0.0 for cid in candidate_ids], dtype=np.float32).reshape(-1, 1)
            features = np.concatenate([base, summary_mat, selected_flag], axis=1).astype(np.float32)
            action_idx, _, _ = self.agent.act(features, valid_mask, deterministic=deterministic)
            chosen_cid = candidate_ids[action_idx]
            selected.append(chosen_cid)
            valid_mask[action_idx] = False
            if not valid_mask.any():
                break
        return selected

    def assign_reward_and_update_if_needed(self, reward: float, round_idx: int) -> Dict[str, float]:
        self.agent.assign_pending_reward(reward)
        if round_idx > 0 and round_idx % self.cfg.ppo.update_interval == 0:
            return self.agent.update()
        return {"ppo_actor_loss": 0.0, "ppo_critic_loss": 0.0, "ppo_entropy": 0.0, "ppo_n": 0}


def effective_prior_eta_for_method(method: str, cfg: ExperimentConfig) -> float:
    """Method-specific eta for prior sanity / scale sweeps.

    Naming convention:
      eta0   -> 0.00
      eta001 -> 0.01
      eta002 -> 0.02
      eta005 -> 0.05
      eta010 -> 0.10
      eta015 -> 0.15
      eta020 -> 0.20
      eta025 -> 0.25

    These method names intentionally override cfg.prior_eta so multiple eta
    variants can be run together in one command while sharing all other params.
    Regular prior methods use cfg.prior_eta.
    """
    method = str(method)
    eta_map = {
        "matfedppo_fixed_prior_eta0": 0.0,
        "matfedppo_fixed_prior_eta001": 0.01,
        "matfedppo_fixed_prior_eta002": 0.02,
        "matfedppo_fixed_prior_eta005": 0.05,
        "matfedppo_fixed_prior_eta010": 0.10,
        "matfedppo_fixed_prior_eta015": 0.15,
        "matfedppo_fixed_prior_eta020": 0.20,
        "matfedppo_fixed_prior_eta025": 0.25,
    }
    if method in eta_map:
        return float(eta_map[method])
    return float(getattr(cfg, "prior_eta", 0.0))


def is_matfedppo_fixed_prior_method(method: str) -> bool:
    return str(method) == "matfedppo_fixed_prior" or str(method).startswith("matfedppo_fixed_prior_eta")


def add_fedppo_prior_columns(df: pd.DataFrame, method: str, cfg: ExperimentConfig) -> pd.DataFrame:
    """Compute lightweight GHD/MSP priors for FedPPO-style selectors.

    These columns are only soft action priors; they do not replace PPO and do not change FedAvg.
    Sanity variants (eta0/eta001/eta002/eta005/eta010/eta015/eta020/eta025) only change the effective prior eta.
    """
    out = df.copy()
    n = len(out)
    if n == 0:
        return out

    def col(name: str, default: float = 0.0) -> np.ndarray:
        if name in out.columns:
            return out[name].values.astype(float)
        return np.full(n, default, dtype=float)

    r2_score = minmax(col("client_val_r2_proxy"))
    mae_score = 1.0 - minmax(col("client_val_mae_proxy"))
    loss_drop_score = minmax(col("loss_drop_proxy"))
    local_loss_score = minmax(col("local_loss"))
    under_score = col("under_selected_score") if "under_selected_score" in out.columns else (1.0 - minmax(col("selection_freq")))
    risk_score = col("risk_score")
    msp_score = col("material_value_score")

    fedppo_score = minmax(
        0.35 * r2_score
        + 0.25 * mae_score
        + 0.25 * loss_drop_score
        + 0.15 * local_loss_score
    )

    lam = float(cfg.prior_lambda)
    beta = float(cfg.prior_beta_risk)
    gamma = float(cfg.prior_gamma_under)

    if method == "fedppo_ghd_prior":
        priority_raw = fedppo_score - beta * risk_score + gamma * under_score
    elif method == "fedppo_msp_prior":
        priority_raw = (1.0 - lam) * fedppo_score + lam * msp_score + gamma * under_score
    elif is_matfedppo_fixed_prior_method(method):
        priority_raw = (1.0 - lam) * fedppo_score + lam * msp_score - beta * risk_score + gamma * under_score
    else:
        priority_raw = fedppo_score

    priority = minmax(priority_raw)
    centered = priority - float(np.mean(priority))
    eta = effective_prior_eta_for_method(method, cfg)

    out["fedppo_score"] = fedppo_score
    out["ghd_risk_prior"] = risk_score
    out["msp_prior_score"] = msp_score
    out["msp_score"] = msp_score
    out["risk_score_for_prior"] = risk_score
    out["under_selected_prior"] = under_score
    out["priority_raw"] = priority_raw
    out["priority_centered"] = centered
    out["prior_score"] = priority
    out["prior_logit"] = eta * centered
    out["effective_prior_eta"] = eta
    out["prior_variant"] = method
    return out


class FedPPOAdaptedSelector:
    """FedPPO-style selector adapted to regression.

    Keeps the original spirit:
      - action-space reduction via PCA + hierarchical clustering + GMM loss-rate estimate;
      - PPO discrete client sampling with repeated sampling until K unique clients;
      - state/action features centered on global validation state and client local-model proxy scores.
    """

    def __init__(self, input_dim: int, cfg: ExperimentConfig, device: torch.device, name: str = "fedppo_adapted"):
        self.device = device
        self.name = name
        self.agent = PPOAgent(input_dim=input_dim, cfg=cfg.ppo, device=device, name=name)
        self.cfg = cfg
        self.clean_client_ids: Optional[List[int]] = None
        self.noisy_client_ids: List[int] = []
        self.prefilter_rows: List[Dict[str, Any]] = []
        self.last_logit_diagnostics: Dict[str, Any] = {}
        self.last_prior_debug_rows: List[Dict[str, Any]] = []

    def run_prefilter(
        self,
        initial_model: nn.Module,
        client_datasets: List[TensorDataset],
        data: PreparedData,
        cfg: ExperimentConfig,
        device: torch.device,
        seed: int,
    ) -> None:
        if not cfg.fedppo_prefilter:
            self.clean_client_ids = list(range(len(client_datasets)))
            return

        print("[FedPPO-adapted] running PCA + hierarchical + GMM action-space reduction ...")
        C = len(client_datasets)
        local_vectors: List[np.ndarray] = []
        val_r2s = np.zeros(C, dtype=np.float32)
        potential_sample_losses: Dict[int, np.ndarray] = {}

        # Temporarily use a shallow local epoch count for prefilter.
        cfg_tmp = copy.deepcopy(cfg)
        cfg_tmp.local_epochs = cfg.fedppo_prefilter_local_epochs
        for cid, ds in enumerate(client_datasets):
            local_state, info, _upd, sample_losses = local_train(initial_model, ds, cfg_tmp, device)
            local_vectors.append(model_to_vector(local_state))
            tmp_model = copy.deepcopy(initial_model).to(device)
            tmp_model.load_state_dict(local_state, strict=True)
            m = evaluate_model(tmp_model, data.X_val, data.y_val, device, batch_size=cfg.batch_size * 4)
            val_r2s[cid] = safe_float(m["r2"], -1.0)
            potential_sample_losses[cid] = sample_losses

        V = np.vstack(local_vectors)
        pca_dim = max(1, min(cfg.fedppo_pca_dim, V.shape[0] - 1, V.shape[1]))
        if pca_dim < 1:
            reduced = V
        else:
            reduced = PCA(n_components=pca_dim, random_state=seed).fit_transform(V)

        n_clusters = max(1, min(cfg.fedppo_cluster_count, C))
        if n_clusters <= 1:
            labels = np.zeros(C, dtype=int)
        else:
            labels = AgglomerativeClustering(n_clusters=n_clusters).fit_predict(reduced)
        cluster_scores = {}
        for lab in sorted(np.unique(labels)):
            cluster_scores[int(lab)] = float(np.mean(val_r2s[labels == lab]))
        worst_cluster = min(cluster_scores, key=cluster_scores.get)
        potential_noisy = np.where(labels == worst_cluster)[0].tolist()

        noisy_ids: List[int] = []
        for cid in range(C):
            noise_rate = 0.0
            is_noisy = False
            if cid in potential_noisy:
                losses = np.asarray(potential_sample_losses.get(cid, []), dtype=np.float32).reshape(-1, 1)
                if len(losses) >= 10 and float(np.std(losses)) > 1e-12:
                    try:
                        gmm = GaussianMixture(n_components=2, random_state=seed)
                        comp = gmm.fit_predict(losses)
                        means = gmm.means_.reshape(-1)
                        noisy_comp = int(np.argmax(means))
                        noise_rate = float((comp == noisy_comp).mean())
                        is_noisy = noise_rate > cfg.fedppo_tau
                    except Exception:
                        noise_rate = 0.0
                        is_noisy = False
                if is_noisy:
                    noisy_ids.append(cid)
            self.prefilter_rows.append({
                "seed": seed,
                "client_id": cid,
                "cluster_id": int(labels[cid]),
                "cluster_val_r2_mean": cluster_scores[int(labels[cid])],
                "is_worst_cluster": bool(labels[cid] == worst_cluster),
                "gmm_noise_rate": noise_rate,
                "is_noisy": bool(is_noisy),
                "val_r2_proxy": float(val_r2s[cid]),
            })

        clean = [cid for cid in range(C) if cid not in noisy_ids]
        # If too strict, keep everyone to avoid invalid experiments.
        if len(clean) < cfg.K:
            print("[FedPPO-adapted] clean set smaller than K; fallback to all clients.")
            clean = list(range(C))
            noisy_ids = []
        self.clean_client_ids = clean
        self.noisy_client_ids = noisy_ids
        print(f"[FedPPO-adapted] clean={len(clean)}, noisy={len(noisy_ids)}, K={cfg.K}")

    def _compute_logit_diagnostics(
        self,
        df: pd.DataFrame,
        features_first_step: np.ndarray,
        prior_logits_np: Optional[np.ndarray] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Log aggregate actor/prior/final logits for the first selection step."""
        if len(df) == 0:
            return {}
        ids = df["client_id"].astype(int).tolist()
        features = torch.from_numpy(features_first_step.astype(np.float32)).to(self.device)
        with torch.no_grad():
            actor_logits = self.agent.actor(features).squeeze(-1).detach().cpu().numpy().astype(np.float64)
        if prior_logits_np is None:
            prior_logits = np.zeros_like(actor_logits, dtype=np.float64)
        else:
            prior_logits = np.asarray(prior_logits_np, dtype=np.float64).reshape(-1)
            if len(prior_logits) != len(actor_logits):
                prior_logits = np.resize(prior_logits, len(actor_logits)).astype(np.float64)
        final_logits = actor_logits + prior_logits

        def stats(prefix: str, arr: np.ndarray) -> Dict[str, float]:
            arr = np.asarray(arr, dtype=np.float64)
            return {
                f"{prefix}_mean": float(np.mean(arr)) if len(arr) else 0.0,
                f"{prefix}_std": float(np.std(arr)) if len(arr) else 0.0,
                f"{prefix}_min": float(np.min(arr)) if len(arr) else 0.0,
                f"{prefix}_max": float(np.max(arr)) if len(arr) else 0.0,
            }

        def top_clients(arr: np.ndarray) -> List[int]:
            order = np.argsort(np.asarray(arr, dtype=np.float64))[::-1][: min(top_k, len(ids))]
            return [int(ids[i]) for i in order]

        top_actor = top_clients(actor_logits)
        top_prior = top_clients(prior_logits)
        top_final = top_clients(final_logits)
        denom = max(1, min(top_k, len(ids)))
        overlap = len(set(top_actor).intersection(set(top_final))) / float(denom)
        out: Dict[str, Any] = {}
        out.update(stats("actor_logit", actor_logits))
        out.update(stats("prior_logit", prior_logits))
        out.update(stats("final_logit", final_logits))
        out["top5_actor_clients"] = "|".join(map(str, top_actor))
        out["top5_prior_clients"] = "|".join(map(str, top_prior))
        out["top5_final_clients"] = "|".join(map(str, top_final))
        out["overlap_with_fedppo"] = float(overlap)
        return out

    def _build_prior_debug_rows(
        self,
        df: pd.DataFrame,
        features_first_step: np.ndarray,
        selected_ids: Sequence[int],
        prior_logits_np: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """Per candidate/client logit and prior decomposition audit for a round."""
        if len(df) == 0:
            return []
        ids = df["client_id"].astype(int).tolist()
        selected_set = set(int(x) for x in selected_ids)
        features = torch.from_numpy(features_first_step.astype(np.float32)).to(self.device)
        with torch.no_grad():
            actor_logits = self.agent.actor(features).squeeze(-1).detach().cpu().numpy().astype(np.float64)
        if prior_logits_np is None:
            prior_logits = np.zeros_like(actor_logits, dtype=np.float64)
        else:
            prior_logits = np.asarray(prior_logits_np, dtype=np.float64).reshape(-1)
            if len(prior_logits) != len(actor_logits):
                prior_logits = np.resize(prior_logits, len(actor_logits)).astype(np.float64)
        final_logits = actor_logits + prior_logits

        def rank_desc(arr: np.ndarray) -> np.ndarray:
            order = np.argsort(np.asarray(arr, dtype=np.float64))[::-1]
            ranks = np.empty(len(order), dtype=int)
            ranks[order] = np.arange(1, len(order) + 1)
            return ranks

        actor_ranks = rank_desc(actor_logits)
        final_ranks = rank_desc(final_logits)
        rows: List[Dict[str, Any]] = []
        for pos, (_, row) in enumerate(df.reset_index(drop=True).iterrows()):
            cid = int(row["client_id"])
            rows.append({
                "method": self.name,
                "client_id": cid,
                "selected": int(cid in selected_set),
                "actor_logit": float(actor_logits[pos]),
                "fedppo_score": safe_float(row.get("fedppo_score", np.nan), np.nan),
                "msp_score": safe_float(row.get("msp_prior_score", row.get("msp_score", np.nan)), np.nan),
                "risk_score": safe_float(row.get("ghd_risk_prior", row.get("risk_score", np.nan)), np.nan),
                "under_selected_score": safe_float(row.get("under_selected_prior", row.get("under_selected_score", np.nan)), np.nan),
                "priority_raw": safe_float(row.get("priority_raw", np.nan), np.nan),
                "priority_centered": safe_float(row.get("priority_centered", np.nan), np.nan),
                "prior_eta": safe_float(row.get("effective_prior_eta", 0.0), 0.0),
                "prior_logit": float(prior_logits[pos]),
                "final_logit": float(final_logits[pos]),
                "actor_rank": int(actor_ranks[pos]),
                "final_rank": int(final_ranks[pos]),
                "is_stressed": bool(row.get("is_stressed", False)),
                "actual_missing_rate": safe_float(row.get("actual_missing_rate", 0.0)),
                "target_noise_std": safe_float(row.get("actual_target_noise_std", 0.0)),
                "target_bias": safe_float(row.get("target_bias", 0.0)),
                "feature_noise_std": safe_float(row.get("actual_feature_noise_std", 0.0)),
                "client_size": safe_float(row.get("sample_size", row.get("client_size", 0.0))),
                "client_loss": safe_float(row.get("local_loss", np.nan), np.nan),
                "client_val_r2_proxy": safe_float(row.get("client_val_r2_proxy", np.nan), np.nan),
                "client_val_mae_proxy": safe_float(row.get("client_val_mae_proxy", np.nan), np.nan),
            })
        return rows

    def select(
        self,
        profiles: pd.DataFrame,
        round_idx: int,
        global_context: Dict[str, float],
        cfg: ExperimentConfig,
    ) -> List[int]:
        if self.clean_client_ids is None:
            self.clean_client_ids = profiles["client_id"].astype(int).tolist()
        df = profiles[profiles["client_id"].isin(self.clean_client_ids)].copy().reset_index(drop=True)
        if len(df) <= cfg.K:
            return df["client_id"].astype(int).tolist()
        selected: List[int] = []
        valid_mask = np.ones(len(df), dtype=bool)
        base = build_fedppo_base_features(df, round_idx, global_context, cfg)
        ids = df["client_id"].astype(int).tolist()
        selected_flag0 = np.zeros((len(df), 1), dtype=np.float32)
        features0 = np.concatenate([base, selected_flag0], axis=1).astype(np.float32)
        self.last_logit_diagnostics = self._compute_logit_diagnostics(df, features0, prior_logits_np=None)
        deterministic = round_idx >= cfg.ppo.deterministic_after_round
        for _ in range(cfg.K):
            selected_flag = np.asarray([1.0 if cid in selected else 0.0 for cid in ids], dtype=np.float32).reshape(-1, 1)
            features = np.concatenate([base, selected_flag], axis=1).astype(np.float32)
            aidx, _, _ = self.agent.act(features, valid_mask, deterministic=deterministic)
            cid = ids[aidx]
            selected.append(cid)
            valid_mask[aidx] = False
            if not valid_mask.any():
                break
        self.last_prior_debug_rows = self._build_prior_debug_rows(
            df, features0, selected_ids=selected, prior_logits_np=None
        )
        return selected

    def assign_reward_and_update_if_needed(self, reward: float, round_idx: int) -> Dict[str, float]:
        self.agent.assign_pending_reward(reward)
        if round_idx > 0 and round_idx % self.cfg.ppo.update_interval == 0:
            return self.agent.update()
        return {"ppo_actor_loss": 0.0, "ppo_critic_loss": 0.0, "ppo_entropy": 0.0, "ppo_n": 0}


class FedPPOPriorSelector(FedPPOAdaptedSelector):
    """MatFedPPO-Lite selector.

    It keeps the FedPPO-regression backbone and injects GHD/MSP as a soft logit prior:
        final_logit_i = actor_logit_i + eta * centered_priority_i
    """

    def __init__(self, input_dim: int, cfg: ExperimentConfig, device: torch.device, method: str):
        # Important sanity fix: initialize the PPOAgent exactly once, through the
        # same parent path as fedppo_regression. With eta=0 this makes the prior
        # branch policy initialization equivalent to FedPPO-regression.
        super().__init__(input_dim=input_dim, cfg=cfg, device=device, name=method)
        self.method = method

    def select(
        self,
        profiles: pd.DataFrame,
        round_idx: int,
        global_context: Dict[str, float],
        cfg: ExperimentConfig,
    ) -> List[int]:
        if self.clean_client_ids is None:
            self.clean_client_ids = profiles["client_id"].astype(int).tolist()
        df = profiles[profiles["client_id"].isin(self.clean_client_ids)].copy().reset_index(drop=True)
        df = add_fedppo_prior_columns(df, self.method, cfg)
        if len(df) <= cfg.K:
            return df["client_id"].astype(int).tolist()
        selected: List[int] = []
        valid_mask = np.ones(len(df), dtype=bool)
        base = build_fedppo_base_features(df, round_idx, global_context, cfg)
        prior_logits = df["prior_logit"].values.astype(np.float32)
        ids = df["client_id"].astype(int).tolist()
        selected_flag0 = np.zeros((len(df), 1), dtype=np.float32)
        features0 = np.concatenate([base, selected_flag0], axis=1).astype(np.float32)
        self.last_logit_diagnostics = self._compute_logit_diagnostics(df, features0, prior_logits_np=prior_logits)
        deterministic = round_idx >= cfg.ppo.deterministic_after_round
        for _ in range(cfg.K):
            selected_flag = np.asarray([1.0 if cid in selected else 0.0 for cid in ids], dtype=np.float32).reshape(-1, 1)
            features = np.concatenate([base, selected_flag], axis=1).astype(np.float32)
            aidx, _, _ = self.agent.act(
                features,
                valid_mask,
                deterministic=deterministic,
                prior_logits_np=prior_logits,
            )
            cid = ids[aidx]
            selected.append(cid)
            valid_mask[aidx] = False
            if not valid_mask.any():
                break
        self.last_prior_debug_rows = self._build_prior_debug_rows(
            df, features0, selected_ids=selected, prior_logits_np=prior_logits
        )
        return selected


def select_fedppo_prior_from_stage1_pool(
    selector: FedPPOAdaptedSelector,
    pool_df: pd.DataFrame,
    round_idx: int,
    global_context: Dict[str, float],
    cfg: ExperimentConfig,
    prior_method: str = "matfedppo_fixed_prior_eta015",
) -> Tuple[List[int], pd.DataFrame]:
    """FedPPO/MatFedPPO-style sequential readout restricted to a Stage-I pool."""
    df = add_fedppo_prior_columns(pool_df.copy().reset_index(drop=True), prior_method, cfg)
    if len(df) <= cfg.K:
        selected = df["client_id"].astype(int).tolist()
        selector.last_prior_debug_rows = []
        return selected, df

    selected: List[int] = []
    valid_mask = np.ones(len(df), dtype=bool)
    base = build_fedppo_base_features(df, round_idx, global_context, cfg)
    prior_logits = df["prior_logit"].values.astype(np.float32)
    ids = df["client_id"].astype(int).tolist()
    selected_flag0 = np.zeros((len(df), 1), dtype=np.float32)
    features0 = np.concatenate([base, selected_flag0], axis=1).astype(np.float32)
    selector.last_logit_diagnostics = selector._compute_logit_diagnostics(df, features0, prior_logits_np=prior_logits)
    deterministic = round_idx >= cfg.ppo.deterministic_after_round
    for _ in range(min(cfg.K, len(df))):
        selected_flag = np.asarray([1.0 if cid in selected else 0.0 for cid in ids], dtype=np.float32).reshape(-1, 1)
        features = np.concatenate([base, selected_flag], axis=1).astype(np.float32)
        aidx, _, _ = selector.agent.act(
            features,
            valid_mask,
            deterministic=deterministic,
            prior_logits_np=prior_logits,
        )
        cid = ids[aidx]
        selected.append(cid)
        valid_mask[aidx] = False
        if not valid_mask.any():
            break
    selector.last_prior_debug_rows = selector._build_prior_debug_rows(
        df, features0, selected_ids=selected, prior_logits_np=prior_logits
    )
    return selected, df


class FedRLCSAdaptedPlaceholder:
    def select(self, *args: Any, **kwargs: Any) -> List[int]:
        raise NotImplementedError("FedRLCS-adapted interface reserved; not implemented in v0 pilot.")


class FAVORAdaptedPlaceholder:
    def select(self, *args: Any, **kwargs: Any) -> List[int]:
        raise NotImplementedError("FAVOR-adapted interface reserved; not implemented in v0 pilot.")


def selected_set_summary(pool_df: pd.DataFrame, selected: List[int], material_cluster_count: int, K: int, variant: str = "full") -> np.ndarray:
    if len(selected) == 0:
        return np.zeros(5, dtype=np.float32)
    sdf = pool_df[pool_df["client_id"].isin(selected)]
    avg_rel = float(sdf["reliability_score"].mean()) if len(sdf) else 0.0
    avg_risk = float(sdf["risk_score"].mean()) if len(sdf) else 0.0
    avg_mat = float(sdf["material_value_score"].mean()) if len(sdf) else 0.0
    n_selected_norm = len(selected) / max(1, K)
    coverage_cols = [f"coverage_{k}" for k in range(material_cluster_count) if f"coverage_{k}" in sdf.columns]
    if coverage_cols and len(sdf):
        cov = (sdf[coverage_cols].values.sum(axis=0) > 0).mean()
    else:
        cov = 0.0
    if variant == "no_ghd":
        avg_rel, avg_risk = 0.0, 0.0
    elif variant == "no_msp":
        avg_mat, cov = 0.0, 0.0
    return np.asarray([avg_rel, avg_risk, avg_mat, float(cov), n_selected_norm], dtype=np.float32)


def build_pool_ppo_base_features(
    pool_df: pd.DataFrame,
    round_idx: int,
    global_context: Dict[str, float],
    cfg: ExperimentConfig,
    material_cluster_count: int,
    variant: str = "full",
) -> np.ndarray:
    cols = [
        "reliability_score", "risk_score", "local_loss", "loss_std", "update_norm", "update_cosine",
        "historical_gain", "selection_freq", "material_value_score", "rare_element_ratio",
        "target_tail_ratio", "target_std", "high_potential_score", "under_selected_score", "combined_score",
    ]
    feature_parts: List[np.ndarray] = []
    ghd_cols = {
        "reliability_score", "risk_score", "local_loss", "loss_std", "update_norm", "update_cosine",
        "historical_gain", "selection_freq", "high_potential_score", "under_selected_score",
    }
    msp_cols = {"material_value_score", "rare_element_ratio", "target_tail_ratio", "target_std"}
    for col in cols:
        vals = pool_df[col].values.astype(np.float32) if col in pool_df.columns else np.zeros(len(pool_df), dtype=np.float32)
        if col in {"local_loss", "loss_std", "update_norm", "target_std"}:
            vals = minmax(vals).astype(np.float32)
        if variant == "no_ghd" and col in ghd_cols:
            vals = np.zeros_like(vals, dtype=np.float32)
        if variant == "no_msp" and col in msp_cols:
            vals = np.zeros_like(vals, dtype=np.float32)
        feature_parts.append(vals.reshape(-1, 1))
    for k in range(material_cluster_count):
        col = f"material_cluster_dist_{k}"
        if col in pool_df.columns:
            vals = pool_df[col].values.astype(np.float32)
            if variant == "no_msp":
                vals = np.zeros_like(vals, dtype=np.float32)
            feature_parts.append(vals.reshape(-1, 1))
    global_vec = np.asarray([
        round_idx / max(1, cfg.rounds),
        safe_float(global_context.get("val_r2", 0.0)),
        safe_float(global_context.get("val_mae", 0.0)),
        safe_float(global_context.get("val_rmse", 0.0)),
        safe_float(global_context.get("recent_r2_trend", 0.0)),
    ], dtype=np.float32)
    # Scale error metrics softly to avoid huge values.
    global_vec[2] = global_vec[2] / (1.0 + abs(global_vec[2]))
    global_vec[3] = global_vec[3] / (1.0 + abs(global_vec[3]))
    global_mat = np.repeat(global_vec.reshape(1, -1), len(pool_df), axis=0)
    feature_parts.append(global_mat)
    return np.concatenate(feature_parts, axis=1).astype(np.float32)


def pool_ppo_input_dim(material_cluster_count: int) -> int:
    # 15 scalar profile features + material_cluster_count + 5 global + 5 selected-summary + 1 selected flag
    return 15 + material_cluster_count + 5 + 5 + 1


def build_fedppo_base_features(
    df: pd.DataFrame,
    round_idx: int,
    global_context: Dict[str, float],
    cfg: ExperimentConfig,
) -> np.ndarray:
    cols = ["client_val_r2_proxy", "client_val_mae_proxy", "local_loss", "loss_drop_proxy", "selection_freq"]
    parts: List[np.ndarray] = []
    for col in cols:
        vals = df[col].values.astype(np.float32) if col in df.columns else np.zeros(len(df), dtype=np.float32)
        if col in {"client_val_mae_proxy", "local_loss", "loss_drop_proxy"}:
            vals = minmax(vals).astype(np.float32)
        parts.append(vals.reshape(-1, 1))
    g = np.asarray([
        round_idx / max(1, cfg.rounds),
        safe_float(global_context.get("val_r2", 0.0)),
        safe_float(global_context.get("val_mae", 0.0)),
        safe_float(global_context.get("recent_r2_trend", 0.0)),
    ], dtype=np.float32)
    g[2] = g[2] / (1.0 + abs(g[2]))
    parts.append(np.repeat(g.reshape(1, -1), len(df), axis=0))
    return np.concatenate(parts, axis=1).astype(np.float32)


def fedppo_input_dim() -> int:
    # 5 client/proxy features + 4 global features + 1 selected flag
    return 10


# =============================================================================
# Reward and selection behavior metrics
# =============================================================================


def compute_participation_entropy(selection_counts: np.ndarray) -> float:
    return entropy_from_counts(selection_counts)


def top_client_share(selection_counts: np.ndarray, top_k: int = 8) -> float:
    total = float(selection_counts.sum())
    if total <= 0:
        return 0.0
    sorted_counts = np.sort(selection_counts)[::-1]
    return float(sorted_counts[: min(top_k, len(sorted_counts))].sum() / total)


def selected_set_material_coverage(profiles: pd.DataFrame, selected: List[int], material_cluster_count: int) -> float:
    sdf = profiles[profiles["client_id"].isin(selected)]
    if len(sdf) == 0:
        return 0.0
    cols = [f"coverage_{k}" for k in range(material_cluster_count) if f"coverage_{k}" in sdf.columns]
    if not cols:
        return 0.0
    return float((sdf[cols].values.sum(axis=0) > 0).mean())


def compute_round_reward(
    prev_val: Dict[str, float],
    curr_val: Dict[str, float],
    prev_worst_group_mae: float,
    curr_worst_group_mae: float,
    selected_repetition_before: float,
    cfg: ExperimentConfig,
) -> float:
    """Round-level PPO reward.

    lite: deliberately simple and paper-friendly; group metrics are evaluation only.
    v0: legacy reward retained for compatibility with old pool_ppo runs.
    """
    delta_r2 = safe_float(curr_val.get("r2", 0.0)) - safe_float(prev_val.get("r2", 0.0))
    mae_spike = max(0.0, safe_float(curr_val.get("mae", 0.0)) - safe_float(prev_val.get("mae", 0.0)))
    mae_spike_norm = mae_spike / (1.0 + abs(safe_float(prev_val.get("mae", 0.0))))

    if getattr(cfg, "reward_mode", "lite") == "lite":
        return float(delta_r2 - float(cfg.reward_mae_penalty) * mae_spike_norm)

    rw = cfg.reward_weights
    worst_reduction = safe_float(prev_worst_group_mae, 0.0) - safe_float(curr_worst_group_mae, 0.0)
    r2_drop = max(0.0, -delta_r2)
    instability = mae_spike_norm + r2_drop
    repetition = selected_repetition_before
    reward = rw.a_delta_r2 * delta_r2 + rw.b_worst_group_mae * worst_reduction - rw.c_instability * instability - rw.d_repetition * repetition
    return float(reward)


def worst_group_mae_from_rows(rows: List[Dict[str, Any]], split: str = "val") -> float:
    vals = [safe_float(r.get("group_mae"), np.nan) for r in rows if r.get("split") == split]
    vals = [v for v in vals if not np.isnan(v)]
    return float(max(vals)) if vals else 0.0


def build_selection_stress_summary_row(
    method: str,
    seed: int,
    round_idx: int,
    profiles: pd.DataFrame,
    selected: Sequence[int],
    candidate_pool: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Aggregate stress/risk/MSP/loss for the selected set and candidate pool."""
    selected = [int(x) for x in selected]
    sdf = profiles[profiles["client_id"].astype(int).isin(selected)].copy()
    pdf = candidate_pool.copy() if candidate_pool is not None else pd.DataFrame()

    def _mean_col(df: pd.DataFrame, col: str, default: float = 0.0, absval: bool = False) -> float:
        if df is None or len(df) == 0 or col not in df.columns:
            return float(default)
        vals = pd.to_numeric(df[col], errors="coerce")
        if absval:
            vals = vals.abs()
        vals = vals.dropna()
        return float(vals.mean()) if len(vals) else float(default)

    def _bool_mean(df: pd.DataFrame, col: str) -> float:
        if df is None or len(df) == 0 or col not in df.columns:
            return 0.0
        return float(pd.Series(df[col]).astype(float).mean())

    row = {
        "method": method,
        "seed": seed,
        "round": round_idx,
        "selected_stressed_ratio": _bool_mean(sdf, "is_stressed"),
        "selected_target_bias_abs_mean": _mean_col(sdf, "target_bias", absval=True),
        "selected_missing_rate_mean": _mean_col(sdf, "actual_missing_rate"),
        "selected_lattice_missing_sample_ratio_mean": _mean_col(sdf, "lattice_missing_sample_ratio"),
        "selected_target_noise_std_mean": _mean_col(sdf, "actual_target_noise_std"),
        "selected_feature_noise_std_mean": _mean_col(sdf, "actual_feature_noise_std"),
        "selected_risk_score_mean": _mean_col(sdf, "risk_score"),
        "selected_msp_score_mean": _mean_col(sdf, "material_value_score"),
        "selected_loss_mean": _mean_col(sdf, "local_loss"),
        "pool_stressed_ratio": _bool_mean(pdf, "is_stressed"),
        "pool_target_bias_abs_mean": _mean_col(pdf, "target_bias", absval=True),
        "pool_missing_rate_mean": _mean_col(pdf, "actual_missing_rate"),
        "pool_lattice_missing_sample_ratio_mean": _mean_col(pdf, "lattice_missing_sample_ratio"),
        "pool_target_noise_std_mean": _mean_col(pdf, "actual_target_noise_std"),
        "pool_feature_noise_std_mean": _mean_col(pdf, "actual_feature_noise_std"),
        "pool_risk_score_mean": _mean_col(pdf, "risk_score"),
        "pool_msp_score_mean": _mean_col(pdf, "material_value_score"),
        "pool_loss_mean": _mean_col(pdf, "local_loss"),
        "overlap_with_fedppo": np.nan,
        "exact_same_as_fedppo": np.nan,
        "overlap_with_oort": np.nan,
        "exact_same_as_oort": np.nan,
    }
    # Paper-table aliases: keep original *_mean columns authoritative, but expose
    # shorter names requested by final result scripts.
    row["selected_risk_score"] = row["selected_risk_score_mean"]
    row["pool_risk_score"] = row["pool_risk_score_mean"]
    return row


def postprocess_selection_stress_overlap(output_dir: Path) -> None:
    """Fill overlap_with_fedppo/exact_same_as_fedppo in selection_stress_summary.csv.

    The base FedPPO internal method is fedppo_adapted. This postprocess is robust
    to partial incremental saves: when a baseline row is unavailable, overlap stays NaN.
    """
    sel_fp = output_dir / "selected_clients.csv"
    ss_fp = output_dir / "selection_stress_summary.csv"
    if not sel_fp.exists() or not ss_fp.exists() or ss_fp.stat().st_size == 0:
        return
    try:
        selected = add_method_alias_columns(pd.read_csv(sel_fp))
        ss = add_method_alias_columns(pd.read_csv(ss_fp))
    except Exception:
        return
    if selected.empty or ss.empty:
        return

    fedppo_map: Dict[Tuple[int, int], set] = {}
    oort_map: Dict[Tuple[int, int], set] = {}
    for _, row in selected.iterrows():
        key = (int(row["seed"]), int(row["round"]))
        ids = [int(x) for x in str(row.get("selected_client_ids", "")).split("|") if str(x).strip() != ""]
        method_internal = str(row.get("method_internal", row.get("method", "")))
        if method_internal == "fedppo_adapted":
            fedppo_map[key] = set(ids)
        if method_internal == "top_loss_oort":
            oort_map[key] = set(ids)

    overlaps: List[float] = []
    exacts: List[float] = []
    overlaps_oort: List[float] = []
    exacts_oort: List[float] = []
    for _, row in ss.iterrows():
        key = (int(row["seed"]), int(row["round"]))
        base = fedppo_map.get(key)
        method_internal = str(row.get("method_internal", row.get("method", "")))
        # lookup selected set for this method/seed/round
        mrow = selected[
            (selected["method_internal"].astype(str) == method_internal)
            & (selected["seed"].astype(int) == key[0])
            & (selected["round"].astype(int) == key[1])
        ]
        if len(mrow) == 0:
            cur = set()
        else:
            ids = [int(x) for x in str(mrow.iloc[0].get("selected_client_ids", "")).split("|") if str(x).strip() != ""]
            cur = set(ids)

        if base is None or len(cur) == 0:
            overlaps.append(np.nan)
            exacts.append(np.nan)
        elif method_internal == "fedppo_adapted":
            overlaps.append(1.0)
            exacts.append(1.0)
        else:
            denom = max(1, len(base), len(cur))
            overlaps.append(float(len(cur.intersection(base)) / denom))
            exacts.append(float(cur == base))

        oort_base = oort_map.get(key)
        if oort_base is None or len(cur) == 0:
            overlaps_oort.append(np.nan)
            exacts_oort.append(np.nan)
        elif method_internal == "top_loss_oort":
            overlaps_oort.append(1.0)
            exacts_oort.append(1.0)
        else:
            denom = max(1, len(oort_base), len(cur))
            overlaps_oort.append(float(len(cur.intersection(oort_base)) / denom))
            exacts_oort.append(float(cur == oort_base))
    ss["overlap_with_fedppo"] = overlaps
    ss["exact_same_as_fedppo"] = exacts
    ss["overlap_with_oort"] = overlaps_oort
    ss["exact_same_as_oort"] = exacts_oort

    # For Stage-I methods, also audit whether the Stage-I pool retained the
    # clients chosen by the all-client FedPPO baseline in the same seed/round.
    pool_recalls: List[float] = []
    cand_fp = output_dir / "candidate_pool.csv"
    cand = None
    if cand_fp.exists() and cand_fp.stat().st_size > 0:
        try:
            cand = add_method_alias_columns(pd.read_csv(cand_fp))
        except Exception:
            cand = None
    for _, row in ss.iterrows():
        key = (int(row["seed"]), int(row["round"]))
        base = fedppo_map.get(key)
        method_internal = str(row.get("method_internal", row.get("method", "")))
        if base is None or cand is None or method_internal not in STAGE1_PROFILE_COVER_METHODS:
            pool_recalls.append(np.nan)
            continue
        crows = cand[
            (cand["method_internal"].astype(str) == method_internal)
            & (cand["seed"].astype(int) == key[0])
            & (cand["round"].astype(int) == key[1])
        ]
        if len(crows) == 0 or "candidate_client_id" not in crows.columns:
            pool_recalls.append(np.nan)
            continue
        pool_ids = set(crows["candidate_client_id"].astype(int).tolist())
        pool_recalls.append(float(len(base.intersection(pool_ids)) / max(1, len(base))))
    ss["pool_recall_of_fedppo_selection"] = pool_recalls
    ss.to_csv(ss_fp, index=False)


def write_selection_summary_alias(output_dir: Path) -> None:
    """Write selection_summary.csv as a paper-friendly alias of selection_stress_summary.csv."""
    ss_fp = output_dir / "selection_stress_summary.csv"
    alias_fp = output_dir / "selection_summary.csv"
    if not ss_fp.exists() or ss_fp.stat().st_size == 0:
        return
    try:
        df = add_method_alias_columns(pd.read_csv(ss_fp))
        df.to_csv(alias_fp, index=False)
    except Exception:
        return


# =============================================================================
# Main FL method runner
# =============================================================================


def select_clients_for_method(
    method: str,
    profiles: pd.DataFrame,
    pool_df: Optional[pd.DataFrame],
    rng: np.random.Generator,
    cfg: ExperimentConfig,
    round_idx: int,
    global_context: Dict[str, float],
    pool_ppo: Optional[PoolPPOReadout],
    fedppo_selector: Optional[FedPPOAdaptedSelector],
    material_cluster_count: int,
    stage1_static_pool_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[List[int], pd.DataFrame]:
    C = len(profiles)
    all_ids = profiles["client_id"].astype(int).tolist()

    if method == "random_k":
        selected = rng.choice(all_ids, size=min(cfg.K, C), replace=False).astype(int).tolist()
        cand = profiles.copy()
        cand["source_pool"] = "all_clients"
        return selected, cand

    if method == "top_loss_oort":
        df = profiles.copy()
        oort_score = df["local_loss"].values.astype(float) * np.sqrt(np.maximum(1.0, df["sample_size"].values.astype(float)))
        oort_score = oort_score / (1.0 + df["selection_freq"].values.astype(float))
        df["oort_like_score"] = oort_score
        selected = df.sort_values("oort_like_score", ascending=False).head(cfg.K)["client_id"].astype(int).tolist()
        df["source_pool"] = "all_clients_oort"
        return selected, df

    if method in FEDPPO_STYLE_METHODS:
        if fedppo_selector is None:
            raise RuntimeError(f"fedppo_selector is required for {method}")
        selected = fedppo_selector.select(profiles, round_idx, global_context, cfg)
        cand = profiles[profiles["client_id"].isin(fedppo_selector.clean_client_ids or all_ids)].copy()
        if method in FEDPPO_PRIOR_METHODS:
            cand = add_fedppo_prior_columns(cand, method, cfg)
            cand["source_pool"] = "fedppo_clean_action_space+lite_prior"
        else:
            cand["source_pool"] = "fedppo_clean_action_space"
            cand["fedppo_score"] = np.nan
            cand["ghd_risk_prior"] = np.nan
            cand["msp_prior_score"] = np.nan
            cand["prior_score"] = np.nan
            cand["prior_logit"] = np.nan
            cand["prior_variant"] = "none"
        return selected, cand

    if method in POOL_METHODS:
        if pool_df is None:
            raise RuntimeError(f"pool_df is required for method={method}")
        ids = pool_df["client_id"].astype(int).tolist()
        if method in POOL_RANDOM_METHODS:
            selected = rng.choice(ids, size=min(cfg.K, len(ids)), replace=False).astype(int).tolist()
            return selected, pool_df
        if method in POOL_STATIC_METHODS:
            selected = pool_df.sort_values("combined_score", ascending=False).head(cfg.K)["client_id"].astype(int).tolist()
            return selected, pool_df
        if method in POOL_PPO_METHODS:
            if pool_ppo is None:
                raise RuntimeError(f"PPO readout is required for method={method}")
            deterministic = round_idx >= cfg.ppo.deterministic_after_round
            selected = pool_ppo.select(pool_df, round_idx, global_context, material_cluster_count, deterministic=deterministic)
            return selected, pool_df

    if method == "profile_flpool_random":
        fl_pool = build_profile_facility_location_pool(
            profiles=profiles, cfg=cfg, round_idx=round_idx, rng=rng
        )
        ids = fl_pool["client_id"].astype(int).tolist()
        selected = rng.choice(ids, size=min(cfg.K, len(ids)), replace=False).astype(int).tolist()
        return selected, fl_pool

    if method == "profile_clusteredpool_random":
        clustered_pool = build_profile_clustered_pool(
            profiles=profiles, cfg=cfg, round_idx=round_idx, rng=rng
        )
        ids = clustered_pool["client_id"].astype(int).tolist()
        selected = rng.choice(ids, size=min(cfg.K, len(ids)), replace=False).astype(int).tolist()
        return selected, clustered_pool

    if method == "oort_pool_random":
        oort_pool = build_oort_pool_stoch(
            profiles=profiles, cfg=cfg, round_idx=round_idx, rng=rng
        )
        ids = oort_pool["client_id"].astype(int).tolist()
        selected = rng.choice(ids, size=min(cfg.K, len(ids)), replace=False).astype(int).tolist()
        return selected, oort_pool

    if method == "stage1_notarget_stratified_random":
        strat_pool = build_stage1_notarget_stratified_random_pool(
            profiles=profiles,
            cfg=cfg,
            round_idx=round_idx,
            rng=rng,
        )
        ids = strat_pool["client_id"].astype(int).tolist()
        selected = rng.choice(ids, size=min(cfg.K, len(ids)), replace=False).astype(int).tolist()
        strat_pool["stage1_static_pool_round"] = int(round_idx)
        strat_pool["stage1_static_pool_reused"] = False
        strat_pool["stage1_readout_type"] = "random_k_in_profile_stratified_no_target_pool"
        return selected, strat_pool

    if method == "stage1_notarget_utility_only_random":
        utility_pool = build_stage1_notarget_utility_only_pool(
            profiles=profiles, cfg=cfg, round_idx=round_idx, rng=rng
        )
        ids = utility_pool["client_id"].astype(int).tolist()
        selected = rng.choice(ids, size=min(cfg.K, len(ids)), replace=False).astype(int).tolist()
        utility_pool["stage1_static_pool_round"] = int(round_idx)
        utility_pool["stage1_static_pool_reused"] = False
        utility_pool["stage1_readout_type"] = "random_k_in_utility_only_no_target_pool"
        return selected, utility_pool

    if method == "stage1_notarget_coverage_only_random":
        coverage_pool = build_stage1_notarget_coverage_only_pool(
            profiles=profiles, cfg=cfg, round_idx=round_idx, rng=rng
        )
        ids = coverage_pool["client_id"].astype(int).tolist()
        selected = rng.choice(ids, size=min(cfg.K, len(ids)), replace=False).astype(int).tolist()
        coverage_pool["stage1_static_pool_round"] = int(round_idx)
        coverage_pool["stage1_static_pool_reused"] = False
        coverage_pool["stage1_readout_type"] = "random_k_in_coverage_only_no_target_pool"
        return selected, coverage_pool

    if method == "stage1_notarget_norisk_random":
        norisk_pool = build_stage1_notarget_norisk_pool(
            profiles=profiles, cfg=cfg, round_idx=round_idx, rng=rng
        )
        ids = norisk_pool["client_id"].astype(int).tolist()
        selected = rng.choice(ids, size=min(cfg.K, len(ids)), replace=False).astype(int).tolist()
        norisk_pool["stage1_static_pool_round"] = int(round_idx)
        norisk_pool["stage1_static_pool_reused"] = False
        norisk_pool["stage1_readout_type"] = "random_k_in_risk_free_matdpcp_nt_pool"
        return selected, norisk_pool

    if method in STAGE1_PROFILE_COVER_METHODS:
        privacy_mode, readout_type, coverage_policy, static_pool = stage1_method_spec(method)
        if static_pool:
            if stage1_static_pool_cache is None:
                stage1_static_pool_cache = {}
            cache_key = f"{method}_{privacy_mode}_{coverage_policy}"
            if cache_key not in stage1_static_pool_cache:
                stage1_pool = build_stage1_profile7_cover8_pool(
                    profiles,
                    cfg,
                    round_idx,
                    rng,
                    utility_fraction=cfg.stage1_utility_fraction,
                    privacy_mode=privacy_mode,
                    coverage_policy=coverage_policy,
                )
                stage1_static_pool_cache[cache_key] = {
                    "client_ids": stage1_pool["client_id"].astype(int).tolist(),
                    "pool_rows": stage1_pool.copy(),
                    "created_round": int(round_idx),
                }
                stage1_pool["stage1_static_pool_round"] = int(round_idx)
                stage1_pool["stage1_static_pool_reused"] = False
            else:
                cached = stage1_static_pool_cache[cache_key]
                stage1_pool = cached["pool_rows"].copy()
                # Membership and Stage-I slot metadata are fixed, but refresh dynamic
                # audit columns from the current round so stress/loss summaries remain meaningful.
                current = profiles.set_index("client_id")
                refresh_cols = [
                    "local_loss", "loss_std", "risk_score", "selection_freq",
                    "under_selected_score", "reliability_score", "high_potential_score",
                    "is_stressed", "stress_type", "actual_missing_rate",
                    "lattice_missing_sample_ratio", "actual_feature_noise_std",
                    "actual_target_noise_std", "target_bias",
                ]
                for col in refresh_cols:
                    if col in current.columns and "client_id" in stage1_pool.columns:
                        stage1_pool[col] = stage1_pool["client_id"].map(current[col]).fillna(stage1_pool.get(col, np.nan))
                stage1_pool["stage1_static_pool_round"] = int(cached.get("created_round", 1))
                stage1_pool["stage1_static_pool_reused"] = True
        else:
            stage1_pool = build_stage1_profile7_cover8_pool(
                profiles,
                cfg,
                round_idx,
                rng,
                utility_fraction=cfg.stage1_utility_fraction,
                privacy_mode=privacy_mode,
                coverage_policy=coverage_policy,
            )
            stage1_pool["stage1_static_pool_round"] = int(round_idx)
            stage1_pool["stage1_static_pool_reused"] = False
        ids = stage1_pool["client_id"].astype(int).tolist()
        if readout_type == "random":
            selected = rng.choice(ids, size=min(cfg.K, len(ids)), replace=False).astype(int).tolist()
            stage1_pool["stage1_readout_type"] = f"random_k_in_stage1_pool_{privacy_mode}_{coverage_policy}"
            return selected, stage1_pool
        if readout_type == "fixedtopk":
            selected = stage1_pool.sort_values("stage1_pool_score", ascending=False).head(cfg.K)["client_id"].astype(int).tolist()
            stage1_pool["stage1_readout_type"] = f"fixed_topk_stage1_pool_score_{privacy_mode}_{coverage_policy}"
            return selected, stage1_pool
        if readout_type == "oort":
            # Pure Oort-style high-loss readout inside the Stage-I pool.
            # Intentionally do NOT mix in risk penalty, combined_score, or stage1_pool_score.
            loss_col = "local_loss"
            stage1_pool = stage1_pool.copy()
            if loss_col not in stage1_pool.columns:
                stage1_pool[loss_col] = 0.0
                stage1_pool["stage1_oort_loss_nan_filled"] = True
                stage1_pool["stage1_oort_loss_fill_value"] = 0.0
            else:
                raw_loss = pd.to_numeric(stage1_pool[loss_col], errors="coerce")
                fill_value = float(raw_loss.mean()) if raw_loss.notna().any() else 0.0
                nan_mask = raw_loss.isna()
                stage1_pool[loss_col] = raw_loss.fillna(fill_value).astype(float)
                stage1_pool["stage1_oort_loss_nan_filled"] = bool(nan_mask.any())
                stage1_pool["stage1_oort_loss_fill_value"] = fill_value
            stage1_pool["stage1_readout_type"] = f"oort_loss_in_stage1_pool_{privacy_mode}_{coverage_policy}"
            stage1_pool["stage1_oort_loss_rank"] = stage1_pool[loss_col].rank(method="first", ascending=False).astype(int)
            selected = (
                stage1_pool
                .sort_values(loss_col, ascending=False)
                .head(cfg.K)["client_id"]
                .astype(int)
                .tolist()
            )
            return selected, stage1_pool
        if readout_type == "matfedppo_eta015":
            if fedppo_selector is None:
                raise RuntimeError(f"fedppo_selector is required for {method}")
            selected, cand = select_fedppo_prior_from_stage1_pool(
                fedppo_selector,
                stage1_pool,
                round_idx,
                global_context,
                cfg,
                prior_method="matfedppo_fixed_prior_eta015",
            )
            cand["source_pool"] = cand.get("source_pool", f"stage1_profile7_cover8_{privacy_mode}+matfedppo_eta015")
            cand["stage1_readout_type"] = f"matfedppo_eta015_in_stage1_pool_{privacy_mode}"
            cand["stage1_privacy_mode"] = str(privacy_mode)
            cand["stage1_sensitive_fields_masked"] = bool(privacy_mode != "full")
            cand["stage1_target_features_removed"] = bool(privacy_mode == "no_target")
            cand["stage1_uses_target_features"] = bool(privacy_mode != "no_target")
            cand["stage1_uses_lightweight_risk_history"] = True
            cand["matdpcp_metadata_mode"] = str(getattr(cfg, "matdpcp_metadata_mode", "coarse_non_target_profile_plus_lightweight_risk_history"))
            return selected, cand

    if method in {"fedrlcs_adapted", "favor_adapted"}:
        raise NotImplementedError(f"{method} interface is reserved but not implemented in v0 pilot.")

    raise ValueError(f"Unknown method: {method}")


def run_single_method(
    method: str,
    data: PreparedData,
    static_msp: pd.DataFrame,
    cfg: ExperimentConfig,
    seed: int,
    device: torch.device,
) -> Dict[str, List[Dict[str, Any]]]:
    print(f"\n[Run] method={method}, seed={seed}")
    set_seed(seed)
    method_offset = sum((i + 1) * ord(ch) for i, ch in enumerate(method)) % 100000
    rng = np.random.default_rng(seed + method_offset)
    client_datasets = make_client_datasets(data)
    model = MaterialMLP(input_dim=cfg.input_dim).to(device)
    initial_model = copy.deepcopy(model).to(device)
    history = init_history(len(client_datasets))

    pool_ppo: Optional[PoolPPOReadout] = None
    if method in POOL_PPO_METHODS:
        pool_ppo = PoolPPOReadout(
            pool_ppo_input_dim(data.material_cluster_count),
            cfg,
            device,
            name=method,
            variant=pool_variant_for_method(method),
        )

    fedppo_selector: Optional[FedPPOAdaptedSelector] = None
    if method in FEDPPO_STYLE_METHODS:
        if method in FEDPPO_PRIOR_METHODS:
            fedppo_selector = FedPPOPriorSelector(fedppo_input_dim(), cfg, device, method=method)
        else:
            fedppo_selector = FedPPOAdaptedSelector(fedppo_input_dim(), cfg, device)
        fedppo_selector.run_prefilter(initial_model, client_datasets, data, cfg, device, seed)
    elif method in STAGE1_PROFILE_COVER_MATFEDPPO_METHODS:
        # Stage-I methods use the profile/coverage pool as the action space,
        # so FedPPO's own prefilter is deliberately not run here.
        fedppo_selector = FedPPOPriorSelector(fedppo_input_dim(), cfg, device, method="matfedppo_fixed_prior_eta015")

    round_rows: List[Dict[str, Any]] = []
    selected_rows: List[Dict[str, Any]] = []
    candidate_rows: List[Dict[str, Any]] = []
    profile_rows: List[Dict[str, Any]] = []
    group_rows: List[Dict[str, Any]] = []
    behavior_rows: List[Dict[str, Any]] = []
    ppo_rows: List[Dict[str, Any]] = []
    prior_debug_rows: List[Dict[str, Any]] = []
    selection_stress_rows: List[Dict[str, Any]] = []
    prefilter_rows: List[Dict[str, Any]] = []
    if fedppo_selector is not None:
        prefilter_rows.extend(fedppo_selector.prefilter_rows)

    prev_val = evaluate_model(model, data.X_val, data.y_val, device, batch_size=cfg.batch_size * 4)
    prev_test = evaluate_model(model, data.X_test, data.y_test, device, batch_size=cfg.batch_size * 4)
    initial_group = evaluate_group_metrics(
        model, data.X_val, data.y_val, data.val_groups, device, method, seed, 0, "val", cfg.batch_size * 4
    )
    prev_worst_group_mae = worst_group_mae_from_rows(initial_group, split="val")
    recent_r2_values: List[float] = [safe_float(prev_val["r2"], 0.0)]
    prev_global_update: Optional[np.ndarray] = None
    stage1_static_pool_cache: Dict[str, Any] = {}
    stage1_round1_pool_ids: Optional[set[int]] = None
    stage1_prev_pool_ids: Optional[set[int]] = None
    stage1_prev_utility_ids: Optional[set[int]] = None
    stage1_prev_coverage_ids: Optional[set[int]] = None
    stage1_unique_pool_ids_so_far: set[int] = set()
    stage1_pool_dynamics_rows: List[Dict[str, Any]] = []

    for rnd in range(1, cfg.rounds + 1):
        t0 = time.time()
        profiles = compute_round_profiles(model, client_datasets, static_msp, data, history, cfg, device, rnd - 1)

        # Store client profile rows. This can be large; v0 logs all clients every round as requested.
        profiles_log = profiles.copy()
        profiles_log.insert(0, "method", method)
        profiles_log.insert(1, "seed", seed)
        profile_rows.extend(profiles_log.to_dict(orient="records"))

        pool_df = None
        if method in POOL_METHODS:
            pool_df = build_stratified_union_candidate_pool(profiles, cfg, variant=pool_variant_for_method(method))

        trend = 0.0
        if len(recent_r2_values) >= 2:
            trend = recent_r2_values[-1] - recent_r2_values[max(0, len(recent_r2_values) - 4)]
        global_context = {
            "val_r2": safe_float(prev_val["r2"], 0.0),
            "val_mae": safe_float(prev_val["mae"], 0.0),
            "val_rmse": safe_float(prev_val["rmse"], 0.0),
            "test_r2": safe_float(prev_test["r2"], 0.0),
            "recent_r2_trend": trend,
        }

        selected, candidates_for_log = select_clients_for_method(
            method=method,
            profiles=profiles,
            pool_df=pool_df,
            rng=rng,
            cfg=cfg,
            round_idx=rnd,
            global_context=global_context,
            pool_ppo=pool_ppo,
            fedppo_selector=fedppo_selector,
            material_cluster_count=data.material_cluster_count,
            stage1_static_pool_cache=stage1_static_pool_cache,
        )

        if method in STAGE1_PROFILE_COVER_METHODS and candidates_for_log is not None and len(candidates_for_log):
            pool_ids = set(candidates_for_log["client_id"].astype(int).tolist())
            utility_mode_series = candidates_for_log.get("stage1_coverage_mode", pd.Series(index=candidates_for_log.index, dtype=object)).astype(str)
            utility_mask = utility_mode_series.isin(["utility", "utility_only"])
            utility_ids = set(candidates_for_log.loc[utility_mask, "client_id"].astype(int).tolist())
            coverage_ids = set(pool_ids - utility_ids)
            if stage1_round1_pool_ids is None:
                stage1_round1_pool_ids = set(pool_ids)
            def _jaccard(a: Optional[set[int]], b: Optional[set[int]]) -> float:
                if not a or not b:
                    return np.nan
                return float(len(a & b) / max(1, len(a | b)))
            stage1_unique_pool_ids_so_far.update(pool_ids)
            stage1_pool_dynamics_rows.append({
                "method": method,
                "seed": seed,
                "round": rnd,
                "pool_jaccard_with_prev_round": _jaccard(stage1_prev_pool_ids, pool_ids),
                "pool_jaccard_with_round1": _jaccard(stage1_round1_pool_ids, pool_ids),
                "unique_pool_clients_so_far": int(len(stage1_unique_pool_ids_so_far)),
                "utility_slots_jaccard_with_prev_round": _jaccard(stage1_prev_utility_ids, utility_ids),
                "coverage_slots_jaccard_with_prev_round": _jaccard(stage1_prev_coverage_ids, coverage_ids),
                "pool_size": int(len(pool_ids)),
                "utility_pool_size": int(len(utility_ids)),
                "coverage_pool_size": int(len(coverage_ids)),
                "stage1_privacy_mode": str(candidates_for_log.get("stage1_privacy_mode", pd.Series(["none"])).iloc[0]),
                "stage1_coverage_policy": str(candidates_for_log.get("stage1_coverage_policy", pd.Series(["none"])).iloc[0]),
                "stage1_static_pool_reused": bool(candidates_for_log.get("stage1_static_pool_reused", pd.Series([False])).iloc[0]),
                "stage1_active_bin_dimensions": str(candidates_for_log.get("stage1_active_bin_dimensions", pd.Series([""])).iloc[0]),
                "stage1_skipped_bin_dimensions": str(candidates_for_log.get("stage1_skipped_bin_dimensions", pd.Series([""])).iloc[0]),
                "stage1_num_active_bin_dimensions": int(safe_float(candidates_for_log.get("stage1_num_active_bin_dimensions", pd.Series([0])).iloc[0], 0)),
            })
            stage1_prev_pool_ids = set(pool_ids)
            stage1_prev_utility_ids = set(utility_ids)
            stage1_prev_coverage_ids = set(coverage_ids)

        selected_repetition_before = float(np.mean(history.selection_counts[selected] / max(1, rnd - 1))) if selected else 0.0

        selected_rows.append({
            "method": method,
            "seed": seed,
            "round": rnd,
            "selected_client_ids": "|".join(map(str, selected)),
        })

        cand_log = candidates_for_log.copy()
        if "source_pool" not in cand_log.columns:
            cand_log["source_pool"] = "unknown"
        if "pool_variant" not in cand_log.columns:
            cand_log["pool_variant"] = pool_variant_for_method(method) if method in POOL_METHODS else "none"
        for _, row in cand_log.iterrows():
            stage1_privacy_mode_log = str(row.get("stage1_privacy_mode", "none"))
            stage1_sensitive_masked_log = bool(row.get(
                "stage1_sensitive_fields_masked",
                stage1_privacy_mode_log in {"coarse_bin", "no_target"},
            ))
            stage1_target_removed_log = bool(row.get(
                "stage1_target_features_removed",
                stage1_privacy_mode_log == "no_target",
            ))
            # Mask exact target/profile scalar outputs for privacy-light Stage-I
            # candidate-pool logs. The Stage-I bin columns remain available.
            if stage1_sensitive_masked_log:
                target_tail_ratio_log = np.nan
                target_std_log = np.nan
            else:
                target_tail_ratio_log = safe_float(row.get("target_tail_ratio", 0.0))
                target_std_log = safe_float(row.get("target_std", 0.0))
            candidate_rows.append({
                "method": method,
                "seed": seed,
                "round": rnd,
                "candidate_client_id": int(row["client_id"]),
                "source_pool": str(row.get("source_pool", "unknown")),
                "pool_variant": str(row.get("pool_variant", "none")),
                "combined_score": safe_float(row.get("combined_score", 0.0)),
                "full_combined_score": safe_float(row.get("full_combined_score", row.get("combined_score", 0.0))),
                "oort_like_score": safe_float(row.get("oort_like_score", np.nan), np.nan),
                "reliability_score": safe_float(row.get("reliability_score", 0.0)),
                "material_value_score": safe_float(row.get("material_value_score", 0.0)),
                "risk_score": safe_float(row.get("risk_score", 0.0)),
                "local_loss": safe_float(row.get("local_loss", 0.0)),
                "sample_size": safe_float(row.get("sample_size", 0.0)),
                "selection_freq": safe_float(row.get("selection_freq", 0.0)),
                "high_potential_score": safe_float(row.get("high_potential_score", 0.0)),
                "under_selected_score": safe_float(row.get("under_selected_score", 0.0)),
                "rare_element_ratio": safe_float(row.get("rare_element_ratio", 0.0)),
                "target_tail_ratio": target_tail_ratio_log,
                "target_std": target_std_log,
                "fedppo_score": safe_float(row.get("fedppo_score", np.nan), np.nan),
                "ghd_risk_prior": safe_float(row.get("ghd_risk_prior", np.nan), np.nan),
                "msp_prior_score": safe_float(row.get("msp_prior_score", np.nan), np.nan),
                "under_selected_prior": safe_float(row.get("under_selected_prior", np.nan), np.nan),
                "priority_raw": safe_float(row.get("priority_raw", np.nan), np.nan),
                "priority_centered": safe_float(row.get("priority_centered", np.nan), np.nan),
                "prior_score": safe_float(row.get("prior_score", np.nan), np.nan),
                "prior_logit": safe_float(row.get("prior_logit", np.nan), np.nan),
                "effective_prior_eta": safe_float(row.get("effective_prior_eta", np.nan), np.nan),
                "prior_variant": str(row.get("prior_variant", "none")),
                "stage1_readout_type": str(row.get("stage1_readout_type", "none")),
                "stage1_privacy_mode": stage1_privacy_mode_log,
                "stage1_sensitive_fields_masked": stage1_sensitive_masked_log,
                "stage1_target_features_removed": stage1_target_removed_log,
                "stage1_oort_loss_rank": safe_float(row.get("stage1_oort_loss_rank", np.nan), np.nan),
                "stage1_oort_loss_nan_filled": bool(row.get("stage1_oort_loss_nan_filled", False)),
                "stage1_oort_loss_fill_value": safe_float(row.get("stage1_oort_loss_fill_value", np.nan), np.nan),
                "is_stressed": bool(row.get("is_stressed", False)),
                "stress_type": str(row.get("stress_type", "none")),
                "actual_missing_rate": safe_float(row.get("actual_missing_rate", 0.0)),
                "lattice_missing_sample_ratio": safe_float(row.get("lattice_missing_sample_ratio", 0.0)),
                "actual_feature_noise_std": safe_float(row.get("actual_feature_noise_std", 0.0)),
                "actual_target_noise_std": safe_float(row.get("actual_target_noise_std", 0.0)),
                "target_bias": safe_float(row.get("target_bias", 0.0)),
                "stage1_profile_score": safe_float(row.get("stage1_profile_score", np.nan), np.nan),
                "stage1_anchor_score": safe_float(row.get("stage1_anchor_score", np.nan), np.nan),
                "stage1_pool_score": safe_float(row.get("stage1_pool_score", np.nan), np.nan),
                "stage1_slot_source": str(row.get("stage1_slot_source", row.get("source_pool", "none"))),
                "stage1_slot_order": safe_float(row.get("stage1_slot_order", np.nan), np.nan),
                "stage1_utility_fraction": safe_float(row.get("stage1_utility_fraction", np.nan), np.nan),
                "stage1_utility_count": safe_float(row.get("stage1_utility_count", np.nan), np.nan),
                "stage1_anchor_count": safe_float(row.get("stage1_anchor_count", np.nan), np.nan),
                "stage1_coverage_mode": str(row.get("stage1_coverage_mode", "none")),
                "stage1_coverage_policy": str(row.get("stage1_coverage_policy", "none")),
                "stage1_dimension_schedule": str(row.get("stage1_dimension_schedule", "none")),
                "stage1_dimension_order": str(row.get("stage1_dimension_order", "")),
                "stage1_bin_choice_rule": str(row.get("stage1_bin_choice_rule", "none")),
                "stage1_static_pool_round": safe_float(row.get("stage1_static_pool_round", np.nan), np.nan),
                "stage1_static_pool_reused": bool(row.get("stage1_static_pool_reused", False)),
                "stage1_deficit_dimension": str(row.get("stage1_deficit_dimension", "none")),
                "stage1_deficit_bin": safe_float(row.get("stage1_deficit_bin", np.nan), np.nan),
                "stage1_deficit_before": safe_float(row.get("stage1_deficit_before", np.nan), np.nan),
                "stage1_bin_count_before": safe_float(row.get("stage1_bin_count_before", np.nan), np.nan),
                "stage1_bin_quota": safe_float(row.get("stage1_bin_quota", np.nan), np.nan),
                "stage1_coverage_gain": safe_float(row.get("stage1_coverage_gain", np.nan), np.nan),
                "stage1_size_bin": safe_float(row.get("stage1_size_bin", np.nan), np.nan),
                "stage1_target_mean_bin": safe_float(row.get("stage1_target_mean_bin", np.nan), np.nan),
                "stage1_target_std_bin": safe_float(row.get("stage1_target_std_bin", np.nan), np.nan),
                "stage1_rare_bin": safe_float(row.get("stage1_rare_bin", np.nan), np.nan),
                "stage1_entropy_bin": safe_float(row.get("stage1_entropy_bin", np.nan), np.nan),
                "stage1_structure_bin": safe_float(row.get("stage1_structure_bin", np.nan), np.nan),
                "stage1_risk_bin": safe_float(row.get("stage1_risk_bin", np.nan), np.nan),
                "stage1_active_bin_dimensions": str(row.get("stage1_active_bin_dimensions", "")),
                "stage1_num_active_bin_dimensions": safe_float(row.get("stage1_num_active_bin_dimensions", np.nan), np.nan),
                "stage1_skipped_bin_dimensions": str(row.get("stage1_skipped_bin_dimensions", "")),
                "stage1_uses_target_features": bool(row.get("stage1_uses_target_features", stage1_privacy_mode_log != "no_target")),
                "stage1_uses_lightweight_risk_history": bool(row.get("stage1_uses_lightweight_risk_history", stage1_privacy_mode_log in {"full", "coarse_bin", "no_target"})),
                "matdpcp_metadata_mode": str(row.get("matdpcp_metadata_mode", getattr(cfg, "matdpcp_metadata_mode", "coarse_non_target_profile_plus_lightweight_risk_history"))),
            })

        # Local training selected clients.
        old_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        local_states, weights = [], []
        client_update_vecs: Dict[int, np.ndarray] = {}
        for cid in selected:
            local_state, info, update_vec, _sample_losses = local_train(model, client_datasets[cid], cfg, device)
            local_states.append(local_state)
            weights.append(int(info["n_samples"]))
            client_update_vecs[cid] = update_vec
            history.last_update_norm[cid] = float(info["update_norm"])
            history.last_local_train_loss[cid] = float(info["train_loss"])
            if prev_global_update is not None:
                history.last_update_cosine[cid] = cosine_similarity(update_vec, prev_global_update)
            else:
                history.last_update_cosine[cid] = 0.0

            # FedPPO local-model proxy score: original paper uses local accuracy on server test set;
            # here regression adaptation uses local-model validation R2 / MAE.
            tmp_model = copy.deepcopy(model).to(device)
            tmp_model.load_state_dict(local_state, strict=True)
            lm = evaluate_model(tmp_model, data.X_val, data.y_val, device, batch_size=cfg.batch_size * 4)
            history.client_val_r2_proxy[cid] = safe_float(lm["r2"], 0.0)
            history.client_val_mae_proxy[cid] = safe_float(lm["mae"], 0.0)

        global_update_vec = fedavg_aggregate(model, local_states, weights, device)
        prev_global_update = global_update_vec

        curr_val = evaluate_model(model, data.X_val, data.y_val, device, batch_size=cfg.batch_size * 4)
        curr_test = evaluate_model(model, data.X_test, data.y_test, device, batch_size=cfg.batch_size * 4)
        recent_r2_values.append(safe_float(curr_val["r2"], 0.0))
        if len(recent_r2_values) > 5:
            recent_r2_values = recent_r2_values[-5:]

        # Update history after reward calculation input is available.
        gain = safe_float(curr_val["r2"], 0.0) - safe_float(prev_val["r2"], 0.0)
        for cid in selected:
            history.selection_counts[cid] += 1
            history.historical_gain_ema[cid] = 0.8 * history.historical_gain_ema[cid] + 0.2 * gain
        # Previous local eval loss gets current profile local loss for next loss-drop proxy.
        if "local_loss" in profiles.columns:
            history.previous_local_eval_loss = profiles.sort_values("client_id")["local_loss"].values.astype(np.float32)

        # Group metrics.
        curr_group_rows: List[Dict[str, Any]] = []
        if cfg.eval_group_every > 0 and (rnd % cfg.eval_group_every == 0 or rnd == cfg.rounds):
            curr_group_rows.extend(evaluate_group_metrics(
                model, data.X_val, data.y_val, data.val_groups, device, method, seed, rnd, "val", cfg.batch_size * 4
            ))
            curr_group_rows.extend(evaluate_group_metrics(
                model, data.X_test, data.y_test, data.test_groups, device, method, seed, rnd, "test", cfg.batch_size * 4
            ))
            group_rows.extend(curr_group_rows)
        curr_worst_group_mae = worst_group_mae_from_rows(curr_group_rows, split="val") if curr_group_rows else prev_worst_group_mae

        reward = compute_round_reward(
            prev_val=prev_val,
            curr_val=curr_val,
            prev_worst_group_mae=prev_worst_group_mae,
            curr_worst_group_mae=curr_worst_group_mae,
            selected_repetition_before=selected_repetition_before,
            cfg=cfg,
        )

        ppo_info = {"ppo_actor_loss": 0.0, "ppo_critic_loss": 0.0, "ppo_entropy": 0.0, "ppo_n": 0}
        if method in POOL_PPO_METHODS and pool_ppo is not None:
            ppo_info = pool_ppo.assign_reward_and_update_if_needed(reward, rnd)
        elif (method in FEDPPO_STYLE_METHODS or method in STAGE1_PROFILE_COVER_MATFEDPPO_METHODS) and fedppo_selector is not None:
            ppo_info = fedppo_selector.assign_reward_and_update_if_needed(reward, rnd)
        logit_diag = {}
        if fedppo_selector is not None and hasattr(fedppo_selector, "last_logit_diagnostics"):
            logit_diag = dict(getattr(fedppo_selector, "last_logit_diagnostics") or {})
        ppo_rows.append({"method": method, "seed": seed, "round": rnd, "reward": reward, **ppo_info, **logit_diag})
        if fedppo_selector is not None and hasattr(fedppo_selector, "last_prior_debug_rows"):
            for dbg in getattr(fedppo_selector, "last_prior_debug_rows") or []:
                drow = dict(dbg)
                drow["seed"] = seed
                drow["round"] = rnd
                drow["method"] = method
                prior_debug_rows.append(drow)

        selection_stress_rows.append(build_selection_stress_summary_row(method, seed, rnd, profiles, selected, candidates_for_log))

        coverage = selected_set_material_coverage(profiles, selected, data.material_cluster_count)
        avg_rel = float(profiles[profiles["client_id"].isin(selected)]["reliability_score"].mean()) if selected else 0.0
        avg_risk = float(profiles[profiles["client_id"].isin(selected)]["risk_score"].mean()) if selected else 0.0
        behavior_rows.append({
            "method": method,
            "seed": seed,
            "round": rnd,
            "participation_entropy": compute_participation_entropy(history.selection_counts),
            "effective_client_number": math.exp(compute_participation_entropy(history.selection_counts)),
            "top8_client_share": top_client_share(history.selection_counts, top_k=8),
            "selected_set_material_coverage": coverage,
            "selected_set_avg_reliability": avg_rel,
            "selected_set_avg_risk": avg_risk,
        })

        round_rows.append({
            "method": method,
            "seed": seed,
            "round": rnd,
            "val_r2": curr_val["r2"],
            "val_mae": curr_val["mae"],
            "val_rmse": curr_val["rmse"],
            "test_r2": curr_test["r2"],
            "test_mae": curr_test["mae"],
            "test_rmse": curr_test["rmse"],
            "reward": reward,
            "round_seconds": time.time() - t0,
        })

        print(
            f"[Round] {method} seed={seed} r={rnd:03d} "
            f"val_r2={curr_val['r2']:.4f} val_mae={curr_val['mae']:.4f} "
            f"test_r2={curr_test['r2']:.4f} reward={reward:.4f} selected={selected}"
        )

        prev_val = curr_val
        prev_test = curr_test
        prev_worst_group_mae = curr_worst_group_mae

    return {
        "round_metrics": round_rows,
        "selected_clients": selected_rows,
        "candidate_pool": candidate_rows,
        "client_profiles": profile_rows,
        "group_metrics": group_rows,
        "selection_behavior": behavior_rows,
        "selection_stress_summary": selection_stress_rows,
        "ppo_logs": ppo_rows,
        "prior_debug": prior_debug_rows,
        "fedppo_prefilter": prefilter_rows,
        "stage1_pool_dynamics": stage1_pool_dynamics_rows,
    }


# =============================================================================
# Summaries and output
# =============================================================================



def _coverage_three_bins(values: np.ndarray, n_bins: int = 3) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.zeros(0, dtype=int)
    finite = values[np.isfinite(values)]
    fallback = float(np.nanmedian(finite)) if len(finite) else 0.0
    values = np.nan_to_num(values, nan=fallback, posinf=fallback, neginf=fallback)
    if float(np.nanstd(values)) < 1e-12:
        return np.zeros(len(values), dtype=int)
    cuts = np.unique(np.nanquantile(values, np.linspace(0.0, 1.0, int(n_bins) + 1)[1:-1]))
    if len(cuts) == 0:
        return np.zeros(len(values), dtype=int)
    return np.digitize(values, cuts, right=True).astype(int)


def _dist_from_bins(bins: np.ndarray, support: Sequence[int]) -> np.ndarray:
    bins = np.asarray(bins, dtype=int)
    support = list(map(int, support))
    if not support:
        return np.zeros(0, dtype=float)
    counts = np.asarray([np.sum(bins == b) for b in support], dtype=float)
    total = float(counts.sum())
    if total <= 0:
        return np.ones(len(support), dtype=float) / float(len(support))
    return counts / total


def _entropy_norm(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    if len(p) <= 1:
        return 0.0
    return float(-(p * np.log(p + 1e-12)).sum() / math.log(len(p) + 1e-12))


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if len(p) == 0 or len(q) == 0 or len(p) != len(q):
        return np.nan
    p = p / max(float(p.sum()), 1e-12)
    q = q / max(float(q.sum()), 1e-12)
    m = 0.5 * (p + q)
    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float((a[mask] * np.log((a[mask] + 1e-12) / (b[mask] + 1e-12))).sum())
    return float(0.5 * _kl(p, m) + 0.5 * _kl(q, m))


def compute_profile_coverage_outputs(output_dir: Path) -> None:
    """Compute selected-client material-profile coverage diagnostics.

    This postprocess uses selected_clients.csv and client_profiles.csv, so it can
    compare Random-K, Oort, FedPPO-Reg, MatDPCP-NT, and the profile-stratified
    baseline under the same profile-bin definitions. It does not change training.
    """
    selected_fp = output_dir / "selected_clients.csv"
    profiles_fp = output_dir / "client_profiles.csv"
    if not selected_fp.exists() or not profiles_fp.exists():
        return
    try:
        selected_df = add_method_alias_columns(pd.read_csv(selected_fp))
        profiles_df = add_method_alias_columns(pd.read_csv(profiles_fp))
    except Exception:
        return
    if selected_df.empty or profiles_df.empty:
        return

    # Optional dominant composition cluster from partition audit.
    comp_maps: Dict[int, Dict[int, int]] = {}
    part_fp = output_dir / "partition_audit.csv"
    if part_fp.exists() and part_fp.stat().st_size > 0:
        try:
            part = pd.read_csv(part_fp)
            for _, row in part.iterrows():
                seed = int(row.get("seed", -1))
                cid = int(row.get("client_id", -1))
                dist_raw = row.get("client_composition_distribution", "")
                comp = -1
                try:
                    vals = json.loads(dist_raw) if isinstance(dist_raw, str) else []
                    if vals:
                        comp = int(np.argmax(np.asarray(vals, dtype=float)))
                except Exception:
                    comp = -1
                comp_maps.setdefault(seed, {})[cid] = comp
        except Exception:
            comp_maps = {}

    rows: List[Dict[str, Any]] = []
    freq_rows: List[Dict[str, Any]] = []
    for _, sel_row in selected_df.iterrows():
        method_internal = str(sel_row.get("method_internal", sel_row.get("method", "")))
        seed = int(sel_row.get("seed", -1))
        rnd = int(sel_row.get("round", -1))
        id_text = str(sel_row.get("selected_client_ids", ""))
        selected_ids = [int(x) for x in id_text.split("|") if str(x).strip().isdigit()]
        pf = profiles_df[
            (profiles_df["method_internal"].astype(str) == method_internal)
            & (profiles_df["seed"].astype(int) == seed)
            & (profiles_df["round"].astype(int) == rnd)
        ].copy()
        if pf.empty or not selected_ids:
            continue

        # Reconstruct no-target profile bins from all clients in this round.
        dim_to_bins: Dict[str, np.ndarray] = {}
        cid_arr = pf["client_id"].astype(int).to_numpy()
        dim_to_bins["size"] = _coverage_three_bins(pd.to_numeric(pf.get("sample_size", 0.0), errors="coerce").to_numpy(dtype=float))
        dim_to_bins["rare"] = _coverage_three_bins(pd.to_numeric(pf.get("rare_element_ratio", 0.0), errors="coerce").to_numpy(dtype=float))
        dim_to_bins["entropy"] = _coverage_three_bins(pd.to_numeric(pf.get("material_cluster_entropy", 0.0), errors="coerce").to_numpy(dtype=float))
        struct_cols = [c for c in pf.columns if c.startswith("structure_mean_") or c.startswith("structure_var_")]
        if struct_cols:
            struct_anchor = np.nanmean(np.abs(pf[struct_cols].to_numpy(dtype=float)), axis=1)
        else:
            struct_anchor = np.zeros(len(pf), dtype=float)
        dim_to_bins["structure"] = _coverage_three_bins(struct_anchor)
        comp_map = comp_maps.get(seed, {})
        if comp_map:
            dim_to_bins["composition"] = np.asarray([int(comp_map.get(int(cid), -1)) for cid in cid_arr], dtype=int)

        selected_mask = np.isin(cid_arr, np.asarray(selected_ids, dtype=int))
        for dim, bins in dim_to_bins.items():
            if len(bins) != len(pf):
                continue
            support = sorted([int(x) for x in np.unique(bins) if int(x) >= 0])
            if len(support) < 2:
                continue
            p_all = _dist_from_bins(bins, support)
            p_sel = _dist_from_bins(bins[selected_mask], support)
            rows.append({
                "method": method_internal,
                "seed": seed,
                "round": rnd,
                "profile_dimension": dim,
                "coverage_gap_l1_half": float(0.5 * np.abs(p_sel - p_all).sum()),
                "profile_jsd": _jsd(p_sel, p_all),
                "selected_profile_entropy": _entropy_norm(p_sel),
                "all_profile_entropy": _entropy_norm(p_all),
                "selected_unique_bins": int(np.sum(p_sel > 0)),
                "all_unique_bins": int(np.sum(p_all > 0)),
                "selected_profile_distribution": json.dumps({str(b): float(v) for b, v in zip(support, p_sel)}, ensure_ascii=False),
                "all_profile_distribution": json.dumps({str(b): float(v) for b, v in zip(support, p_all)}, ensure_ascii=False),
            })
            for b, ps, pa in zip(support, p_sel, p_all):
                freq_rows.append({
                    "method": method_internal,
                    "seed": seed,
                    "round": rnd,
                    "profile_dimension": dim,
                    "profile_bin": int(b),
                    "selected_bin_frequency": float(ps),
                    "all_bin_frequency": float(pa),
                    "frequency_gap_selected_minus_all": float(ps - pa),
                    "selected_bin_count": int(np.sum(bins[selected_mask] == int(b))),
                    "all_bin_count": int(np.sum(bins == int(b))),
                })

    if not rows:
        return
    detail = add_method_alias_columns(pd.DataFrame(rows))
    detail.to_csv(output_dir / "profile_coverage_metrics.csv", index=False)

    numeric_cols = [
        "coverage_gap_l1_half", "profile_jsd", "selected_profile_entropy",
        "all_profile_entropy", "selected_unique_bins", "all_unique_bins",
    ]
    by_seed = (
        detail
        .groupby(["method_internal", "method", "paper_method", "method_role", "seed", "profile_dimension"], dropna=False)[numeric_cols]
        .mean()
        .reset_index()
    )
    by_seed.to_csv(output_dir / "profile_coverage_by_seed.csv", index=False)

    mean_rows: List[Dict[str, Any]] = []
    for keys, df in by_seed.groupby(["method_internal", "method", "paper_method", "method_role", "profile_dimension"], dropna=False):
        method_internal, method, paper_method, role, dim = keys
        row: Dict[str, Any] = {
            "method_internal": method_internal,
            "method": method,
            "paper_method": paper_method,
            "method_role": role,
            "profile_dimension": dim,
        }
        for c in numeric_cols:
            vals = pd.to_numeric(df[c], errors="coerce").dropna()
            row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{c}_std"] = float(vals.std(ddof=0)) if len(vals) > 1 else 0.0
            row[f"{c}_mean_std"] = f"{row[f'{c}_mean']:.6f} ± {row[f'{c}_std']:.6f}" if np.isfinite(row[f"{c}_mean"]) else ""
        mean_rows.append(row)
    pd.DataFrame(mean_rows).to_csv(output_dir / "profile_coverage_mean_std.csv", index=False)

    if freq_rows:
        freq_detail = add_method_alias_columns(pd.DataFrame(freq_rows))
        freq_detail.to_csv(output_dir / "profile_bin_selected_frequency.csv", index=False)
        freq_numeric = [
            "selected_bin_frequency", "all_bin_frequency",
            "frequency_gap_selected_minus_all", "selected_bin_count", "all_bin_count",
        ]
        freq_by_seed = (
            freq_detail
            .groupby(["method_internal", "method", "paper_method", "method_role", "seed", "profile_dimension", "profile_bin"], dropna=False)[freq_numeric]
            .mean()
            .reset_index()
        )
        freq_by_seed.to_csv(output_dir / "profile_bin_selected_frequency_by_seed.csv", index=False)
        freq_mean_rows: List[Dict[str, Any]] = []
        for keys, df in freq_by_seed.groupby(["method_internal", "method", "paper_method", "method_role", "profile_dimension", "profile_bin"], dropna=False):
            method_internal, method, paper_method, role, dim, b = keys
            row: Dict[str, Any] = {
                "method_internal": method_internal,
                "method": method,
                "paper_method": paper_method,
                "method_role": role,
                "profile_dimension": dim,
                "profile_bin": b,
            }
            for c in freq_numeric:
                vals = pd.to_numeric(df[c], errors="coerce").dropna()
                row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
                row[f"{c}_std"] = float(vals.std(ddof=0)) if len(vals) > 1 else 0.0
                row[f"{c}_mean_std"] = f"{row[f'{c}_mean']:.6f} ± {row[f'{c}_std']:.6f}" if np.isfinite(row[f"{c}_mean"]) else ""
            freq_mean_rows.append(row)
        pd.DataFrame(freq_mean_rows).to_csv(output_dir / "profile_bin_selected_frequency_mean_std.csv", index=False)


def compute_paired_comparison_outputs(output_dir: Path, reference_method: str = "stage1_notarget_random") -> None:
    """Write per-seed paired differences against MatDPCP-NT.

    Differences are reported as reference minus baseline.  The column
    advantage_ref_over_baseline is positive when the reference is better,
    using higher-is-better or lower-is-better direction depending on the metric.
    """
    summary_fp = output_dir / "summary_by_seed.csv"
    sel_fp = output_dir / "selection_summary.csv"
    if not summary_fp.exists() or summary_fp.stat().st_size == 0:
        return
    try:
        summary = add_method_alias_columns(pd.read_csv(summary_fp))
    except Exception:
        return
    if summary.empty or "method_internal" not in summary.columns:
        return

    # Add seed-level selection/risk behavior from round-level selection summary.
    if sel_fp.exists() and sel_fp.stat().st_size > 0:
        try:
            sel = add_method_alias_columns(pd.read_csv(sel_fp))
            sel_numeric = [
                c for c in [
                    "selected_stressed_ratio", "selected_risk_score",
                    "selected_risk_score_mean", "pool_stressed_ratio", "pool_risk_score",
                    "pool_risk_score_mean",
                ] if c in sel.columns
            ]
            if sel_numeric:
                sel_seed = (
                    sel.groupby(["method_internal", "seed"], dropna=False)[sel_numeric]
                    .mean()
                    .reset_index()
                )
                for c in sel_numeric:
                    if c not in summary.columns:
                        summary = summary.merge(
                            sel_seed[["method_internal", "seed", c]],
                            on=["method_internal", "seed"],
                            how="left",
                        )
        except Exception:
            pass

    metric_direction = {
        "final_test_r2": "higher",
        "auc_test_r2": "higher",
        "last10_test_r2": "higher",
        "final_test_mae": "lower",
        "tail_mae": "lower",
        "worst_group_mae": "lower",
        "selected_stressed_ratio": "lower",
        "selected_risk_score": "lower",
        "selected_risk_score_mean": "lower",
    }
    metrics = [m for m in metric_direction if m in summary.columns]
    if not metrics:
        return

    rows: List[Dict[str, Any]] = []
    ref = summary[summary["method_internal"].astype(str) == str(reference_method)].copy()
    if ref.empty:
        return
    ref_by_seed = {int(r["seed"]): r for _, r in ref.iterrows()}
    for _, brow in summary.iterrows():
        base_method = str(brow.get("method_internal", ""))
        if base_method == str(reference_method):
            continue
        seed = int(brow.get("seed", -1))
        if seed not in ref_by_seed:
            continue
        rrow = ref_by_seed[seed]
        for m in metrics:
            rv = safe_float(rrow.get(m, np.nan), np.nan)
            bv = safe_float(brow.get(m, np.nan), np.nan)
            if not (np.isfinite(rv) and np.isfinite(bv)):
                continue
            diff = float(rv - bv)
            direction = metric_direction[m]
            advantage = diff if direction == "higher" else -diff
            rows.append({
                "reference_method_internal": str(reference_method),
                "reference_paper_method": paper_method_name(str(reference_method)),
                "baseline_method_internal": base_method,
                "baseline_method": method_alias(base_method),
                "baseline_paper_method": paper_method_name(base_method),
                "seed": seed,
                "metric": m,
                "direction": direction,
                "reference_value": rv,
                "baseline_value": bv,
                "diff_ref_minus_baseline": diff,
                "advantage_ref_over_baseline": float(advantage),
            })
    if not rows:
        return
    paired = pd.DataFrame(rows)
    paired.to_csv(output_dir / "paired_comparison_by_seed.csv", index=False)

    mean_rows: List[Dict[str, Any]] = []
    for keys, df in paired.groupby(["baseline_method_internal", "baseline_method", "baseline_paper_method", "metric", "direction"], dropna=False):
        bmi, bm, bpm, metric, direction = keys
        vals = pd.to_numeric(df["advantage_ref_over_baseline"], errors="coerce").dropna()
        diffs = pd.to_numeric(df["diff_ref_minus_baseline"], errors="coerce").dropna()
        mean_rows.append({
            "reference_method_internal": str(reference_method),
            "reference_paper_method": paper_method_name(str(reference_method)),
            "baseline_method_internal": bmi,
            "baseline_method": bm,
            "baseline_paper_method": bpm,
            "metric": metric,
            "direction": direction,
            "n_seeds": int(len(vals)),
            "diff_ref_minus_baseline_mean": float(diffs.mean()) if len(diffs) else np.nan,
            "diff_ref_minus_baseline_std": float(diffs.std(ddof=0)) if len(diffs) > 1 else 0.0,
            "advantage_ref_over_baseline_mean": float(vals.mean()) if len(vals) else np.nan,
            "advantage_ref_over_baseline_std": float(vals.std(ddof=0)) if len(vals) > 1 else 0.0,
            "num_seeds_reference_better": int((vals > 0).sum()),
            "num_seeds_reference_worse": int((vals < 0).sum()),
            "num_seeds_tie": int((np.isclose(vals, 0.0)).sum()),
        })
    pd.DataFrame(mean_rows).to_csv(output_dir / "paired_comparison_mean_std.csv", index=False)


def summarize_outputs(output_dir: Path) -> None:
    round_fp = output_dir / "round_metrics.csv"
    group_fp = output_dir / "group_metrics.csv"
    if not round_fp.exists():
        return
    rounds = add_method_alias_columns(pd.read_csv(round_fp))
    groups = add_method_alias_columns(pd.read_csv(group_fp)) if group_fp.exists() and group_fp.stat().st_size > 0 else pd.DataFrame()
    trapz_fn = getattr(np, "trapezoid", np.trapz)

    summary_rows: List[Dict[str, Any]] = []
    for (method_internal, seed), df in rounds.groupby(["method_internal", "seed"]):
        method = method_alias(method_internal)
        df = df.sort_values("round").reset_index(drop=True)
        final = df.iloc[-1]
        denom = max(1.0, float(df["round"].max() - df["round"].min()))

        if len(df) > 1:
            r2_auc_val = float(trapz_fn(df["val_r2"].values, df["round"].values) / denom)
            r2_auc_test = float(trapz_fn(df["test_r2"].values, df["round"].values) / denom)
            mae_auc_val = float(trapz_fn(df["val_mae"].values, df["round"].values) / denom)
            mae_auc_test = float(trapz_fn(df["test_mae"].values, df["round"].values) / denom)
        else:
            r2_auc_val = float(final["val_r2"])
            r2_auc_test = float(final["test_r2"])
            mae_auc_val = float(final["val_mae"])
            mae_auc_test = float(final["test_mae"])

        last10 = df.tail(min(10, len(df)))
        best_idx = int(df["val_r2"].astype(float).idxmax())
        best = df.loc[best_idx]

        worst_group_mae = np.nan
        rare_mae = np.nan
        tail_mae = np.nan
        if not groups.empty:
            gf = groups[
                (groups["method_internal"] == method_internal)
                & (groups["seed"] == seed)
                & (groups["round"] == final["round"])
                & (groups["split"] == "test")
            ]
            if len(gf):
                worst_group_mae = float(gf["group_mae"].max())
                rare = gf[(gf["group_type"] == "rare_element") & (gf["group_id"] == 1)]
                if len(rare):
                    rare_mae = float(rare["group_mae"].iloc[0])
                tail = gf[(gf["group_type"] == "target_tail") & (gf["group_id"].isin([1, 2]))]
                if len(tail):
                    weights = np.maximum(1.0, tail["n_samples"].values.astype(float))
                    tail_mae = float(np.average(tail["group_mae"].values.astype(float), weights=weights))

        row = {
            "method_internal": method_internal,
            "method": method,
            "paper_method": paper_method_name(method_internal),
            "method_role": method_role(method_internal),
            "seed": seed,
            "final_val_r2": float(final["val_r2"]),
            "final_test_r2": float(final["test_r2"]),
            "final_val_mae": float(final["val_mae"]),
            "final_test_mae": float(final["test_mae"]),
            "final_val_rmse": float(final["val_rmse"]),
            "final_test_rmse": float(final["test_rmse"]),
            "last10_val_r2": float(last10["val_r2"].mean()),
            "last10_test_r2": float(last10["test_r2"].mean()),
            "best_val_r2": float(best["val_r2"]),
            "best_val_round": int(best["round"]),
            "test_r2_at_best_val": float(best["test_r2"]),
            "r2_auc_val": r2_auc_val,
            "r2_auc_test": r2_auc_test,
            "auc_val_r2": r2_auc_val,
            "auc_test_r2": r2_auc_test,
            "mae_auc_val": mae_auc_val,
            "mae_auc_test": mae_auc_test,
            "auc_val_mae": mae_auc_val,
            "auc_test_mae": mae_auc_test,
            "worst_group_mae": worst_group_mae,
            "rare_mae": rare_mae,
            "tail_mae": tail_mae,
        }
        # Backward-compatible aliases for older analysis scripts. The explicit val/test columns above are authoritative.
        row["final_r2"] = row["final_test_r2"]
        row["final_mae"] = row["final_test_mae"]
        row["final_rmse"] = row["final_test_rmse"]
        row["r2_auc"] = row["r2_auc_val"]
        row["mae_auc"] = row["mae_auc_val"]
        summary_rows.append(row)

    summary_by_seed = pd.DataFrame(summary_rows)
    summary_by_seed.to_csv(output_dir / "summary_by_seed.csv", index=False)

    numeric_cols = [c for c in summary_by_seed.columns if c not in {"method_internal", "method", "paper_method", "method_role", "seed"}]
    mean_rows: List[Dict[str, Any]] = []
    for (method_internal, method, paper_method, role), df in summary_by_seed.groupby(["method_internal", "method", "paper_method", "method_role"]):
        row: Dict[str, Any] = {"method_internal": method_internal, "method": method, "paper_method": paper_method, "method_role": role}
        for c in numeric_cols:
            row[f"{c}_mean"] = float(df[c].mean())
            row[f"{c}_std"] = float(df[c].std(ddof=0)) if len(df) > 1 else 0.0
            row[f"{c}_mean_std"] = f"{row[f'{c}_mean']:.6f} ± {row[f'{c}_std']:.6f}"
        mean_rows.append(row)
    pd.DataFrame(mean_rows).to_csv(output_dir / "summary_mean_std.csv", index=False)


def run_experiment(cfg: ExperimentConfig) -> None:
    device = resolve_device(cfg.device)
    out_dir = Path(cfg.output_dir)
    ensure_dir(out_dir)
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)
    print(f"[Config] output_dir={out_dir}")
    print(f"[Config] device={device}")
    print(f"[Config] methods={cfg.methods}")
    print(f"[Config] seeds={cfg.seeds}")

    all_logs: Dict[str, List[Dict[str, Any]]] = {
        "round_metrics": [],
        "selected_clients": [],
        "candidate_pool": [],
        "client_profiles": [],
        "group_metrics": [],
        "selection_behavior": [],
        "selection_stress_summary": [],
        "ppo_logs": [],
        "prior_debug": [],
        "fedppo_prefilter": [],
        "stage1_pool_dynamics": [],
        "stress_plan": [],
        "partition_audit": [],
    }

    for seed in cfg.seeds:
        print(f"\n========== Preparing data for seed={seed} ==========")
        data = prepare_data(cfg, seed)
        # Seed-level audit logs independent of method.
        all_logs["stress_plan"].extend(list(data.stress_plan.values()))
        all_logs["partition_audit"].extend(list(data.partition_audit_rows))
        with open(out_dir / f"partition_audit_summary_seed_{seed}.json", "w", encoding="utf-8") as f:
            json.dump(data.partition_audit_summary, f, indent=2, ensure_ascii=False)
        pd.DataFrame(list(data.stress_plan.values())).to_csv(out_dir / f"stress_plan_seed_{seed}.csv", index=False)
        pd.DataFrame(data.partition_audit_rows).to_csv(out_dir / f"partition_audit_seed_{seed}.csv", index=False)

        static_msp = compute_static_msp(data, cfg)
        static_msp.to_csv(out_dir / f"static_msp_seed_{seed}.csv", index=False)

        for method in cfg.methods:
            logs = run_single_method(method, data, static_msp, cfg, seed, device)
            for k, rows in logs.items():
                all_logs[k].extend(rows)

            # Incremental save after each method, useful for long runs.
            for name, rows in all_logs.items():
                if rows:
                    add_method_alias_columns(pd.DataFrame(rows)).to_csv(out_dir / f"{name}.csv", index=False)
            summarize_outputs(out_dir)
            postprocess_selection_stress_overlap(out_dir)
            write_selection_summary_alias(out_dir)

    # Final save.
    required_names = [
        "round_metrics", "selected_clients", "candidate_pool", "client_profiles", "group_metrics",
        "selection_behavior", "selection_stress_summary", "ppo_logs", "prior_debug",
        "fedppo_prefilter", "stage1_pool_dynamics", "stress_plan", "partition_audit",
    ]
    for name in required_names:
        rows = all_logs.get(name, [])
        add_method_alias_columns(pd.DataFrame(rows)).to_csv(out_dir / f"{name}.csv", index=False)
    summarize_outputs(out_dir)
    postprocess_selection_stress_overlap(out_dir)
    write_selection_summary_alias(out_dir)
    compute_profile_coverage_outputs(out_dir)
    compute_paired_comparison_outputs(out_dir)
    print(f"\n[Done] Results saved to: {out_dir.resolve()}")
    print("[Done] Required core files:")
    for fp in [
        "round_metrics.csv",
        "selected_clients.csv",
        "candidate_pool.csv",
        "client_profiles.csv",
        "group_metrics.csv",
        "summary_by_seed.csv",
        "summary_mean_std.csv",
        "prior_debug.csv",
        "stress_plan.csv",
        "partition_audit.csv",
        "selection_stress_summary.csv",
        "selection_summary.csv",
        "stage1_pool_dynamics.csv",
        "profile_coverage_metrics.csv",
        "profile_coverage_by_seed.csv",
        "profile_coverage_mean_std.csv",
        "profile_bin_selected_frequency.csv",
        "profile_bin_selected_frequency_by_seed.csv",
        "profile_bin_selected_frequency_mean_std.csv",
        "paired_comparison_by_seed.csv",
        "paired_comparison_mean_std.csv",
    ]:
        print(f"  - {out_dir / fp}")


# =============================================================================
# CLI
# =============================================================================


def parse_bool(x: str) -> bool:
    if isinstance(x, bool):
        return x
    x = x.lower().strip()
    if x in {"1", "true", "yes", "y", "on"}:
        return True
    if x in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {x}")


def parse_args() -> ExperimentConfig:
    p = argparse.ArgumentParser(description="Standalone GHD+MSP+PPO materials FL pilot")
    p.add_argument("--data_dir", type=str, default="./data/mate_data")
    p.add_argument("--output_dir", type=str, default="./outputs/ghd_msp_pilot")
    p.add_argument("--mode", type=str, default="debug", choices=["debug", "pilot", "full"])
    p.add_argument("--methods", type=str, nargs="+", default=["fedppo_adapted,matfedppo_fixed_prior_eta010,matfedppo_fixed_prior_eta015,matfedppo_fixed_prior_eta020,matfedppo_fixed_prior_eta025"])
    p.add_argument("--seeds", type=str, default="2025")
    p.add_argument("--max_files", type=int, default=None)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--num_samples", type=int, default=None, help="Alias for --max_samples")
    p.add_argument("--num_clients", type=int, default=None)
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--clients_per_round", type=int, default=None, help="Alias for --K")
    p.add_argument("--M", type=int, default=None)
    p.add_argument("--candidate_pool_size", type=int, default=None, help="Alias for --M")
    p.add_argument("--partition", type=str, default=None, help="Compatibility argument; stress flags still control the actual partition")
    p.add_argument("--dirichlet_alpha", type=float, default=None, help="Dirichlet alpha for quantity imbalance when --quantity_imbalance true")
    p.add_argument("--alpha", type=float, default=None, help="Alias for --dirichlet_alpha")
    p.add_argument("--label_bins", type=int, default=None, help="Alias for target bins")
    p.add_argument("--structure_bins", type=int, default=None, help="Alias for structure clusters/bins")
    p.add_argument("--min_client_size", type=int, default=None, help="Compatibility audit argument; current hard minimum remains 5 unless code is changed")
    p.add_argument("--local_epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--eval_batch_size", type=int, default=None, help="Compatibility argument; eval uses batch_size*4 in this script")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--local_lr", type=float, default=None, help="Alias for --lr")
    p.add_argument("--hidden_dim", type=int, default=None, help="Compatibility argument; MaterialMLP hidden dims are fixed in this script")
    p.add_argument("--actor_hidden_dim", type=int, default=None, help="Alias for PPO hidden_dim")
    p.add_argument("--actor_lr", type=float, default=None, help="Alias for PPO actor_lr")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--target_col", type=str, default=None, help="Target column. For JARVIS use primary_target_value or formation_energy_peratom; if omitted, auto fallback is used.")

    # Stress switches.
    p.add_argument("--composition_skew", type=parse_bool, default=True)
    p.add_argument("--structure_skew", type=parse_bool, default=True)
    p.add_argument("--target_skew", type=parse_bool, default=True)
    p.add_argument("--quantity_imbalance", type=parse_bool, default=True)
    p.add_argument("--missingness", type=parse_bool, default=True)
    p.add_argument("--target_noise", type=parse_bool, default=True)
    p.add_argument("--feature_noise", type=parse_bool, default=True)
    p.add_argument("--target_bias", type=parse_bool, default=False)
    p.add_argument("--stressed_client_ratio", type=float, default=0.30)
    p.add_argument("--missing_rate", type=float, default=0.05)
    p.add_argument("--lattice_modality_missing_rate", type=float, default=0.0)
    p.add_argument("--target_noise_std_ratio", type=float, default=0.15)
    p.add_argument("--target_bias_std_ratio", type=float, default=0.0)
    p.add_argument("--feature_noise_std_ratio", type=float, default=0.05)

    # FedPPO adapter controls.
    p.add_argument("--fedppo_prefilter", type=parse_bool, default=True)
    p.add_argument("--fedppo_tau", type=float, default=0.50)
    p.add_argument("--fedppo_cluster_count", type=int, default=3)
    p.add_argument("--fedppo_pca_dim", type=int, default=8)

    # PPO controls.
    p.add_argument("--ppo_update_interval", type=int, default=5)
    p.add_argument("--ppo_update_epochs", type=int, default=4)
    p.add_argument("--ppo_gamma", type=float, default=0.80)

    # MatFedPPO-Lite controls.
    p.add_argument("--reward_mode", type=str, default="lite", choices=["lite", "v0"])
    p.add_argument("--reward_mae_penalty", type=float, default=0.20)
    p.add_argument("--prior_lambda", type=float, default=0.35)
    p.add_argument("--prior_eta", type=float, default=1.00)
    p.add_argument("--prior_beta_risk", type=float, default=0.25)
    p.add_argument("--prior_gamma_under", type=float, default=0.05)

    # MatDPCP Stage-I controls.
    p.add_argument("--stage1_utility_fraction", type=float, default=0.45, help="Fraction of Stage-I pool slots used by profile-utility ranking before coverage filling")

    args = p.parse_args()

    cfg = ExperimentConfig()
    cfg.data_dir = args.data_dir
    cfg.output_dir = args.output_dir
    cfg.mode = args.mode
    cli_method_aliases = {
        "fedppo_regression": "fedppo_adapted",
        "ghd_msp_space_random": "pool_random",
        "matfedppo_lite": "matfedppo_fixed_prior_eta015",
        "stage1_profile7_cover8_matfedppo": "stage1_profile7_cover8_matfedppo_eta015",
        "stage1_oort": "stage1_profile7_cover8_oort",
        "stage1_profile7_cover8_loss": "stage1_profile7_cover8_oort",
        "profile_stratified_random": "stage1_notarget_stratified_random",
        "profile_stratified_randompool": "stage1_notarget_stratified_random",
        "utility_only": "stage1_notarget_utility_only_random",
        "coverage_only": "stage1_notarget_coverage_only_random",
        "risk_free_nt": "stage1_notarget_norisk_random",
        "risk_free_matdpcp_nt": "stage1_notarget_norisk_random",
        "matdpcp_nt_norisk": "stage1_notarget_norisk_random",
        "profile_flpool": "profile_flpool_random",
        "facilitylocationpool": "profile_flpool_random",
        "facility_location_pool": "profile_flpool_random",
        "profile_clusteredpool": "profile_clusteredpool_random",
        "clusteredpool": "profile_clusteredpool_random",
        "oortpool_stoch": "oort_pool_random",
        "oort_pool_stoch": "oort_pool_random",
        "losspool_stoch": "oort_pool_random",
        "loss_pool_stoch": "oort_pool_random",
    }
    method_tokens: List[str] = []
    for token in args.methods:
        method_tokens.extend([m.strip() for m in str(token).split(",") if m.strip()])
    cfg.methods = [cli_method_aliases.get(m, m) for m in method_tokens]
    cfg.seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cfg.K = int(args.clients_per_round) if args.clients_per_round is not None else int(args.K)
    cfg.batch_size = int(args.batch_size)
    cfg.lr = float(args.local_lr) if args.local_lr is not None else float(args.lr)
    if args.actor_hidden_dim is not None:
        cfg.ppo.hidden_dim = int(args.actor_hidden_dim)
    if args.actor_lr is not None:
        cfg.ppo.actor_lr = float(args.actor_lr)
    cfg.device = args.device
    if args.target_col is not None:
        cfg.target_col = str(args.target_col)
    if args.alpha is not None:
        cfg.dirichlet_alpha = float(args.alpha)
    elif args.dirichlet_alpha is not None:
        cfg.dirichlet_alpha = float(args.dirichlet_alpha)
    else:
        cfg.dirichlet_alpha = float(getattr(cfg, "dirichlet_alpha", 0.7))
    if args.label_bins is not None:
        cfg.n_target_bins = int(args.label_bins)
    if args.structure_bins is not None:
        cfg.n_structure_clusters = int(args.structure_bins)
    cfg.fedppo_prefilter = bool(args.fedppo_prefilter)
    cfg.fedppo_tau = float(args.fedppo_tau)
    cfg.fedppo_cluster_count = int(args.fedppo_cluster_count)
    cfg.fedppo_pca_dim = int(args.fedppo_pca_dim)
    cfg.ppo.update_interval = int(args.ppo_update_interval)
    cfg.ppo.update_epochs = int(args.ppo_update_epochs)
    cfg.ppo.gamma = float(args.ppo_gamma)
    cfg.reward_mode = str(args.reward_mode)
    cfg.reward_mae_penalty = float(args.reward_mae_penalty)
    cfg.prior_lambda = float(args.prior_lambda)
    cfg.prior_eta = float(args.prior_eta)
    cfg.prior_beta_risk = float(args.prior_beta_risk)
    cfg.prior_gamma_under = float(args.prior_gamma_under)
    cfg.stage1_utility_fraction = float(args.stage1_utility_fraction)
    cfg.matdpcp_metadata_mode = "coarse_non_target_profile_plus_lightweight_risk_history"

    # Mode defaults.
    if cfg.mode == "debug":
        cfg.max_files = 1 if args.max_files is None else args.max_files
        cfg.max_samples = 8000 if args.max_samples is None else args.max_samples
        cfg.num_clients = 30 if args.num_clients is None else args.num_clients
        cfg.rounds = 5 if args.rounds is None else args.rounds
        cfg.M = 20 if args.M is None else args.M
        cfg.local_epochs = 1 if args.local_epochs is None else args.local_epochs
        if args.seeds == "2025":
            cfg.seeds = [2025]
    elif cfg.mode == "pilot":
        cfg.max_files = 5 if args.max_files is None else args.max_files
        cfg.max_samples = args.max_samples
        cfg.num_clients = 60 if args.num_clients is None else args.num_clients
        cfg.rounds = 50 if args.rounds is None else args.rounds
        cfg.M = 30 if args.M is None else args.M
        cfg.local_epochs = 5 if args.local_epochs is None else args.local_epochs
        if args.seeds == "2025":
            cfg.seeds = [2025, 8888, 6666]
    else:
        cfg.max_files = 5 if args.max_files is None else args.max_files
        cfg.max_samples = args.max_samples
        cfg.num_clients = 85 if args.num_clients is None else args.num_clients
        cfg.rounds = 100 if args.rounds is None else args.rounds
        cfg.M = 40 if args.M is None else args.M
        cfg.local_epochs = 5 if args.local_epochs is None else args.local_epochs

    if args.num_samples is not None:
        cfg.max_samples = int(args.num_samples)
    if args.candidate_pool_size is not None:
        cfg.M = int(args.candidate_pool_size)

    cfg.stress = StressConfig(
        composition_skew=bool(args.composition_skew),
        structure_skew=bool(args.structure_skew),
        target_skew=bool(args.target_skew),
        quantity_imbalance=bool(args.quantity_imbalance),
        missingness=bool(args.missingness),
        target_noise=bool(args.target_noise),
        feature_noise=bool(args.feature_noise),
        target_bias=bool(args.target_bias),
        stressed_client_ratio=float(args.stressed_client_ratio),
        missing_rate=float(args.missing_rate),
        lattice_modality_missing_rate=float(args.lattice_modality_missing_rate),
        target_noise_std_ratio=float(args.target_noise_std_ratio),
        target_bias_std_ratio=float(args.target_bias_std_ratio),
        feature_noise_std_ratio=float(args.feature_noise_std_ratio),
    )

    valid_methods = {"random_k", "top_loss_oort", "fedppo_adapted", "fedrlcs_adapted", "favor_adapted"} | FEDPPO_PRIOR_METHODS | POOL_METHODS | STAGE1_PROFILE_COVER_METHODS | EXTERNAL_CANDIDATE_POOL_METHODS
    unknown = [m for m in cfg.methods if m not in valid_methods]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}. Valid methods: {sorted(valid_methods)}")

    if cfg.M < cfg.K:
        raise ValueError(f"candidate pool M must be >= K, got M={cfg.M}, K={cfg.K}")
    return cfg


if __name__ == "__main__":
    cfg_ = parse_args()
    run_experiment(cfg_)
