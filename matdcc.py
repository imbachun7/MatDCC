"""MatDCC candidate-space construction (paper Sections 2.1--2.3).

Standalone NumPy implementation; no dataset, PyTorch or legacy-engine imports.
Inputs are client summaries, not raw examples or exact target statistics.
Training, local loss evaluation and FedAvg are the caller's responsibility.
"""
from dataclasses import dataclass
import numpy as np


def normalize(values):
    """Min-max normalization; constants map to zero (1e-12 stabilization)."""
    x = np.asarray(values, dtype=float)
    span = np.ptp(x)
    return np.zeros_like(x) if span < 1e-12 else (x - x.min()) / (span + 1e-12)


def quantile_bins(values, count=3):
    """Unique quantile cuts, right-closed bins; repeated cuts collapse."""
    x = np.asarray(values, dtype=float)
    if np.std(x) < 1e-12:
        return np.zeros(len(x), dtype=int)
    cuts = np.unique(np.quantile(x, np.linspace(0, 1, count + 1)[1:-1]))
    return np.digitize(x, cuts, right=True)


@dataclass(frozen=True)
class MatDCCConfig:
    pool_size: int = 15
    clients_per_round: int = 5
    utility_fraction: float = 0.45
    bins: int = 3
    # Order: size, rare occurrence, material-cluster entropy, structure.
    utility_weights: tuple = (0.20, 0.30, 0.35, 0.15)
    # Order: missing rate, loss std, latest update norm, inverse historical gain.
    risk_weights: tuple = (0.35, 0.25, 0.20, 0.20)
    # Order: under-selection, profile utility, risk-bin penalty.
    anchor_weights: tuple = (0.55, 0.35, 0.10)
    coverage_adjustment: float = 0.02
    coverage_weight: float = 0.05
    history_beta: float = 0.8

    def __post_init__(self):
        if not (1 <= self.clients_per_round <= self.pool_size):
            raise ValueError('Require 1 <= clients_per_round <= pool_size')
        if self.bins < 2 or not isinstance(self.bins, int):
            raise ValueError('bins must be an integer >= 2')
        if not (0 <= self.utility_fraction <= 1 and 0 <= self.history_beta <= 1):
            raise ValueError('utility_fraction and history_beta must be in [0, 1]')
        for weights, length in ((self.utility_weights, 4), (self.risk_weights, 4),
                                (self.anchor_weights, 3)):
            if len(weights) != length or not np.all(np.isfinite(weights)) or min(weights) < 0:
                raise ValueError('Invalid weights')
        if not np.isclose(sum(self.utility_weights), 1):
            raise ValueError('utility_weights must sum to one')
        if not (np.isfinite(self.coverage_adjustment) and self.coverage_adjustment >= 0
                and np.isfinite(self.coverage_weight) and self.coverage_weight >= 0):
            raise ValueError('Coverage coefficients must be finite and nonnegative')


@dataclass
class PoolResult:
    client_ids: np.ndarray
    trace: list
    utility: np.ndarray
    risk: np.ndarray
    anchor: np.ndarray
    bins: dict


class MatDCC:
    """Stateful selector for a fixed client roster, with one-based round numbers.

    ``profiles`` is an N x 4 array in the order documented in MatDCCConfig.
    Structure summary = mean absolute magnitude of local structural descriptor
    means and variances. Summaries/bins stay fixed; risk bins refresh each round.
    Missing/nonfinite summaries are rejected explicitly rather than imputed.
    """
    def __init__(self, profiles, client_ids=None, config=None):
        self.config = config or MatDCCConfig()
        x = np.asarray(profiles, dtype=float)
        if x.ndim != 2 or x.shape[1] != 4 or len(x) < self.config.pool_size:
            raise ValueError('profiles must have shape (N, 4), N >= pool_size')
        if not np.all(np.isfinite(x)):
            raise ValueError('profiles must be finite')
        self.n = len(x)
        ids = np.arange(self.n) if client_ids is None else np.asarray(client_ids)
        if ids.shape != (self.n,) or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != self.n:
            raise ValueError('client_ids must be unique integers, one per profile')
        self.client_ids = ids.copy()
        self._index = {int(cid): i for i, cid in enumerate(ids)}
        self._static_bins = {name: quantile_bins(x[:, j], self.config.bins)
                             for j, name in enumerate(('size', 'rare', 'entropy', 'structure'))}
        scores = [b / max(int(b.max()), 1) for b in self._static_bins.values()]
        # Preserve historical arithmetic order: entropy, rare, size, structure.
        w = self.config.utility_weights
        self.utility = normalize(w[2]*scores[2] + w[1]*scores[1] + w[0]*scores[0] + w[3]*scores[3])
        self.selection_counts = np.zeros(self.n, dtype=int)
        self.update_norms = np.zeros(self.n)
        self.historical_gain = np.zeros(self.n)

    def _vector(self, values, name):
        x = np.asarray(values, dtype=float)
        if x.shape != (self.n,) or not np.all(np.isfinite(x)):
            raise ValueError(f'{name} must be a finite vector of length N')
        return x

    def build_pool(self, loss_std, missing_rate, round_index):
        """Eqs. (1)--(3). Does not increment participation or training history."""
        if not isinstance(round_index, (int, np.integer)) or round_index < 1:
            raise ValueError('round_index must be a positive integer')
        loss = self._vector(loss_std, 'loss_std')
        missing = self._vector(missing_rate, 'missing_rate')
        if np.any(loss < 0) or np.any((missing < 0) | (missing > 1)):
            raise ValueError('loss_std >= 0 and missing_rate in [0, 1] required')
        w = self.config.risk_weights
        risk = normalize(w[0]*missing + w[1]*normalize(loss)
                         + w[2]*normalize(self.update_norms)
                         + w[3]*(1-normalize(self.historical_gain)))
        under = 1-normalize(self.selection_counts / max(1, round_index-1))
        return self.pool_from_scores(risk, under, round_index)

    def pool_from_scores(self, risk, under_selection, round_index):
        """Construct a pool from precomputed Eq. (1) risk/history summaries.

        This also supports integration with an existing experiment's profile
        producer without changing its state-update/normalization convention.
        """
        risk = self._vector(risk, 'risk')
        under = self._vector(under_selection, 'under_selection')
        if not isinstance(round_index, (int, np.integer)) or round_index < 1:
            raise ValueError('round_index must be a positive integer')
        if np.any((risk < 0) | (risk > 1) | (under < 0) | (under > 1)):
            raise ValueError('risk and under_selection must lie in [0, 1]')
        bins = {k: v.copy() for k, v in self._static_bins.items()}
        bins['risk'] = quantile_bins(risk, self.config.bins)
        risk_phi = bins['risk'] / max(int(bins['risk'].max()), 1)
        w = self.config.anchor_weights
        anchor = normalize(w[0]*under + w[1]*self.utility - w[2]*risk_phi)
        active = {k: v for k, v in bins.items() if len(np.unique(v)) >= 2}
        names = list(active)
        quotas = {k: self.config.pool_size / len(np.unique(v)) for k, v in active.items()}
        # NumPy quicksort matches archived pandas descending single-key sorting.
        # Paper leaves utility-backbone ties unspecified; retain this convention.
        order = np.arange(self.n)[::-1][np.argsort(self.utility[::-1], kind='quicksort')][::-1]
        selected, trace = [], []
        used = np.zeros(self.n, dtype=bool)

        def add(i, source, dimension=None, bin_id=None, deficit=0., gain=0.):
            selected.append(int(i))
            used[i] = True
            trace.append(dict(client_id=int(self.client_ids[i]), source=source,
                              dimension=dimension, bin_id=bin_id,
                              relative_deficit=float(deficit), coverage_gain=float(gain)))

        count = round(self.config.utility_fraction * self.config.pool_size)
        for i in order[:count]:
            add(i, 'utility')
        while len(selected) < self.config.pool_size and active:
            counts = {k: {int(b): int(np.sum(v[selected] == b)) for b in np.unique(v)}
                      for k, v in active.items()}
            shift = (round_index + len(selected)) % len(names)
            priorities = names[shift:] + names[:shift]
            best = None
            for k, v in active.items():
                q = quotas[k]
                for b in np.unique(v):
                    candidates = np.flatnonzero((v == b) & ~used)
                    if not len(candidates):
                        continue
                    c = counts[k][int(b)]
                    key = ((q-c)/q, q-c, -c, -priorities.index(k))
                    if best is None or key > best[0]:
                        best = (key, k, int(b), candidates)
            if best is None:
                break
            key, k, b, candidates = best

            def gain(i):
                total = 0.
                for name, v in active.items():
                    c, q = counts[name][int(v[i])], quotas[name]
                    total += max(0., q-c)/q
                    if c >= q:
                        total += self.config.coverage_adjustment/(1+c)
                return total

            gains = {int(i): gain(i) for i in candidates}
            chosen = max(candidates, key=lambda i: (
                anchor[i] + self.config.coverage_weight*gains[int(i)],
                self.utility[i], -risk_phi[i], -int(self.client_ids[i])))
            add(chosen, 'coverage', k, b, key[0], gains[int(chosen)])
        for i in order:
            if len(selected) == self.config.pool_size:
                break
            if not used[i]:
                add(i, 'fallback')
        return PoolResult(self.client_ids[selected].copy(), trace, self.utility.copy(),
                          risk.copy(), anchor, bins)

    def sample(self, pool, rng):
        """Section 2.3: uniform K-client readout; caller supplies NumPy RNG."""
        ids = np.asarray(pool.client_ids)
        if len(ids) != self.config.pool_size or len(np.unique(ids)) != len(ids):
            raise ValueError('Invalid candidate pool')
        if any(int(cid) not in self._index for cid in ids):
            raise ValueError('Unknown client in pool')
        return rng.choice(ids, size=self.config.clients_per_round, replace=False)

    def update(self, selected_ids, update_norms, validation_gain):
        """Eq. (4), once after each training round; only selected clients change.

        update_norms is aligned with selected_ids; validation_gain is current
        minus previous validation utility (R2 in the paper), not test utility.
        """
        ids = list(selected_ids)
        if len(ids) != self.config.clients_per_round or len(set(ids)) != len(ids):
            raise ValueError('Expected K distinct selected clients')
        if any(cid not in self._index for cid in ids):
            raise ValueError('Unknown selected client')
        norms = np.asarray(update_norms, dtype=float)
        if norms.shape != (len(ids),) or not np.all(np.isfinite(norms)) or np.any(norms < 0):
            raise ValueError('update_norms must be finite, nonnegative and aligned with selected_ids')
        if not np.isfinite(validation_gain):
            raise ValueError('validation_gain must be finite')
        rows = [self._index[cid] for cid in ids]
        self.selection_counts[rows] += 1
        self.update_norms[rows] = norms
        beta = self.config.history_beta
        self.historical_gain[rows] = beta*self.historical_gain[rows] + (1-beta)*validation_gain


if __name__ == '__main__':
    rng = np.random.default_rng(13579)
    selector = MatDCC(rng.random((40, 4)))
    pool = selector.build_pool(rng.random(40), np.zeros(40), round_index=1)
    chosen = selector.sample(pool, rng)
    print('Candidate pool:', pool.client_ids.tolist())
    print('Training clients:', chosen.tolist())
    for row in pool.trace:
        print(row)
