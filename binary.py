from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

# Defaults used in the reported binary feature-selection study.
N_AGENTS = 20
ITERS = 150
SEED0 = 42
ALPHA = 0.99
BETA = 0.01
N_SPLITS = 5
N_NEIGHBORS = 5

# ======================================================================
# FITNESS FUNCTION WITH WITHIN-RUN CACHE
# ======================================================================

class CachedFeatureSelectionFitness:
    """
    Memoizes feature-mask evaluations within one optimizer run.

    This changes only computational cost, not the objective value.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        alpha: float = ALPHA,
        beta: float = BETA,
        n_splits: int = N_SPLITS,
        seed: int = SEED0,
        n_neighbors: int = N_NEIGHBORS,
    ):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y)
        self.alpha = alpha
        self.beta = beta
        self.n_splits = n_splits
        self.seed = seed
        self.n_neighbors = n_neighbors
        self.cache: dict[bytes, float] = {}
        self.n_requested = 0
        self.n_computed = 0

    def __call__(self, mask: np.ndarray) -> float:
        self.n_requested += 1

        mask = np.asarray(mask, dtype=np.uint8)

        if np.sum(mask) == 0:
            return 1.0

        key = np.packbits(mask).tobytes()

        if key in self.cache:
            return self.cache[key]

        self.n_computed += 1

        cols = np.where(mask == 1)[0]
        X_sub = self.X[:, cols]

        cv = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.seed,
        )

        clf = KNeighborsClassifier(
            n_neighbors=self.n_neighbors
        )

        scores = cross_val_score(
            clf,
            X_sub,
            self.y,
            cv=cv,
            scoring="accuracy",
            n_jobs=1,
        )

        err = 1.0 - float(np.mean(scores))
        feat_ratio = len(cols) / self.X.shape[1]

        value = (
            self.alpha * err
            + self.beta * feat_ratio
        )

        self.cache[key] = float(value)
        return float(value)

    @property
    def cache_hit_rate(self) -> float:
        if self.n_requested == 0:
            return 0.0
        return 1.0 - (
            self.n_computed / self.n_requested
        )


# ======================================================================
# BINARY TRANSFER FUNCTIONS
# ======================================================================

def s_transfer(X: np.ndarray) -> np.ndarray:
    P = 1.0 / (1.0 + np.exp(-np.clip(X, -50, 50)))
    return (
        np.random.rand(*X.shape) < P
    ).astype(int)


def v_transfer(X: np.ndarray) -> np.ndarray:
    P = np.abs(np.tanh(X))
    B = np.random.randint(0, 2, size=X.shape)
    flip = np.random.rand(*X.shape) < P
    return np.where(flip, 1 - B, B).astype(int)


def binary_transfer_general(
    X: np.ndarray,
    transfer_type: str = "s",
) -> np.ndarray:
    if transfer_type.lower() == "s":
        return s_transfer(X)

    if transfer_type.lower() == "v":
        return v_transfer(X)

    raise ValueError(
        "transfer_type must be 's' or 'v'"
    )


# ======================================================================
# FIELD-PRESERVING BGFO
# ======================================================================

@dataclass
class FieldPreservingBGFOParams:
    """Binary extension of the final no-repulsion GFO architecture."""
    n_agents: int = N_AGENTS
    iters: int = ITERS
    seed: int = SEED0

    # Latent binary-search domain. S-transfer is applied after latent updates.
    latent_bound: float = 4.0
    transfer_type: str = "s"

    # Core GFO parameters: identical functional form to final continuous GFO.
    alpha_mass: float = 2.5
    G0: float = 1.3
    gamma_G: float = 1.8
    p: float = 2.0
    lam0: float = 0.02
    lam_max: float = 3.2
    delta0: float = 0.90
    smax_frac: float = 0.25
    beta_step: float = 1.8
    step_noise_sigma: float = 0.08
    leader_weights: tuple[float, float, float] = (0.5, 0.3, 0.2)

    # Supporting GFO mechanisms.
    stagnation_window: int = 12
    boost_iters: int = 8
    boost_G_factor: float = 1.35
    boost_delta_factor: float = 1.10
    jump_prob0: float = 0.10
    jump_phase_cutoff: float = 0.55
    protected_elites: int = 5
    restart_frac: float = 0.10
    local_search_start: float = 0.70
    local_sigma0: float = 0.05
    levy_prob0: float = 0.18
    levy_phase_cutoff: float = 0.65
    levy_scale: float = 0.12
    elite_refine_count: int = 3
    refine_trials: int = 2


def _safe_norm(A: np.ndarray, axis=None, keepdims=False) -> np.ndarray:
    return np.linalg.norm(A, axis=axis, keepdims=keepdims) + 1e-12


def _levy_flight(n: int, d: int, beta: float = 1.5) -> np.ndarray:
    sigma_u = (
        math.gamma(1 + beta) * np.sin(np.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)
    u = np.random.randn(n, d) * sigma_u
    v = np.random.randn(n, d)
    return u / (np.abs(v) ** (1 / beta) + 1e-12)


def _bgfo_schedule(t: int, T: int, delta_bar: float, P: FieldPreservingBGFOParams):
    frac = t / max(T - 1, 1)
    Gt = P.G0 * np.exp(-P.gamma_G * frac)
    lam = P.lam0 + (P.lam_max - P.lam0) * (frac ** 3)
    delta = P.delta0 * np.exp(-2.2 * frac)
    s_base = (P.smax_frac * delta_bar) * ((1 - frac) ** (0.65 * P.beta_step))
    jump_prob = P.jump_prob0 * (1 - frac) if frac < P.jump_phase_cutoff else 0.0
    levy_prob = P.levy_prob0 * (1 - frac) if frac < P.levy_phase_cutoff else 0.0
    step_noise = P.step_noise_sigma * (1 - frac)
    local_sigma = P.local_sigma0 * ((1 - frac) ** 1.5)
    return {
        "frac": frac, "G": Gt, "lam": lam, "delta": delta,
        "s_base": s_base, "jump_prob": jump_prob,
        "levy_prob": levy_prob, "step_noise": step_noise,
        "local_sigma": local_sigma,
    }


def _fitness_to_mass(f: np.ndarray, alpha_mass: float) -> np.ndarray:
    fbest, fworst = float(np.min(f)), float(np.max(f))
    M = np.exp(-alpha_mass * (f - fbest) / ((fworst - fbest) + 1e-12))
    return M / (np.sum(M) + 1e-12)


def _leader_center(X: np.ndarray, f: np.ndarray, weights=(0.5, 0.3, 0.2)) -> np.ndarray:
    order = np.argsort(f)
    # n_agents is 20 in the paper-quality experiment, so three leaders exist.
    a, b, c = X[order[0]], X[order[1]], X[order[2]]
    w1, w2, w3 = weights
    return w1 * a + w2 * b + w3 * c


def _coordinate_scale(X: np.ndarray, elite_idx: np.ndarray) -> np.ndarray:
    s = np.std(X[elite_idx], axis=0) + 1e-12
    return s / (np.mean(s) + 1e-12)


def _latent_field(X: np.ndarray, masses: np.ndarray, center: np.ndarray, sch, P):
    """Final no-repulsion GFO field, evaluated in BGFO latent space."""
    Rij = X[None, :, :] - X[:, None, :]
    dij = _safe_norm(Rij, axis=2, keepdims=True)
    dij_s = dij[..., 0]
    dir_ij = Rij / dij
    mm = masses.reshape(-1, 1) * masses.reshape(1, -1)
    fac = sch["G"] * mm / (dij_s ** P.p + 1e-12)
    F_pop = np.sum(fac[:, :, None] * dir_ij, axis=1)
    F_elite = sch["lam"] * (center[None, :] - X)
    return F_pop + F_elite


class FieldPreservingBinaryGFO:
    """
    Binary GFO used for the revised 18-dataset experiment.

    Core search occurs in continuous latent space and retains the defining
    architecture of final continuous GFO:
      1) fitness-weighted distributed interaction,
      2) three-leader guidance,
      3) direction-preserving orbital perturbation.

    A transfer function converts each latent candidate to a feature mask only
    when the wrapper objective must be evaluated.
    """
    def __init__(self, fitness, n_features: int, params=None):
        self.fitness = fitness
        self.n_features = int(n_features)
        self.p = FieldPreservingBGFOParams() if params is None else params
        self.L = float(self.p.latent_bound)
        self.lb = np.full(self.n_features, -self.L)
        self.ub = np.full(self.n_features, self.L)
        self.delta_bar = float(np.mean(self.ub - self.lb))

    def _to_binary(self, X_latent: np.ndarray) -> np.ndarray:
        return binary_transfer_general(X_latent, self.p.transfer_type)

    def _evaluate_latent(self, X_latent: np.ndarray):
        B = self._to_binary(X_latent)
        scores = np.asarray([self.fitness(mask) for mask in B], dtype=float)
        return B, scores

    def fit(self):
        np.random.seed(self.p.seed)
        n, d, T = self.p.n_agents, self.n_features, self.p.iters

        X = self.lb + (self.ub - self.lb) * np.random.rand(n, d)
        B, f = self._evaluate_latent(X)
        bi = int(np.argmin(f))
        best_x, best_mask, best_f = X[bi].copy(), B[bi].copy(), float(f[bi])
        history = [best_f]
        stagnation, boost_left = 0, 0

        for t in range(T):
            sch = _bgfo_schedule(t, T, self.delta_bar, self.p)
            if boost_left > 0:
                sch = dict(sch)
                sch["G"] *= self.p.boost_G_factor
                sch["delta"] = float(np.clip(
                    sch["delta"] * self.p.boost_delta_factor, 0.0, 1.0
                ))
                boost_left -= 1

            elite_ids = np.argsort(f)[:min(self.p.protected_elites, n)]
            coord_scale = _coordinate_scale(X, elite_ids)
            masses = _fitness_to_mass(f, self.p.alpha_mass)
            center = _leader_center(X, f, self.p.leader_weights)
            F = _latent_field(X, masses, center, sch, self.p)

            # Direction-preserving orbital update: field keeps unit weight.
            F_dir = F / _safe_norm(F, axis=1, keepdims=True)
            U = np.random.randn(n, d)
            U = U / _safe_norm(U, axis=1, keepdims=True)
            delta_eff = float(np.clip(
                sch["delta"] * (1.0 - sch["frac"]) ** 2, 0.0, 1.0
            ))
            direction_raw = F_dir + delta_eff * U
            direction = direction_raw / _safe_norm(direction_raw, axis=1, keepdims=True)
            step = sch["s_base"] * (1.0 + sch["step_noise"] * np.random.randn(n))
            step = np.maximum(step, 0.0)
            X_new = X + step[:, None] * direction * coord_scale[None, :]
            X_new = np.clip(X_new, self.lb, self.ub)

            # Same adaptive elite encircling architecture as continuous GFO.
            A = 2 * (1 - sch["frac"]) * np.random.rand(n, d) - (1 - sch["frac"])
            C = 2 * np.random.rand(n, d)
            Dv = np.abs(C * best_x - X)
            X_encircle = best_x - A * Dv
            if np.random.rand() >= (1 - sch["frac"] ** 0.5):
                X_new = X_encircle.copy()
            X_new = np.clip(X_new, self.lb, self.ub)

            # Late exploitation around the best latent solution.
            if sch["frac"] > 0.60:
                sigma = 0.20 * (1.0 - sch["frac"] ** 0.5)
                exploit_mask = np.random.rand(n) < 0.50
                direction_best = best_x - X
                X_exploit = X + sigma * direction_best + sigma * (self.ub - self.lb) * np.random.randn(n, d)
                X_exploit = np.clip(X_exploit, self.lb, self.ub)
                X_new[exploit_mask] = X_exploit[exploit_mask]

            # Early best-centered broad sampling retained from continuous GFO.
            if sch["frac"] < 0.25:
                strong_mask = np.random.rand(n) < 0.70
                X_strong = best_x + 0.30 * (self.ub - self.lb) * np.random.randn(n, d)
                X_new[strong_mask] = np.clip(X_strong[strong_mask], self.lb, self.ub)

            # Uniform random jumps, excluding protected elites.
            jump_mask = np.random.rand(n) < sch["jump_prob"]
            jump_mask[elite_ids] = False
            if np.any(jump_mask):
                X_new[jump_mask] = self.lb + (self.ub - self.lb) * np.random.rand(np.sum(jump_mask), d)

            # Levy diversification around the three-leader center.
            levy_mask = np.random.rand(n) < sch["levy_prob"]
            levy_mask[elite_ids] = False
            if np.any(levy_mask):
                steps = _levy_flight(np.sum(levy_mask), d)
                levy_scale = 8.0 * self.p.levy_scale * (1.0 + sch["frac"])
                X_new[levy_mask] = center[None, :] + levy_scale * steps * (self.ub - self.lb)[None, :]
                X_new[levy_mask] = np.clip(X_new[levy_mask], self.lb, self.ub)

            # Binary conversion and greedy replacement.
            X_new = np.clip(X_new, self.lb, self.ub)
            B_new, f_new = self._evaluate_latent(X_new)
            improve = f_new < f
            X[improve], B[improve], f[improve] = X_new[improve], B_new[improve], f_new[improve]

            bi = int(np.argmin(f))
            if float(f[bi]) < best_f - 1e-12:
                best_f, best_x, best_mask = float(f[bi]), X[bi].copy(), B[bi].copy()
                stagnation = 0
            else:
                stagnation += 1

            # Late elite refinement in latent space.
            if sch["frac"] > self.p.local_search_start:
                refine_ids = np.argsort(f)[:min(self.p.elite_refine_count, n)]
                for idx in refine_ids:
                    local_x, local_mask, local_f = X[idx].copy(), B[idx].copy(), float(f[idx])
                    for _ in range(self.p.refine_trials):
                        cand = local_x + sch["local_sigma"] * coord_scale * (self.ub - self.lb) * np.random.randn(d)
                        cand = np.clip(cand, self.lb, self.ub)
                        cand_B, cand_f_arr = self._evaluate_latent(cand[None, :])
                        cand_f = float(cand_f_arr[0])
                        if cand_f < local_f:
                            local_x, local_mask, local_f = cand.copy(), cand_B[0].copy(), cand_f
                    X[idx], B[idx], f[idx] = local_x, local_mask, local_f
                    if local_f < best_f:
                        best_f, best_x, best_mask = local_f, local_x.copy(), local_mask.copy()
                        stagnation = 0

            # Stagnation recovery: reinitialize worst latent agents.
            if stagnation >= self.p.stagnation_window:
                stagnation = 0
                boost_left = self.p.boost_iters
                restart_frac = min(0.50, self.p.restart_frac + 0.30 * sch["frac"])
                k = max(1, int(restart_frac * n))
                worst_ids = np.argsort(f)[-k:]
                X[worst_ids] = self.lb + (self.ub - self.lb) * np.random.rand(k, d)
                B_restart, f_restart = self._evaluate_latent(X[worst_ids])
                B[worst_ids], f[worst_ids] = B_restart, f_restart
                bi = int(np.argmin(f))
                if float(f[bi]) < best_f:
                    best_f, best_x, best_mask = float(f[bi]), X[bi].copy(), B[bi].copy()

            history.append(best_f)

        return {
            "best_mask": best_mask,
            "best_score": float(best_f),
            "selected_features": int(np.sum(best_mask)),
            "history_best": np.asarray(history, dtype=float),
        }


# ======================================================================
# BPSO
# ======================================================================

class BinaryPSO:
    def __init__(
        self,
        fitness,
        n_features,
        n_agents=N_AGENTS,
        iters=ITERS,
        seed=SEED0,
    ):
        self.fitness = fitness
        self.n_features = n_features
        self.n_agents = n_agents
        self.iters = iters
        self.seed = seed

    def fit(self):
        np.random.seed(self.seed)

        n, d = self.n_agents, self.n_features

        X_latent = np.random.randn(n, d)
        V = np.zeros((n, d))

        Pbest = X_latent.copy()
        Pbest_score = np.full(n, np.inf)

        Gbest = None
        Gbest_score = np.inf
        Gbest_mask = None

        history = []

        w, c1, c2 = 0.7, 1.5, 1.5

        for _ in range(self.iters):
            B = binary_transfer_general(
                X_latent,
                "s",
            )

            for i in range(n):
                score = self.fitness(B[i])

                if score < Pbest_score[i]:
                    Pbest_score[i] = float(score)
                    Pbest[i] = X_latent[i].copy()

                if score < Gbest_score:
                    Gbest_score = float(score)
                    Gbest = X_latent[i].copy()
                    Gbest_mask = B[i].copy()

            r1 = np.random.rand(n, d)
            r2 = np.random.rand(n, d)

            V = (
                w * V
                + c1 * r1 * (Pbest - X_latent)
                + c2 * r2 * (Gbest - X_latent)
            )

            X_latent = X_latent + V
            history.append(Gbest_score)

        return {
            "best_mask": Gbest_mask,
            "best_score": float(Gbest_score),
            "selected_features": int(
                np.sum(Gbest_mask)
            ),
            "history_best": np.asarray(
                history,
                dtype=float,
            ),
        }


# ======================================================================
# BGA
# ======================================================================

class BinaryGA:
    def __init__(
        self,
        fitness,
        n_features,
        n_agents=N_AGENTS,
        iters=ITERS,
        seed=SEED0,
        mutation_rate=0.05,
    ):
        self.fitness = fitness
        self.n_features = n_features
        self.n_agents = n_agents
        self.iters = iters
        self.seed = seed
        self.mutation_rate = mutation_rate

    def fit(self):
        np.random.seed(self.seed)

        n, d = self.n_agents, self.n_features
        pop = np.random.randint(
            0,
            2,
            size=(n, d),
        )

        best_mask = None
        best_score = np.inf
        history = []

        for _ in range(self.iters):
            scores = np.asarray(
                [
                    self.fitness(ind)
                    for ind in pop
                ],
                dtype=float,
            )

            idx = int(np.argmin(scores))

            if scores[idx] < best_score:
                best_score = float(scores[idx])
                best_mask = pop[idx].copy()

            fitness_values = 1.0 / (
                scores + 1e-12
            )
            probs = (
                fitness_values
                / np.sum(fitness_values)
            )

            new_pop = []

            while len(new_pop) < n:
                p1 = pop[
                    np.random.choice(n, p=probs)
                ]
                p2 = pop[
                    np.random.choice(n, p=probs)
                ]

                if d > 1:
                    cut = np.random.randint(1, d)
                    c1 = np.concatenate(
                        [p1[:cut], p2[cut:]]
                    )
                    c2 = np.concatenate(
                        [p2[:cut], p1[cut:]]
                    )
                else:
                    c1 = p1.copy()
                    c2 = p2.copy()

                m1 = (
                    np.random.rand(d)
                    < self.mutation_rate
                )
                m2 = (
                    np.random.rand(d)
                    < self.mutation_rate
                )

                c1 = np.where(
                    m1,
                    1 - c1,
                    c1,
                )
                c2 = np.where(
                    m2,
                    1 - c2,
                    c2,
                )

                new_pop.extend([c1, c2])

            pop = np.asarray(
                new_pop[:n],
                dtype=int,
            )

            history.append(best_score)

        return {
            "best_mask": best_mask,
            "best_score": float(best_score),
            "selected_features": int(
                np.sum(best_mask)
            ),
            "history_best": np.asarray(
                history,
                dtype=float,
            ),
        }


# ======================================================================
# BINARY RANDOM SEARCH
# ======================================================================

class BinaryRandomSearch:
    def __init__(
        self,
        fitness,
        n_features,
        n_agents=N_AGENTS,
        iters=ITERS,
        seed=SEED0,
    ):
        self.fitness = fitness
        self.n_features = n_features
        self.n_agents = n_agents
        self.iters = iters
        self.seed = seed

    def fit(self):
        np.random.seed(self.seed)

        d = self.n_features
        best_mask = None
        best_score = np.inf
        history = []

        for _ in range(self.iters):
            pop = np.random.randint(
                0,
                2,
                size=(self.n_agents, d),
            )

            for i in range(self.n_agents):
                score = self.fitness(pop[i])

                if score < best_score:
                    best_score = float(score)
                    best_mask = pop[i].copy()

            history.append(best_score)

        return {
            "best_mask": best_mask,
            "best_score": float(best_score),
            "selected_features": int(
                np.sum(best_mask)
            ),
            "history_best": np.asarray(
                history,
                dtype=float,
            ),
        }

