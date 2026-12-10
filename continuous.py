from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import math
import numpy as np
from scipy.stats import wilcoxon

DEFAULT_D = 30

# ======================================================================
# SMALL HELPERS
# ======================================================================

class CountingObjective:
    """Count objective-function evaluations without changing the objective."""
    def __init__(self, func: Callable[[np.ndarray], float]):
        self.func = func
        self.count = 0

    def __call__(self, x: np.ndarray) -> float:
        self.count += 1
        return float(self.func(x))


def safe_wilcoxon(x: np.ndarray, y: np.ndarray):
    """Paired Wilcoxon signed-rank test with safe handling of exact ties."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    diff = x - y

    if np.all(np.isclose(diff, 0.0, rtol=1e-12, atol=1e-15)):
        return 0.0, 1.0

    try:
        stat, p = wilcoxon(
            x,
            y,
            zero_method="wilcox",
            alternative="two-sided",
            method="auto",
        )
        return float(stat), float(p)
    except ValueError:
        return np.nan, 1.0


def holm_adjust(p_values):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)

    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running = 0.0

    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adjusted[idx] = min(running, 1.0)

    return adjusted


def fmt_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds/60:.1f} min"
    return f"{seconds/3600:.2f} h"


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)


def clamp(X: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(X, lb), ub)


def safe_norm(v: np.ndarray, axis: int = -1, keepdims: bool = False, eps: float = 1e-12) -> np.ndarray:
    return np.linalg.norm(v, axis=axis, keepdims=keepdims) + eps


def rand_idx_excluding(n: int, exclude: int, k: int) -> np.ndarray:
    pool = np.array([i for i in range(n) if i != exclude])
    return np.random.choice(pool, size=k, replace=False)


def sphere(x: np.ndarray) -> float:
    return float(np.sum(x**2))


def rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1]**2)**2 + (x[:-1] - 1.0)**2))


def rastrigin(x: np.ndarray) -> float:
    return float(10.0 * len(x) + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x)))


def ackley(x: np.ndarray) -> float:
    a, b, c = 20.0, 0.2, 2.0 * np.pi
    d = len(x)
    s1 = np.sum(x**2)
    s2 = np.sum(np.cos(c * x))
    return float(-a * np.exp(-b * np.sqrt(s1 / d + 1e-12))
                 - np.exp(s2 / d) + a + np.e)


def griewank(x: np.ndarray) -> float:
    d = len(x)
    return float(1.0 + np.sum(x**2) / 4000.0
                 - np.prod(np.cos(x / np.sqrt(np.arange(1, d + 1)))))


def schwefel(x: np.ndarray) -> float:
    d = len(x)
    return float(418.9829 * d - np.sum(x * np.sin(np.sqrt(np.abs(x)))))


def zakharov(x: np.ndarray) -> float:
    i = np.arange(1, len(x) + 1)
    s1 = np.sum(x**2)
    s2 = np.sum(0.5 * i * x)
    return float(s1 + s2**2 + s2**4)


def levy(x: np.ndarray) -> float:
    w = 1 + (x - 1) / 4
    term1 = np.sin(np.pi * w[0])**2
    term3 = (w[-1] - 1)**2 * (1 + np.sin(2 * np.pi * w[-1])**2)
    term2 = np.sum((w[:-1] - 1)**2 *
                   (1 + 10 * np.sin(np.pi * w[:-1] + 1)**2))
    return float(term1 + term2 + term3)


def styblinski_tang(x: np.ndarray) -> float:
    return float(0.5 * np.sum(x**4 - 16*x**2 + 5*x))


def dixon_price(x: np.ndarray) -> float:
    term1 = (x[0] - 1)**2
    i = np.arange(2, len(x) + 1)
    term2 = np.sum(i * (2 * x[1:]**2 - x[:-1])**2)
    return float(term1 + term2)


def michalewicz(x: np.ndarray, m: float = 10) -> float:
    i = np.arange(1, len(x) + 1)
    return float(-np.sum(np.sin(x) *
                         (np.sin(i * x**2 / np.pi))**(2 * m)))


def bent_cigar(x: np.ndarray) -> float:
    return float(x[0]**2 + 1e6 * np.sum(x[1:]**2))


def discus(x: np.ndarray) -> float:
    return float(1e6 * x[0]**2 + np.sum(x[1:]**2))


def sum_squares(x: np.ndarray) -> float:
    i = np.arange(1, len(x) + 1)
    return float(np.sum(i * x**2))


def alpine1(x: np.ndarray) -> float:
    return float(np.sum(np.abs(x * np.sin(x) + 0.1 * x)))


def booth(x: np.ndarray) -> float:
    return float((x[0] + 2*x[1] - 7)**2 + (2*x[0] + x[1] - 5)**2)


def matyas(x: np.ndarray) -> float:
    return float(0.26 * (x[0]**2 + x[1]**2) - 0.48 * x[0] * x[1])


def three_hump_camel(x: np.ndarray) -> float:
    x1, x2 = x[0], x[1]
    return float(2*x1**2 - 1.05*x1**4 + x1**6 / 6 + x1*x2 + x2**2)


def six_hump_camel(x: np.ndarray) -> float:
    x1, x2 = x[0], x[1]
    return float((4 - 2.1*x1**2 + (x1**4)/3)*x1**2 + x1*x2 + (-4 + 4*x2**2)*x2**2)


def beale(x: np.ndarray) -> float:
    x1, x2 = x[0], x[1]
    return float((1.5 - x1 + x1*x2)**2 +
                 (2.25 - x1 + x1*x2**2)**2 +
                 (2.625 - x1 + x1*x2**3)**2)


def goldstein_price(x: np.ndarray) -> float:
    x1, x2 = x[0], x[1]
    term1 = 1 + (x1 + x2 + 1)**2 * (19 - 14*x1 + 3*x1**2 - 14*x2 + 6*x1*x2 + 3*x2**2)
    term2 = 30 + (2*x1 - 3*x2)**2 * (18 - 32*x1 + 12*x1**2 + 48*x2 - 36*x1*x2 + 27*x2**2)
    return float(term1 * term2)


def powell_sum(x: np.ndarray) -> float:
    i = np.arange(1, len(x) + 1)
    return float(np.sum(np.abs(x)**(i + 1)))


def quartic(x: np.ndarray) -> float:
    i = np.arange(1, len(x) + 1)
    return float(np.sum(i * x**4))


def elliptic(x: np.ndarray) -> float:
    d = len(x)
    coeff = 10**6 ** (np.arange(d) / max(d - 1, 1))
    return float(np.sum(coeff * x**2))


def salomon(x: np.ndarray) -> float:
    r = np.sqrt(np.sum(x**2))
    return float(1 - np.cos(2 * np.pi * r) + 0.1 * r)


def xin_she_yang_n2(x: np.ndarray) -> float:
    return float(np.sum(np.abs(x)) * np.exp(-np.sum(np.sin(x**2))))


def xin_she_yang_n4(x: np.ndarray) -> float:
    return float((np.sum(np.sin(x)**2) - np.exp(-np.sum(x**2))) *
                 np.exp(-np.sum(np.sin(np.sqrt(np.abs(x)))**2)))


def trid(x: np.ndarray) -> float:
    return float(np.sum((x - 1)**2) - np.sum(x[1:] * x[:-1]))


def powell(x: np.ndarray) -> float:
    # dimension should be multiple of 4
    d = len(x)
    m = d // 4
    total = 0.0
    for i in range(m):
        x1, x2, x3, x4 = x[4*i:4*i+4]
        total += (x1 + 10*x2)**2
        total += 5*(x3 - x4)**2
        total += (x2 - 2*x3)**4
        total += 10*(x1 - x4)**4
    return float(total)


def rotated_hyper_ellipsoid(x: np.ndarray) -> float:
    return float(np.sum(np.cumsum(x)**2))


@dataclass
class GFOParams:
    n_agents: int = 30
    iters: int = 300
    seed: int = 42

    alpha_mass: float = 2.5

    G0: float = 1.3
    gamma_G: float = 1.8

    p: float = 2.0

    lam0: float = 0.02
    lam_max: float = 3.2

    delta0: float = 0.90
    gamma_delta: float = 1.8

    smax_frac: float = 0.25
    beta_step: float = 1.8
    step_noise_sigma: float = 0.08

    stagnation_window: int = 12
    boost_iters: int = 8
    boost_G_factor: float = 1.35
    boost_delta_factor: float = 1.10

    k_neighbors: Optional[int] = None

    jump_prob0: float = 0.10
    jump_phase_cutoff: float = 0.55
    protected_elites: int = 5
    restart_frac: float = 0.10

    local_search_start: float = 0.70
    local_sigma0: float = 0.05

    leader_weights: Tuple[float, float, float] = (0.5, 0.3, 0.2)

    levy_prob0: float = 0.18
    levy_phase_cutoff: float = 0.65
    levy_scale: float = 0.12

    elite_refine_count: int = 3
    refine_trials: int = 2


def levy_flight(n: int, d: int, beta: float = 1.5) -> np.ndarray:
    sigma_u = (
        math.gamma(1 + beta) * np.sin(np.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)
    u = np.random.randn(n, d) * sigma_u
    v = np.random.randn(n, d)
    step = u / (np.abs(v) ** (1 / beta) + 1e-12)
    return step


def gfo_schedule(t: int, T: int, delta_bar: float, P: GFOParams) -> Dict[str, float]:
    Tm1 = max(T - 1, 1)
    frac = t / Tm1

    # Population-wide attraction decays as the search progresses.
    Gt = P.G0 * np.exp(-P.gamma_G * frac)

    # Multi-leader guidance becomes increasingly important.
    lam = P.lam0 + (P.lam_max - P.lam0) * (frac ** 3)

    # Orbital randomness decreases with time.
    delta = P.delta0 * np.exp(-2.2 * frac)

    # Movement scale gradually contracts.
    s_base = (
        P.smax_frac * delta_bar
    ) * ((1 - frac) ** (0.65 * P.beta_step))

    # Explicit diversification is concentrated in early/middle search.
    jump_prob = (
        P.jump_prob0 * (1 - frac)
        if frac < P.jump_phase_cutoff
        else 0.0
    )
    levy_prob = (
        P.levy_prob0 * (1 - frac)
        if frac < P.levy_phase_cutoff
        else 0.0
    )

    step_noise = P.step_noise_sigma * (1 - frac)
    local_sigma = P.local_sigma0 * ((1 - frac) ** 1.5)

    return {
        "frac": frac,
        "G": Gt,
        "lam": lam,
        "delta": delta,
        "s_base": s_base,
        "jump_prob": jump_prob,
        "levy_prob": levy_prob,
        "step_noise": step_noise,
        "local_sigma": local_sigma,
    }


def fitness_to_mass(f: np.ndarray, alpha_mass: float) -> np.ndarray:
    fbest = float(np.min(f))
    fworst = float(np.max(f))
    denom = (fworst - fbest) + 1e-12
    M = np.exp(-alpha_mass * (f - fbest) / denom)
    return M / (np.sum(M) + 1e-12)


def pick_neighbors(X: np.ndarray, k: int) -> List[np.ndarray]:
    n = X.shape[0]
    D = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(D, np.inf)
    neigh = np.argsort(D, axis=1)[:, :k]
    return [neigh[i] for i in range(n)]


def leader_center(X: np.ndarray, f: np.ndarray, weights=(0.5, 0.3, 0.2)) -> np.ndarray:
    order = np.argsort(f)
    a, b, c = X[order[0]], X[order[1]], X[order[2]]
    w1, w2, w3 = weights
    return w1 * a + w2 * b + w3 * c


def compute_coordinate_scale(X: np.ndarray, elite_idx: np.ndarray) -> np.ndarray:
    elite = X[elite_idx]
    s = np.std(elite, axis=0) + 1e-12
    s = s / (np.mean(s) + 1e-12)
    return s


def compute_field(
    X: np.ndarray,
    m: np.ndarray,
    center_x: np.ndarray,
    sch: Dict[str, float],
    P: GFOParams,
) -> np.ndarray:
    """
    Final simplified GFO field.

    Candidate solutions interact through population-wide attraction weighted
    by fitness-derived masses. A multi-leader guidance term then biases the
    resultant field toward promising regions.

    Repulsion is intentionally omitted because the final ablation analysis
    showed no consistent marginal benefit from this mechanism.
    """
    n, d = X.shape
    Gt, lam = sch["G"], sch["lam"]

    neigh = None
    if P.k_neighbors is not None and P.k_neighbors < n:
        neigh = pick_neighbors(X, P.k_neighbors)

    F_att = np.zeros((n, d), dtype=float)

    if neigh is None:
        Rij = X[None, :, :] - X[:, None, :]
        dij = safe_norm(Rij, axis=2, keepdims=True)
        dij_s = dij[..., 0]
        dir_ij = Rij / dij

        mi = m.reshape(-1, 1)
        mj = m.reshape(1, -1)
        mm = mi * mj

        fac_att = Gt * mm / (dij_s**P.p + 1e-12)
        F_att_pairs = fac_att[:, :, None] * dir_ij
        F_att = np.sum(F_att_pairs, axis=1)

    else:
        for i in range(n):
            js = neigh[i]
            rij = X[js] - X[i]
            dij = safe_norm(rij, axis=1, keepdims=True)
            dij_s = dij[:, 0]
            dirij = rij / dij

            mm = m[i] * m[js]
            fac_att = Gt * mm / (dij_s**P.p + 1e-12)
            F_att[i] = np.sum(fac_att[:, None] * dirij, axis=0)

    # Multi-leader guidance.
    F_core = lam * (center_x[None, :] - X)

    return F_att + F_core


def orbital_update(X, F_tot, sch, lb, ub, coord_scale):
    """
    Final field-preserving orbital update used throughout GFO.

    The resultant field direction always retains unit weight, while the
    orbital component acts only as a stochastic perturbation:

        d_i = normalize(F_hat_i + delta_t * u_i)

    The orbital coefficient decays quadratically so that stochastic
    exploration is concentrated early in the search.
    """
    n, d = X.shape

    # Normalize the resultant field.
    F_dir = F_tot / safe_norm(F_tot, axis=1, keepdims=True)

    # Random orbital unit vector.
    U = np.random.randn(n, d)
    U = U / safe_norm(U, axis=1, keepdims=True)

    # Field-preserving, rapidly decaying orbital perturbation.
    frac = float(sch["frac"])
    delta_eff = float(
        np.clip(
            sch["delta"] * (1.0 - frac) ** 2,
            0.0,
            1.0,
        )
    )

    # Field direction remains dominant.
    direction_raw = F_dir + delta_eff * U
    direction = direction_raw / safe_norm(
        direction_raw,
        axis=1,
        keepdims=True,
    )

    # Step length retained from the original GFO.
    step = sch["s_base"] * (
        1.0 + sch["step_noise"] * np.random.randn(n)
    )
    step = np.maximum(step, 0.0)

    X_new = (
        X
        + step[:, None]
        * direction
        * coord_scale[None, :]
    )

    return clamp(X_new, lb, ub)


class GFO:
    def __init__(
        self,
        func: Callable[[np.ndarray], float],
        lb: np.ndarray,
        ub: np.ndarray,
        params: Optional[GFOParams] = None,
        verbose: bool = False,
    ):
        self.func = func
        self.lb = np.array(lb, dtype=float)
        self.ub = np.array(ub, dtype=float)
        self.p = GFOParams() if params is None else params
        self.verbose = verbose

        assert self.lb.shape == self.ub.shape
        self.d = self.lb.size

        set_seed(self.p.seed)
        self.delta_bar = float(np.mean(self.ub - self.lb))

        self.X = None
        self.f = None
        self.best_x = None
        self.best_f = np.inf
        self.history = []
        self._stag = 0
        self._boost_left = 0

    def _init_pop(self):
        n, d = self.p.n_agents, self.d
        self.X = self.lb + (self.ub - self.lb) * np.random.rand(n, d)
        self.f = np.array([self.func(x) for x in self.X], dtype=float)
        bi = int(np.argmin(self.f))
        self.best_x = self.X[bi].copy()
        self.best_f = float(self.f[bi])
        self.history = [self.best_f]

    def fit(self) -> Tuple[np.ndarray, float, Dict[str, np.ndarray]]:
        self._init_pop()
        n, T = self.p.n_agents, self.p.iters

        for t in range(T):
            sch = gfo_schedule(t, T, self.delta_bar, self.p)

            if self._boost_left > 0:
                sch = dict(sch)
                sch["G"] *= self.p.boost_G_factor
                sch["delta"] *= self.p.boost_delta_factor
                sch["delta"] = float(np.clip(sch["delta"], 0.0, 1.0))
                self._boost_left -= 1

            elite_ids = np.argsort(self.f)[:self.p.protected_elites]
            coord_scale = compute_coordinate_scale(self.X, elite_ids)

            m = fitness_to_mass(self.f, self.p.alpha_mass)
            lc = leader_center(self.X, self.f, weights=self.p.leader_weights)

            F_tot = compute_field(self.X, m, lc, sch, self.p)
            X_new = orbital_update(self.X, F_tot, sch, self.lb, self.ub, coord_scale)

            # ===== Elite encircling (stronger) =====
            elite = self.best_x
            A = 2 * (1 - sch["frac"]) * np.random.rand(n, self.d) - (1 - sch["frac"])
            C = 2 * np.random.rand(n, self.d)
            D = np.abs(C * elite - self.X)
            X_encircle = elite - A * D

            # ===== Adaptive switching (KEY CHANGE) =====
            if np.random.rand() < (1 - sch["frac"]**0.5):
                # exploration phase → keep field motion
                pass
            else:
                # exploitation phase → strong encircling
                X_new = X_encircle.copy()
            X_new = clamp(X_new, self.lb, self.ub)

            # ===== Late-stage exploitation around best_x =====
            if sch["frac"] > 0.60:
                sigma = 0.20 * (1.0 - sch["frac"]**0.5)
                exploit_mask = np.random.rand(n) < 0.50

                direction = self.best_x - self.X
                X_exploit = self.X + sigma * direction + sigma * (self.ub - self.lb) * np.random.randn(n, self.d)
                X_exploit = clamp(X_exploit, self.lb, self.ub)

                X_new[exploit_mask] = X_exploit[exploit_mask]
                X_new = clamp(X_new, self.lb, self.ub)

                # ===== Early aggressive exploitation (CRITICAL) =====
            if sch["frac"] < 0.25:
                strong_mask = np.random.rand(n) < 0.7

                X_strong = self.best_x + 0.3 * (self.ub - self.lb) * np.random.randn(n, self.d)
                X_strong = clamp(X_strong, self.lb, self.ub)

                X_new[strong_mask] = X_strong[strong_mask]

            # random jumps
            jump_mask = np.random.rand(n) < sch["jump_prob"]
            jump_mask[elite_ids] = False
            if np.any(jump_mask):
                X_new[jump_mask] = self.lb + (self.ub - self.lb) * np.random.rand(np.sum(jump_mask), self.d)

            # stronger levy jumps
            levy_mask = np.random.rand(n) < sch["levy_prob"]
            levy_mask[elite_ids] = False
            if np.any(levy_mask):
                steps = levy_flight(np.sum(levy_mask), self.d)
                levy_scale = 8.0 * self.p.levy_scale * (1.0 + sch["frac"])
                X_new[levy_mask] = lc[None, :] + levy_scale * steps * (self.ub - self.lb)[None, :]
                X_new[levy_mask] = clamp(X_new[levy_mask], self.lb, self.ub)

            X_new = clamp(X_new, self.lb, self.ub)
            f_new = np.array([self.func(x) for x in X_new], dtype=float)

            # greedy replacement
            improve = f_new < self.f
            self.X[improve] = X_new[improve]
            self.f[improve] = f_new[improve]

            bi = int(np.argmin(self.f))
            bf = float(self.f[bi])

            if bf < self.best_f - 1e-12:
                self.best_f = bf
                self.best_x = self.X[bi].copy()
                self._stag = 0
            else:
                self._stag += 1

            # late elite refinement
            if sch["frac"] > self.p.local_search_start:
                refine_ids = np.argsort(self.f)[:self.p.elite_refine_count]
                for idx in refine_ids:
                    best_local_x = self.X[idx].copy()
                    best_local_f = float(self.f[idx])

                    for _ in range(self.p.refine_trials):
                        cand = best_local_x + sch["local_sigma"] * coord_scale * (self.ub - self.lb) * np.random.randn(self.d)
                        cand = clamp(cand, self.lb, self.ub)
                        f_cand = float(self.func(cand))
                        if f_cand < best_local_f:
                            best_local_x = cand
                            best_local_f = f_cand

                    self.X[idx] = best_local_x
                    self.f[idx] = best_local_f

                    if best_local_f < self.best_f:
                        self.best_f = best_local_f
                        self.best_x = best_local_x.copy()
                        self._stag = 0

            # adaptive restart
            if self._stag >= self.p.stagnation_window:
                self._stag = 0
                self._boost_left = self.p.boost_iters

                restart_frac = min(0.50, self.p.restart_frac + 0.30 * sch["frac"])
                k = max(1, int(restart_frac * n))
                worst_ids = np.argsort(self.f)[-k:]
                self.X[worst_ids] = self.lb + (self.ub - self.lb) * np.random.rand(k, self.d)
                self.f[worst_ids] = np.array([self.func(x) for x in self.X[worst_ids]], dtype=float)

                bi2 = int(np.argmin(self.f))
                if float(self.f[bi2]) < self.best_f:
                    self.best_f = float(self.f[bi2])
                    self.best_x = self.X[bi2].copy()

            self.history.append(self.best_f)

            if self.verbose and (t % max(1, T // 10) == 0):
                print(f"iter={t:4d}  best={self.best_f:.6g}")

        return self.best_x, self.best_f, {"history_best": np.array(self.history)}


@dataclass
class BaseOptParams:
    n_agents: int = 30
    iters: int = 300


def pso_opt(func, lb, ub, params: BaseOptParams, seed: int = 42):
    set_seed(seed)
    n, T, d = params.n_agents, params.iters, len(lb)
    X = lb + (ub - lb) * np.random.rand(n, d)
    V = np.zeros((n, d))
    Pbest = X.copy()
    Pbest_f = np.array([func(x) for x in X], dtype=float)
    g_idx = int(np.argmin(Pbest_f))
    Gbest = Pbest[g_idx].copy()
    Gbest_f = float(Pbest_f[g_idx])
    hist = [Gbest_f]

    w, c1, c2 = 0.7, 1.5, 1.5
    for _ in range(T):
        r1 = np.random.rand(n, d)
        r2 = np.random.rand(n, d)
        V = w * V + c1 * r1 * (Pbest - X) + c2 * r2 * (Gbest - X)
        X = clamp(X + V, lb, ub)
        f = np.array([func(x) for x in X], dtype=float)

        improve = f < Pbest_f
        Pbest[improve] = X[improve]
        Pbest_f[improve] = f[improve]
        g_idx = int(np.argmin(Pbest_f))
        if Pbest_f[g_idx] < Gbest_f:
            Gbest_f = float(Pbest_f[g_idx])
            Gbest = Pbest[g_idx].copy()
        hist.append(Gbest_f)

    return Gbest, Gbest_f, {"history_best": np.array(hist)}


def de_opt(func, lb, ub, params: BaseOptParams, seed: int = 42):
    set_seed(seed)
    n, T, d = params.n_agents, params.iters, len(lb)
    X = lb + (ub - lb) * np.random.rand(n, d)
    f = np.array([func(x) for x in X], dtype=float)
    hist = [float(np.min(f))]
    Fm, CR = 0.5, 0.9

    for _ in range(T):
        for i in range(n):
            idxs = rand_idx_excluding(n, i, 3)
            a, b, c = X[idxs]
            v = clamp(a + Fm * (b - c), lb, ub)

            jrand = np.random.randint(d)
            cross = np.random.rand(d) < CR
            cross[jrand] = True
            u = np.where(cross, v, X[i])

            fu = func(u)
            if fu < f[i]:
                X[i], f[i] = u, fu

        hist.append(float(np.min(f)))

    best_i = int(np.argmin(f))
    return X[best_i].copy(), float(f[best_i]), {"history_best": np.array(hist)}


def gwo_opt(func, lb, ub, params: BaseOptParams, seed: int = 42):
    set_seed(seed)
    n, T, d = params.n_agents, params.iters, len(lb)
    X = lb + (ub - lb) * np.random.rand(n, d)
    f = np.array([func(x) for x in X], dtype=float)
    hist = [float(np.min(f))]

    for t in range(T):
        idx = np.argsort(f)
        alpha, beta, delta = X[idx[0]], X[idx[1]], X[idx[2]]
        a = 2 - 2 * t / max(T - 1, 1)

        X_new = np.zeros_like(X)
        for i in range(n):
            r1, r2 = np.random.rand(d), np.random.rand(d)
            A1, C1 = 2 * a * r1 - a, 2 * r2
            D_alpha = np.abs(C1 * alpha - X[i])
            X1 = alpha - A1 * D_alpha

            r1, r2 = np.random.rand(d), np.random.rand(d)
            A2, C2 = 2 * a * r1 - a, 2 * r2
            D_beta = np.abs(C2 * beta - X[i])
            X2 = beta - A2 * D_beta

            r1, r2 = np.random.rand(d), np.random.rand(d)
            A3, C3 = 2 * a * r1 - a, 2 * r2
            D_delta = np.abs(C3 * delta - X[i])
            X3 = delta - A3 * D_delta

            X_new[i] = (X1 + X2 + X3) / 3.0

        X = clamp(X_new, lb, ub)
        f = np.array([func(x) for x in X], dtype=float)
        hist.append(float(np.min(f)))

    best_i = int(np.argmin(f))
    return X[best_i].copy(), float(f[best_i]), {"history_best": np.array(hist)}


def woa_opt(func, lb, ub, params: BaseOptParams, seed: int = 42):
    set_seed(seed)
    n, T, d = params.n_agents, params.iters, len(lb)
    X = lb + (ub - lb) * np.random.rand(n, d)
    f = np.array([func(x) for x in X], dtype=float)
    hist = [float(np.min(f))]

    for t in range(T):
        idx = int(np.argmin(f))
        best = X[idx].copy()
        a = 2 - 2 * t / max(T - 1, 1)

        for i in range(n):
            r1, r2 = np.random.rand(), np.random.rand()
            A = 2 * a * r1 - a
            C = 2 * r2
            p = np.random.rand()

            if p < 0.5:
                if abs(A) < 1:
                    D = np.abs(C * best - X[i])
                    X[i] = best - A * D
                else:
                    j = np.random.randint(n)
                    Xrand = X[j]
                    D = np.abs(C * Xrand - X[i])
                    X[i] = Xrand - A * D
            else:
                l = np.random.uniform(-1, 1)
                D = np.abs(best - X[i])
                X[i] = D * np.exp(l) * np.cos(2 * np.pi * l) + best

        X = clamp(X, lb, ub)
        f = np.array([func(x) for x in X], dtype=float)
        hist.append(float(np.min(f)))

    best_i = int(np.argmin(f))
    return X[best_i].copy(), float(f[best_i]), {"history_best": np.array(hist)}


def ga_opt(func, lb, ub, params: BaseOptParams, seed: int = 42):
    set_seed(seed)
    n, T, d = params.n_agents, params.iters, len(lb)
    X = lb + (ub - lb) * np.random.rand(n, d)
    f = np.array([func(x) for x in X], dtype=float)
    hist = [float(np.min(f))]

    elite_frac = 0.2
    mut_sigma = 0.1

    for _ in range(T):
        idx = np.argsort(f)
        elites = X[idx[:max(2, int(elite_frac * n))]]

        offspring = []
        while len(offspring) < n:
            p1 = elites[np.random.randint(len(elites))]
            p2 = elites[np.random.randint(len(elites))]
            alpha = np.random.rand(d)
            child = alpha * p1 + (1 - alpha) * p2
            child += mut_sigma * (ub - lb) * np.random.randn(d)
            child = clamp(child, lb, ub)
            offspring.append(child)

        X = np.array(offspring, dtype=float)
        f = np.array([func(x) for x in X], dtype=float)
        hist.append(float(np.min(f)))

    best_i = int(np.argmin(f))
    return X[best_i].copy(), float(f[best_i]), {"history_best": np.array(hist)}


def random_search_opt(func, lb, ub, params: BaseOptParams, seed: int = 42):
    set_seed(seed)
    n, T, d = params.n_agents, params.iters, len(lb)
    best_x = None
    best_f = np.inf
    hist = []

    for _ in range(T + 1):
        X = lb + (ub - lb) * np.random.rand(n, d)
        f = np.array([func(x) for x in X], dtype=float)
        i = int(np.argmin(f))
        if f[i] < best_f:
            best_f = float(f[i])
            best_x = X[i].copy()
        hist.append(best_f)

    return best_x, best_f, {"history_best": np.array(hist)}


# ======================================================================
# FINAL BENCHMARK SUITE
# ======================================================================

BENCHMARKS = {
    # Scalable unimodal
    "Sphere": (sphere, -5.0, 5.0, DEFAULT_D, "Unimodal"),
    "Rosenbrock": (rosenbrock, -5.0, 10.0, DEFAULT_D, "Unimodal"),
    "Zakharov": (zakharov, -5.0, 10.0, DEFAULT_D, "Unimodal"),
    "SumSquares": (sum_squares, -10.0, 10.0, DEFAULT_D, "Unimodal"),
    "BentCigar": (bent_cigar, -5.0, 5.0, DEFAULT_D, "Unimodal"),
    "Discus": (discus, -5.0, 5.0, DEFAULT_D, "Unimodal"),
    "Elliptic": (elliptic, -5.0, 5.0, DEFAULT_D, "Unimodal"),
    "RotatedHyperEllipsoid": (
        rotated_hyper_ellipsoid, -65.536, 65.536, DEFAULT_D, "Unimodal"
    ),
    "PowellSum": (powell_sum, -1.0, 1.0, DEFAULT_D, "Unimodal"),

    # Scalable multimodal
    "Rastrigin": (rastrigin, -5.12, 5.12, DEFAULT_D, "Multimodal"),
    "Ackley": (ackley, -32.0, 32.0, DEFAULT_D, "Multimodal"),
    "Griewank": (griewank, -600.0, 600.0, DEFAULT_D, "Multimodal"),
    "Schwefel": (schwefel, -500.0, 500.0, DEFAULT_D, "Multimodal"),
    "Levy": (levy, -10.0, 10.0, DEFAULT_D, "Multimodal"),
    "StyblinskiTang": (styblinski_tang, -5.0, 5.0, DEFAULT_D, "Multimodal"),
    "DixonPrice": (dixon_price, -10.0, 10.0, DEFAULT_D, "Multimodal"),
    "Michalewicz": (michalewicz, 0.0, np.pi, DEFAULT_D, "Multimodal"),
    "Alpine1": (alpine1, -10.0, 10.0, DEFAULT_D, "Multimodal"),
    "Quartic": (quartic, -1.28, 1.28, DEFAULT_D, "Multimodal"),
    "Salomon": (salomon, -100.0, 100.0, DEFAULT_D, "Multimodal"),
    "XinSheYangN2": (xin_she_yang_n2, -2*np.pi, 2*np.pi, DEFAULT_D, "Multimodal"),
    "XinSheYangN4": (xin_she_yang_n4, -10.0, 10.0, DEFAULT_D, "Multimodal"),

    # Trid standard domain depends on dimension: [-D^2, D^2].
    "Trid": (trid, -(DEFAULT_D**2), DEFAULT_D**2, DEFAULT_D, "Multimodal"),

    # Powell dimension must be a multiple of four.
    "Powell": (powell, -4.0, 5.0, 28, "Multimodal"),

    # Fixed-dimension
    "Booth": (booth, -10.0, 10.0, 2, "Fixed"),
    "Matyas": (matyas, -10.0, 10.0, 2, "Fixed"),
    "ThreeHumpCamel": (three_hump_camel, -5.0, 5.0, 2, "Fixed"),
    "SixHumpCamel": (six_hump_camel, -3.0, 3.0, 2, "Fixed"),
    "Beale": (beale, -4.5, 4.5, 2, "Fixed"),
    "GoldsteinPrice": (goldstein_price, -2.0, 2.0, 2, "Fixed"),
}



