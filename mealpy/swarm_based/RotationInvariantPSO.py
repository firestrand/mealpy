#!/usr/bin/env python
"""
Twelve Rotation-Invariant PSO Variants

Each variant addresses axis-bias weaknesses in standard PSO through different
strategies: coordinate-free updates, adaptive rotation frames, subspace learning,
and invariant coefficient computation.

All variants inherit from OriginalPSO and follow the mealpy Optimizer API.
"""

import numpy as np
from scipy.linalg import qr

from mealpy.optimizer import Optimizer
from mealpy.utils.agent import Agent


# ---------------------------------------------------------------------------
# Shared helper functions
# ---------------------------------------------------------------------------

def _apply_givens_rotation(vec, i, j, theta):
    """Apply a Givens rotation in-place to vec in the (i,j) plane."""
    ci, si = np.cos(theta), np.sin(theta)
    vi, vj = vec[i], vec[j]
    vec[i] = ci * vi - si * vj
    vec[j] = si * vi + ci * vj


def _apply_k_givens_to_vector(gen, vec, k, n):
    """Apply k random Givens rotations to vec. O(k) operations."""
    for _ in range(k):
        i, j = gen.choice(n, size=2, replace=False)
        theta = gen.uniform(0, 2 * np.pi)
        _apply_givens_rotation(vec, i, j, theta)


def _random_rotation_matrix(gen, n):
    """Generate a random orthogonal matrix via QR of random Gaussian."""
    H = gen.standard_normal((n, n))
    Q, R = qr(H, mode='economic')
    # Ensure proper rotation (det +1); treat zero diag entries as +1
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    # Multiply columns of Q by signs (avoids large matmul)
    Q = Q * signs[np.newaxis, :]
    if not np.all(np.isfinite(Q)):
        return np.eye(n)
    return Q


def _random_unit_vectors(gen, k, n):
    """Generate k random unit vectors in R^n."""
    vecs = gen.standard_normal((k, n))
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-30)
    return vecs / norms


def _orthogonal_complement(v, n, gen):
    """Return a random unit vector orthogonal to v."""
    u = gen.standard_normal(n)
    v_norm = np.linalg.norm(v)
    if v_norm < 1e-30:
        return u / (np.linalg.norm(u) + 1e-30)
    v_hat = v / v_norm
    u = u - np.dot(u, v_hat) * v_hat
    u_norm = np.linalg.norm(u)
    if u_norm < 1e-30:
        return _orthogonal_complement(v, n, gen)
    return u / u_norm


# ---------------------------------------------------------------------------
# Base class with shared PSO infrastructure
# ---------------------------------------------------------------------------

class _BasePSO(Optimizer):
    """Shared base for all rotation-invariant PSO variants.

    Provides standard PSO agent generation (velocity, local best) and
    velocity clamping. Subclasses override evolve().
    """

    def __init__(self, epoch=10000, pop_size=100, c1=2.05, c2=2.05, w=0.4, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.c1 = self.validator.check_float("c1", c1, (0, 5.0))
        self.c2 = self.validator.check_float("c2", c2, (0, 5.0))
        self.w = self.validator.check_float("w", w, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "c1", "c2", "w"])
        self.sort_flag = False
        self.is_parallelizable = False

    def initialize_variables(self):
        self.v_max = 0.5 * (self.problem.ub - self.problem.lb)
        self.v_min = -self.v_max

    def generate_empty_agent(self, solution=None):
        if solution is None:
            solution = self.problem.generate_solution(encoded=True)
        velocity = self.generator.uniform(self.v_min, self.v_max)
        local_pos = solution.copy()
        return Agent(solution=solution, velocity=velocity, local_solution=local_pos)

    def generate_agent(self, solution=None):
        agent = self.generate_empty_agent(solution)
        agent.target = self.get_target(agent.solution)
        agent.local_target = agent.target.copy()
        return agent

    def _clamp_velocity(self, velocity):
        return np.clip(velocity, self.v_min, self.v_max)

    def amend_solution(self, solution):
        condition = np.logical_and(self.problem.lb <= solution, solution <= self.problem.ub)
        pos_rand = self.generator.uniform(self.problem.lb, self.problem.ub)
        return np.where(condition, solution, pos_rand)


# ===========================================================================
# Variant 1: SymmetricBoundaryPSO
# ===========================================================================

class SymmetricBoundaryPSO(_BasePSO):
    """PSO with reflective boundary handling instead of random reset.

    When a particle leaves bounds, its position is reflected back with
    damping, preserving directional information rather than randomizing.
    """

    def __init__(self, epoch=10000, pop_size=100, c1=2.05, c2=2.05, w=0.4,
                 damping=0.5, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, c1=c1, c2=c2, w=w, **kwargs)
        self.damping = self.validator.check_float("damping", damping, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "c1", "c2", "w", "damping"])

    def amend_solution(self, solution):
        lb, ub = self.problem.lb, self.problem.ub
        pos = solution.copy()
        for d in range(len(pos)):
            if not np.isfinite(pos[d]):
                pos[d] = self.generator.uniform(lb[d], ub[d])
                continue
            max_iters = 50
            for _ in range(max_iters):
                if lb[d] <= pos[d] <= ub[d]:
                    break
                if pos[d] < lb[d]:
                    pos[d] = 2 * lb[d] - pos[d]
                if pos[d] > ub[d]:
                    pos[d] = 2 * ub[d] - pos[d]
                # Apply damping toward center
                mid = 0.5 * (lb[d] + ub[d])
                pos[d] = mid + self.damping * (pos[d] - mid)
            else:
                # Failed to converge — random reset
                pos[d] = self.generator.uniform(lb[d], ub[d])
        return pos

    def evolve(self, epoch):
        for idx in range(self.pop_size):
            r1 = self.generator.random(self.problem.n_dims)
            r2 = self.generator.random(self.problem.n_dims)
            cognitive = self.c1 * r1 * (self.pop[idx].local_solution - self.pop[idx].solution)
            social = self.c2 * r2 * (self.g_best.solution - self.pop[idx].solution)
            self.pop[idx].velocity = self._clamp_velocity(self.w * self.pop[idx].velocity + cognitive + social)
            pos_new = self.pop[idx].solution + self.pop[idx].velocity
            pos_new = self.correct_solution(pos_new)
            target = self.get_target(pos_new)
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx].update(solution=pos_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=pos_new.copy(), local_target=target.copy())


# ===========================================================================
# Variant 2: AntitheticDirectionPSO
# ===========================================================================

class AntitheticDirectionPSO(_BasePSO):
    """PSO using antithetic random vectors for cognitive/social components.

    Uses r for cognitive and (1-r) for social with the same random vector,
    reducing variance while maintaining isotropy.
    """

    def evolve(self, epoch):
        for idx in range(self.pop_size):
            r = self.generator.random(self.problem.n_dims)
            cognitive = self.c1 * r * (self.pop[idx].local_solution - self.pop[idx].solution)
            social = self.c2 * (1.0 - r) * (self.g_best.solution - self.pop[idx].solution)
            self.pop[idx].velocity = self._clamp_velocity(self.w * self.pop[idx].velocity + cognitive + social)
            pos_new = self.pop[idx].solution + self.pop[idx].velocity
            pos_new = self.correct_solution(pos_new)
            target = self.get_target(pos_new)
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx].update(solution=pos_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=pos_new.copy(), local_target=target.copy())


# ===========================================================================
# Variant 3: SparseRotationPSO
# ===========================================================================

class SparseRotationPSO(_BasePSO):
    """PSO that applies k random Givens rotations to the update vector.

    The cognitive+social update is rotated by k Givens rotations before
    being added to velocity. k defaults to sqrt(n_dims) and increases
    on stagnation.
    """

    def __init__(self, epoch=10000, pop_size=100, c1=2.05, c2=2.05, w=0.4,
                 k_rotations=0, stag_threshold=5, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, c1=c1, c2=c2, w=w, **kwargs)
        self.k_rotations = self.validator.check_int("k_rotations", k_rotations, [0, 10000])
        self.stag_threshold = self.validator.check_int("stag_threshold", stag_threshold, [1, 100])
        self.set_parameters(["epoch", "pop_size", "c1", "c2", "w", "k_rotations", "stag_threshold"])

    def initialize_variables(self):
        super().initialize_variables()
        n = self.problem.n_dims
        self._k = self.k_rotations if self.k_rotations > 0 else max(1, int(np.sqrt(n)))
        self._stag_count = 0
        self._prev_best_fit = None

    def evolve(self, epoch):
        # Track stagnation
        cur_fit = self.g_best.target.fitness
        if self._prev_best_fit is not None and cur_fit >= self._prev_best_fit:
            self._stag_count += 1
        else:
            self._stag_count = 0
        self._prev_best_fit = cur_fit

        # Increase rotations on stagnation
        k = self._k
        if self._stag_count >= self.stag_threshold:
            k = min(k * 2, self.problem.n_dims)

        n = self.problem.n_dims
        for idx in range(self.pop_size):
            r1 = self.generator.random(n)
            r2 = self.generator.random(n)
            update = (self.c1 * r1 * (self.pop[idx].local_solution - self.pop[idx].solution) +
                      self.c2 * r2 * (self.g_best.solution - self.pop[idx].solution))
            # Apply k Givens rotations to the update vector
            _apply_k_givens_to_vector(self.generator, update, k, n)
            self.pop[idx].velocity = self._clamp_velocity(self.w * self.pop[idx].velocity + update)
            pos_new = self.pop[idx].solution + self.pop[idx].velocity
            pos_new = self.correct_solution(pos_new)
            target = self.get_target(pos_new)
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx].update(solution=pos_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=pos_new.copy(), local_target=target.copy())


# ===========================================================================
# Variant 4: InvariantCoefficientPSO
# ===========================================================================

class InvariantCoefficientPSO(_BasePSO):
    """PSO with coefficients computed from rotation-invariant quantities.

    w, c1, c2, and noise sigma are computed from |p-x|, |g-x|,
    cos(angle between them), |v|, and alignment. Adds isotropic noise.
    """

    def __init__(self, epoch=10000, pop_size=100, c1=2.05, c2=2.05, w=0.4,
                 noise_scale=0.1, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, c1=c1, c2=c2, w=w, **kwargs)
        self.noise_scale = self.validator.check_float("noise_scale", noise_scale, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "c1", "c2", "w", "noise_scale"])

    def evolve(self, epoch):
        n = self.problem.n_dims
        for idx in range(self.pop_size):
            x = self.pop[idx].solution
            p = self.pop[idx].local_solution
            g = self.g_best.solution
            v = self.pop[idx].velocity

            dp = p - x
            dg = g - x
            dist_p = np.linalg.norm(dp) + 1e-30
            dist_g = np.linalg.norm(dg) + 1e-30
            v_norm = np.linalg.norm(v) + 1e-30

            # Rotation-invariant quantities
            cos_angle = np.dot(dp, dg) / (dist_p * dist_g)
            alignment = np.dot(v, dg) / (v_norm * dist_g)

            # Adaptive coefficients based on invariant quantities
            # When p and g are aligned (cos_angle~1), reduce cognitive, boost social
            c1_eff = self.c1 * (1.0 - 0.3 * max(0, cos_angle))
            c2_eff = self.c2 * (1.0 + 0.3 * max(0, cos_angle))
            # When velocity is misaligned with g-direction, increase correction
            w_eff = self.w * (0.5 + 0.5 * max(0, alignment))

            # Noise proportional to distance to best, scaled by invariant
            sigma = self.noise_scale * dist_g * (1.0 - abs(alignment))

            r1 = self.generator.random(n)
            r2 = self.generator.random(n)
            cognitive = c1_eff * r1 * dp
            social = c2_eff * r2 * dg
            noise = sigma * self.generator.standard_normal(n)

            self.pop[idx].velocity = self._clamp_velocity(w_eff * v + cognitive + social + noise)
            pos_new = x + self.pop[idx].velocity
            pos_new = self.correct_solution(pos_new)
            target = self.get_target(pos_new)
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx].update(solution=pos_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=pos_new.copy(), local_target=target.copy())


# ===========================================================================
# Variant 5: AngleBasedNeighborhoodPSO
# ===========================================================================

class AngleBasedNeighborhoodPSO(_BasePSO):
    """PSO where neighborhoods are defined by directional similarity.

    Each particle's social component uses the local best from the top-k
    directionally aligned peers (cosine similarity of direction-to-gbest).
    """

    def __init__(self, epoch=10000, pop_size=100, c1=2.05, c2=2.05, w=0.4,
                 k_neighbors=5, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, c1=c1, c2=c2, w=w, **kwargs)
        self.k_neighbors = self.validator.check_int("k_neighbors", k_neighbors, [2, 10000])
        self.set_parameters(["epoch", "pop_size", "c1", "c2", "w", "k_neighbors"])

    def evolve(self, epoch):
        n = self.problem.n_dims
        g = self.g_best.solution

        # Compute direction vectors from each particle to gbest
        directions = []
        for idx in range(self.pop_size):
            d = g - self.pop[idx].solution
            d_norm = np.linalg.norm(d) + 1e-30
            directions.append(d / d_norm)

        k = min(self.k_neighbors, self.pop_size)

        for idx in range(self.pop_size):
            # Find top-k directionally aligned neighbors
            similarities = np.array([
                np.dot(directions[idx], directions[j]) if j != idx else -2.0
                for j in range(self.pop_size)
            ])
            neighbor_ids = np.argsort(similarities)[-k:]

            # Local best from neighborhood
            local_best = self.pop[neighbor_ids[0]]
            for nid in neighbor_ids[1:]:
                if self.compare_target(self.pop[nid].local_target, local_best.local_target, self.problem.minmax):
                    local_best = self.pop[nid]

            r1 = self.generator.random(n)
            r2 = self.generator.random(n)
            cognitive = self.c1 * r1 * (self.pop[idx].local_solution - self.pop[idx].solution)
            social = self.c2 * r2 * (local_best.local_solution - self.pop[idx].solution)
            self.pop[idx].velocity = self._clamp_velocity(self.w * self.pop[idx].velocity + cognitive + social)
            pos_new = self.pop[idx].solution + self.pop[idx].velocity
            pos_new = self.correct_solution(pos_new)
            target = self.get_target(pos_new)
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx].update(solution=pos_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=pos_new.copy(), local_target=target.copy())


# ===========================================================================
# Variant 6: RotationSensitivityPSO
# ===========================================================================

class RotationSensitivityPSO(_BasePSO):
    """PSO that detects and corrects axis-lock via entropy monitoring.

    Tracks entropy of squared displacement components across recent
    successes. Low entropy (axis-lock) triggers random Givens rotations
    and increased noise. High entropy + progress reduces noise.
    """

    def __init__(self, epoch=10000, pop_size=100, c1=2.05, c2=2.05, w=0.4,
                 window_size=20, noise_base=0.01, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, c1=c1, c2=c2, w=w, **kwargs)
        self.window_size = self.validator.check_int("window_size", window_size, [5, 1000])
        self.noise_base = self.validator.check_float("noise_base", noise_base, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "c1", "c2", "w", "window_size", "noise_base"])

    def initialize_variables(self):
        super().initialize_variables()
        self._success_disps = []  # Recent successful displacements
        self._noise_level = self.noise_base

    def _compute_entropy(self):
        """Compute normalized entropy of squared displacement components."""
        if len(self._success_disps) < 3:
            return 1.0  # Assume high entropy when data is scarce
        disps = np.array(self._success_disps[-self.window_size:])
        sq = np.mean(disps ** 2, axis=0)
        total = np.sum(sq) + 1e-30
        probs = sq / total
        probs = probs[probs > 1e-30]
        entropy = -np.sum(probs * np.log(probs))
        max_entropy = np.log(len(sq)) + 1e-30
        return entropy / max_entropy

    def evolve(self, epoch):
        n = self.problem.n_dims
        entropy = self._compute_entropy()

        # Adapt noise: low entropy -> more noise + rotations
        if entropy < 0.5:
            self._noise_level = min(self.noise_base * 5, 0.5)
            k_rot = max(1, int(np.sqrt(n)))
        else:
            self._noise_level = max(self.noise_base * 0.5, 1e-4)
            k_rot = 0

        for idx in range(self.pop_size):
            r1 = self.generator.random(n)
            r2 = self.generator.random(n)
            update = (self.c1 * r1 * (self.pop[idx].local_solution - self.pop[idx].solution) +
                      self.c2 * r2 * (self.g_best.solution - self.pop[idx].solution))

            if k_rot > 0:
                _apply_k_givens_to_vector(self.generator, update, k_rot, n)

            # Isotropic noise
            range_scale = np.linalg.norm(self.problem.ub - self.problem.lb) + 1e-30
            noise = self._noise_level * range_scale * self.generator.standard_normal(n) / np.sqrt(n)

            self.pop[idx].velocity = self._clamp_velocity(self.w * self.pop[idx].velocity + update + noise)
            pos_new = self.pop[idx].solution + self.pop[idx].velocity
            old_pos = self.pop[idx].solution.copy()
            pos_new = self.correct_solution(pos_new)
            target = self.get_target(pos_new)
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self._success_disps.append(pos_new - old_pos)
                if len(self._success_disps) > self.window_size * 2:
                    self._success_disps = self._success_disps[-self.window_size:]
                self.pop[idx].update(solution=pos_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=pos_new.copy(), local_target=target.copy())


# ===========================================================================
# Variant 7: SuccessAdaptiveFramePSO
# ===========================================================================

class SuccessAdaptiveFramePSO(_BasePSO):
    """PSO with an adaptive orthogonal coordinate frame.

    Maintains an orthogonal transform Q. Performs PSO update in the
    rotated frame, then transforms back. Adapts rotation strength rho
    based on success rate.
    """

    def __init__(self, epoch=10000, pop_size=100, c1=2.05, c2=2.05, w=0.4,
                 rho_init=0.1, adapt_rate=0.1, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, c1=c1, c2=c2, w=w, **kwargs)
        self.rho_init = self.validator.check_float("rho_init", rho_init, (0, 1.0))
        self.adapt_rate = self.validator.check_float("adapt_rate", adapt_rate, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "c1", "c2", "w", "rho_init", "adapt_rate"])

    def initialize_variables(self):
        super().initialize_variables()
        n = self.problem.n_dims
        self._Q = np.eye(n)
        self._rho = self.rho_init
        self._success_count = 0
        self._total_count = 0

    def evolve(self, epoch):
        n = self.problem.n_dims
        Q = self._Q

        # Adapt Q by applying random Givens rotations scaled by rho
        if self._rho > 0.01:
            k = max(1, int(self._rho * n))
            for _ in range(k):
                i, j = self.generator.choice(n, size=2, replace=False)
                theta = self._rho * self.generator.standard_normal()
                c, s = np.cos(theta), np.sin(theta)
                # Apply Givens rotation directly to Q columns (avoids full matmul)
                qi = Q[:, i].copy()
                qj = Q[:, j].copy()
                Q[:, i] = c * qi - s * qj
                Q[:, j] = s * qi + c * qj
            # Re-orthogonalize to prevent numerical drift
            Q, _ = qr(Q)
            if not np.all(np.isfinite(Q)):
                Q = np.eye(n)
            self._Q = Q

        self._success_count = 0
        self._total_count = 0

        for idx in range(self.pop_size):
            x = self.pop[idx].solution
            p = self.pop[idx].local_solution
            g = self.g_best.solution
            v = self.pop[idx].velocity

            # Transform to rotated frame
            x_r = Q.T @ x
            p_r = Q.T @ p
            g_r = Q.T @ g
            v_r = Q.T @ v

            r1 = self.generator.random(n)
            r2 = self.generator.random(n)
            cognitive = self.c1 * r1 * (p_r - x_r)
            social = self.c2 * r2 * (g_r - x_r)
            v_r_new = self.w * v_r + cognitive + social

            # Transform back
            v_new = self._clamp_velocity(Q @ v_r_new)
            self.pop[idx].velocity = v_new
            pos_new = x + v_new
            pos_new = self.correct_solution(pos_new)
            target = self.get_target(pos_new)
            self._total_count += 1
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self._success_count += 1
                self.pop[idx].update(solution=pos_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=pos_new.copy(), local_target=target.copy())

        # Adapt rho based on success rate
        if self._total_count > 0:
            sr = self._success_count / self._total_count
            if sr > 0.3:
                self._rho *= (1 - self.adapt_rate)
            else:
                self._rho = min(self._rho * (1 + self.adapt_rate), 1.0)


# ===========================================================================
# Variant 8: RadialTangentialPSO
# ===========================================================================

class RadialTangentialPSO(_BasePSO):
    """PSO with radial-tangential decomposition of movement.

    Decomposes movement into radial (toward gbest) and tangential
    components. Adapts tangential gain based on fitness improvement
    ratios (no extra NFE - uses history).
    """

    def __init__(self, epoch=10000, pop_size=100, c1=2.05, c2=2.05, w=0.4,
                 gamma_init=0.5, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, c1=c1, c2=c2, w=w, **kwargs)
        self.gamma_init = self.validator.check_float("gamma_init", gamma_init, (0, 2.0))
        self.set_parameters(["epoch", "pop_size", "c1", "c2", "w", "gamma_init"])

    def initialize_variables(self):
        super().initialize_variables()
        self._gamma = self.gamma_init
        self._prev_fitnesses = None

    def evolve(self, epoch):
        n = self.problem.n_dims

        # Adapt gamma based on swarm improvement
        cur_fitnesses = np.array([p.target.fitness for p in self.pop])
        if self._prev_fitnesses is not None:
            improvements = self._prev_fitnesses - cur_fitnesses  # positive = improved
            mean_imp = np.mean(improvements)
            if mean_imp > 0:
                self._gamma *= 0.95  # Converging well, reduce tangential
            else:
                self._gamma = min(self._gamma * 1.1, 2.0)  # Stagnating, explore
        self._prev_fitnesses = cur_fitnesses.copy()

        for idx in range(self.pop_size):
            x = self.pop[idx].solution
            g = self.g_best.solution
            p = self.pop[idx].local_solution

            # Standard PSO update
            r1 = self.generator.random(n)
            r2 = self.generator.random(n)
            update = (self.c1 * r1 * (p - x) + self.c2 * r2 * (g - x))

            # Decompose into radial and tangential
            radial_dir = g - x
            radial_norm = np.linalg.norm(radial_dir) + 1e-30
            radial_hat = radial_dir / radial_norm

            radial_component = np.dot(update, radial_hat) * radial_hat
            tangential_component = update - radial_component

            # Reconstruct with adaptive tangential gain
            update = radial_component + self._gamma * tangential_component

            self.pop[idx].velocity = self._clamp_velocity(self.w * self.pop[idx].velocity + update)
            pos_new = x + self.pop[idx].velocity
            pos_new = self.correct_solution(pos_new)
            target = self.get_target(pos_new)
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx].update(solution=pos_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=pos_new.copy(), local_target=target.copy())


# ===========================================================================
# Variant 9: LowRankOperatorPSO
# ===========================================================================

class LowRankOperatorPSO(_BasePSO):
    """PSO replacing element-wise r*(p-x) with a low-rank linear operator.

    Instead of r⊙(p-x), uses A(p-x) = sum_i lambda_i (u_i . (p-x)) u_i
    where u_i are random unit vectors. O(k*n) per particle.
    """

    def __init__(self, epoch=10000, pop_size=100, c1=2.05, c2=2.05, w=0.4,
                 rank=0, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, c1=c1, c2=c2, w=w, **kwargs)
        self.rank = self.validator.check_int("rank", rank, [0, 10000])
        self.set_parameters(["epoch", "pop_size", "c1", "c2", "w", "rank"])

    def initialize_variables(self):
        super().initialize_variables()
        n = self.problem.n_dims
        self._rank = self.rank if self.rank > 0 else max(2, int(np.sqrt(n)))

    def _low_rank_multiply(self, diff):
        """Apply low-rank random operator to difference vector."""
        n = self.problem.n_dims
        k = self._rank
        U = _random_unit_vectors(self.generator, k, n)
        lambdas = self.generator.random(k)
        result = np.zeros(n)
        for i in range(k):
            result += lambdas[i] * np.dot(U[i], diff) * U[i]
        return result

    def evolve(self, epoch):
        for idx in range(self.pop_size):
            x = self.pop[idx].solution
            p = self.pop[idx].local_solution
            g = self.g_best.solution

            cognitive = self.c1 * self._low_rank_multiply(p - x)
            social = self.c2 * self._low_rank_multiply(g - x)

            self.pop[idx].velocity = self._clamp_velocity(self.w * self.pop[idx].velocity + cognitive + social)
            pos_new = x + self.pop[idx].velocity
            pos_new = self.correct_solution(pos_new)
            target = self.get_target(pos_new)
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx].update(solution=pos_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=pos_new.copy(), local_target=target.copy())


# ===========================================================================
# Variant 10: AdaptiveSubspacePSO
# ===========================================================================

class AdaptiveSubspacePSO(_BasePSO):
    """PSO that learns an active subspace from successful displacements.

    Buffers successful displacements, computes SVD to learn the active
    subspace. Updates in subspace + attenuated noise in complement.
    """

    def __init__(self, epoch=10000, pop_size=100, c1=2.05, c2=2.05, w=0.4,
                 buffer_size=50, subspace_dim=0, complement_noise=0.01, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, c1=c1, c2=c2, w=w, **kwargs)
        self.buffer_size = self.validator.check_int("buffer_size", buffer_size, [10, 10000])
        self.subspace_dim = self.validator.check_int("subspace_dim", subspace_dim, [0, 10000])
        self.complement_noise = self.validator.check_float("complement_noise", complement_noise, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "c1", "c2", "w", "buffer_size", "subspace_dim", "complement_noise"])

    def initialize_variables(self):
        super().initialize_variables()
        n = self.problem.n_dims
        self._disp_buffer = []
        self._k = self.subspace_dim if self.subspace_dim > 0 else max(2, int(np.sqrt(n)))
        self._U = None  # Subspace basis

    def _update_subspace(self):
        if len(self._disp_buffer) < self._k + 1:
            return
        D = np.array(self._disp_buffer[-self.buffer_size:])
        try:
            U, S, _ = np.linalg.svd(D, full_matrices=False)
            self._U = _  # Vt[:k] gives top-k right singular vectors
            # Use top-k right singular vectors as subspace basis
            k = min(self._k, len(S))
            self._U = _[:k]  # shape (k, n)
        except np.linalg.LinAlgError:
            self._U = None

    def evolve(self, epoch):
        n = self.problem.n_dims

        # Update subspace every few epochs
        if epoch % 5 == 0:
            self._update_subspace()

        for idx in range(self.pop_size):
            x = self.pop[idx].solution
            p = self.pop[idx].local_solution
            g = self.g_best.solution
            v = self.pop[idx].velocity

            r1 = self.generator.random(n)
            r2 = self.generator.random(n)
            update = (self.c1 * r1 * (p - x) + self.c2 * r2 * (g - x))

            if self._U is not None and len(self._U) > 0:
                # Project update into subspace
                U = self._U  # (k, n)
                proj = U.T @ (U @ update)  # Project onto subspace
                complement = update - proj
                update = proj + self.complement_noise * complement

            # Add small isotropic noise in complement space
            noise = self.complement_noise * np.linalg.norm(self.problem.ub - self.problem.lb) * \
                    self.generator.standard_normal(n) / (np.sqrt(n) + 1e-30)

            self.pop[idx].velocity = self._clamp_velocity(self.w * v + update + noise)
            pos_new = x + self.pop[idx].velocity
            old_pos = x.copy()
            pos_new = self.correct_solution(pos_new)
            target = self.get_target(pos_new)
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self._disp_buffer.append(pos_new - old_pos)
                if len(self._disp_buffer) > self.buffer_size * 2:
                    self._disp_buffer = self._disp_buffer[-self.buffer_size:]
                self.pop[idx].update(solution=pos_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=pos_new.copy(), local_target=target.copy())


# ===========================================================================
# Variant 11: WhitenedPSO
# ===========================================================================

class WhitenedPSO(_BasePSO):
    """PSO operating in whitened coordinates via online covariance estimation.

    Maintains a shrinkage covariance estimate of the population.
    Performs low-rank eigendecomposition periodically and operates
    PSO in whitened coordinates.
    """

    def __init__(self, epoch=10000, pop_size=100, c1=2.05, c2=2.05, w=0.4,
                 update_interval=10, shrinkage=0.1, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, c1=c1, c2=c2, w=w, **kwargs)
        self.update_interval = self.validator.check_int("update_interval", update_interval, [1, 1000])
        self.shrinkage = self.validator.check_float("shrinkage", shrinkage, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "c1", "c2", "w", "update_interval", "shrinkage"])

    def initialize_variables(self):
        super().initialize_variables()
        n = self.problem.n_dims
        self._W = np.eye(n)  # Whitening transform
        self._W_inv = np.eye(n)  # Inverse whitening

    def _update_whitening(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self._try_update_whitening()

    def _try_update_whitening(self):
        n = self.problem.n_dims
        positions = np.array([p.solution for p in self.pop])
        if not np.all(np.isfinite(positions)):
            return
        mean = np.mean(positions, axis=0)
        centered = positions - mean

        # Shrinkage covariance
        denom = max(len(positions) - 1, 1)
        C = (centered.T @ centered) / denom
        if not np.all(np.isfinite(C)):
            return
        C = (1 - self.shrinkage) * C + self.shrinkage * np.eye(n)

        try:
            eigenvals, eigenvecs = np.linalg.eigh(C)
            eigenvals = np.maximum(eigenvals, 1e-10)
            D_inv_sqrt = np.diag(1.0 / np.sqrt(eigenvals))
            D_sqrt = np.diag(np.sqrt(eigenvals))
            W = eigenvecs @ D_inv_sqrt @ eigenvecs.T
            W_inv = eigenvecs @ D_sqrt @ eigenvecs.T
            if np.all(np.isfinite(W)) and np.all(np.isfinite(W_inv)):
                self._W = W
                self._W_inv = W_inv
        except np.linalg.LinAlgError:
            pass

    def evolve(self, epoch):
        n = self.problem.n_dims

        if epoch % self.update_interval == 0:
            self._update_whitening()

        W = self._W
        W_inv = self._W_inv

        for idx in range(self.pop_size):
            x = self.pop[idx].solution
            p = self.pop[idx].local_solution
            g = self.g_best.solution
            v = self.pop[idx].velocity

            # Transform to whitened space
            x_w = W @ x
            p_w = W @ p
            g_w = W @ g
            v_w = W @ v

            r1 = self.generator.random(n)
            r2 = self.generator.random(n)
            cognitive = self.c1 * r1 * (p_w - x_w)
            social = self.c2 * r2 * (g_w - x_w)
            v_w_new = self.w * v_w + cognitive + social

            # Transform back
            v_new = self._clamp_velocity(W_inv @ v_w_new)
            self.pop[idx].velocity = v_new
            pos_new = x + v_new
            pos_new = self.correct_solution(pos_new)
            target = self.get_target(pos_new)
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx].update(solution=pos_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=pos_new.copy(), local_target=target.copy())


# ===========================================================================
# Variant 12: MultiFrameIslandPSO
# ===========================================================================

class MultiFrameIslandPSO(_BasePSO):
    """PSO with multiple sub-populations, each with its own rotation frame.

    Each island has its own orthogonal rotation frame. Periodic migration
    of particles AND frames between islands. Blended frames are
    re-orthogonalized via QR.
    """

    def __init__(self, epoch=10000, pop_size=100, c1=2.05, c2=2.05, w=0.4,
                 n_islands=4, migration_interval=10, migration_rate=0.2, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, c1=c1, c2=c2, w=w, **kwargs)
        self.n_islands = self.validator.check_int("n_islands", n_islands, [2, 100])
        self.migration_interval = self.validator.check_int("migration_interval", migration_interval, [1, 1000])
        self.migration_rate = self.validator.check_float("migration_rate", migration_rate, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "c1", "c2", "w",
                             "n_islands", "migration_interval", "migration_rate"])

    def initialize_variables(self):
        super().initialize_variables()
        n = self.problem.n_dims
        # Assign particles to islands
        self._island_size = max(1, self.pop_size // self.n_islands)
        self._island_frames = [_random_rotation_matrix(self.generator, n)
                               for _ in range(self.n_islands)]
        self._island_bests = [None] * self.n_islands

    def _get_island_id(self, idx):
        return min(idx // self._island_size, self.n_islands - 1)

    def _migrate(self):
        """Migrate particles and blend frames between adjacent islands."""
        n_migrate = max(1, int(self._island_size * self.migration_rate))

        for i in range(self.n_islands):
            j = (i + 1) % self.n_islands
            # Get particle indices for each island
            i_start = i * self._island_size
            i_end = min(i_start + self._island_size, self.pop_size)
            j_start = j * self._island_size
            j_end = min(j_start + self._island_size, self.pop_size)

            if i_end <= i_start or j_end <= j_start:
                continue

            # Swap n_migrate random particles
            actual_migrate = min(n_migrate, i_end - i_start, j_end - j_start)
            i_indices = self.generator.choice(range(i_start, i_end), size=actual_migrate, replace=False)
            j_indices = self.generator.choice(range(j_start, j_end), size=actual_migrate, replace=False)

            for ii, jj in zip(i_indices, j_indices):
                self.pop[ii], self.pop[jj] = self.pop[jj], self.pop[ii]

            # Blend frames: average and re-orthogonalize
            blended = 0.8 * self._island_frames[i] + 0.2 * self._island_frames[j]
            Q, _ = qr(blended)
            self._island_frames[i] = Q

    def evolve(self, epoch):
        n = self.problem.n_dims

        # Migration
        if epoch > 0 and epoch % self.migration_interval == 0:
            self._migrate()

        # Update island bests
        for i in range(self.n_islands):
            i_start = i * self._island_size
            i_end = min(i_start + self._island_size, self.pop_size)
            best = None
            for idx in range(i_start, i_end):
                if best is None or self.compare_target(self.pop[idx].target, best.target, self.problem.minmax):
                    best = self.pop[idx]
            self._island_bests[i] = best

        for idx in range(self.pop_size):
            island_id = self._get_island_id(idx)
            Q = self._island_frames[island_id]
            island_best = self._island_bests[island_id]

            x = self.pop[idx].solution
            p = self.pop[idx].local_solution
            # Use island best instead of global best
            g = island_best.solution if island_best is not None else self.g_best.solution
            v = self.pop[idx].velocity

            # Transform to island's rotated frame
            x_r = Q.T @ x
            p_r = Q.T @ p
            g_r = Q.T @ g
            v_r = Q.T @ v

            r1 = self.generator.random(n)
            r2 = self.generator.random(n)
            cognitive = self.c1 * r1 * (p_r - x_r)
            social = self.c2 * r2 * (g_r - x_r)
            v_r_new = self.w * v_r + cognitive + social

            # Transform back
            v_new = self._clamp_velocity(Q @ v_r_new)
            self.pop[idx].velocity = v_new
            pos_new = x + v_new
            pos_new = self.correct_solution(pos_new)
            target = self.get_target(pos_new)
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx].update(solution=pos_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=pos_new.copy(), local_target=target.copy())
