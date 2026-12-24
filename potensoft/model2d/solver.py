"""Bound constrained regularised least squares for cell models.

Every cell inversion of this package reduces to

    minimise  || A x - y ||^2 + mu (x - r)^T Q (x - r)    subject to  l <= x <= u

with A = W J (weighted sensitivities, few rows), Q a sparse positive
semi-definite regularisation matrix and r a reference model.  It is solved
exactly by a projected Newton method (Bertsekas, 1982): the active set is
identified from the projected gradient and the Newton step on the free
variables uses the Woodbury identity, so only Q (sparse) is factorised and
the dense part is a small matrix of the size of the data.  The
factorisation and the eigen decomposition of  A_F Q_FF^-1 A_F^T  are cached
per free set, so a sweep over mu (target misfit, L-curve) costs little more
than one solve.

Every new free set costs one sparse solve per datum, and large problems (3-D
meshes) change the free set many times on their way to the solution.  Above
``large_size`` unknowns the solver therefore first runs the primal-dual
active set method (Hintermueller et al., 2002), which moves whole groups of
variables on or off their limits in one step and usually stops after a few
free sets; if it cycles, the projected Newton iterations finish the job from
its point.  Both end at the same minimiser.

Hintermueller, M., Ito, K., Kunisch, K. (2002). The primal-dual active set
strategy as a semismooth Newton method. SIAM Journal on Optimization 13(3),
865-888. https://doi.org/10.1137/S1052623401383558

References
Bertsekas, D. P. (1982). Projected Newton methods for optimization problems
with simple constraints. SIAM Journal on Control and Optimization 20(2),
221-246. https://doi.org/10.1137/0320018
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class _Reduced:
    """Factorisation of the regularisation matrix on a free set, with the data-space eigensystem."""

    def __init__(self, A, Q, free, ridge):
        self.free = free
        Af = A[:, free]
        Qf = Q[free][:, free].tocsc()
        if ridge > 0:
            Qf = Qf + sp.identity(Qf.shape[0], format="csc") * ridge
        self.is_identity = False
        self.lu = spla.splu(Qf)
        self.Z0 = self.lu.solve(np.asfortranarray(Af.T))          # Q^-1 A^T   (nF x m)
        K = Af @ self.Z0
        K = 0.5 * (K + K.T)
        lam, V = np.linalg.eigh(K)
        self.lam = np.clip(lam, 0.0, None)
        self.V = V
        self.Af = Af

    def solve(self, v, mu):
        """(A_F^T A_F + mu Q_FF)^-1 v"""
        q = self.lu.solve(v) / mu
        t = self.Af @ q
        t = self.V @ ((self.V.T @ t) / (1.0 + self.lam / mu))
        return q - (self.Z0 / mu) @ t


class BoxQP:
    """Projected Newton solver for  ||A x - y||^2 + mu (x - r)^T Q (x - r),  l <= x <= u."""

    def reg_value(self, x, b):
        return float(x @ (self.Q @ x) - 2.0 * (b @ x))

    def __init__(self, A, y, Q, lower, upper, ridge: float = 0.0):
        self.A = np.ascontiguousarray(A, float)
        self.y = np.asarray(y, float)
        self.Q = sp.csr_matrix(Q)
        n = self.A.shape[1]
        self.lower = np.broadcast_to(np.asarray(lower, float), (n,)).copy()
        self.upper = np.broadcast_to(np.asarray(upper, float), (n,)).copy()
        if np.any(self.lower > self.upper):
            raise ValueError("a lower limit is above its upper limit")
        dq = self.Q.diagonal()
        scale = float(np.mean(dq[dq > 0])) if np.any(dq > 0) else 1.0
        self.ridge = ridge if ridge > 0 else 1e-10 * scale
        self._cache = {}
        self.diag_AtA = np.einsum("ij,ij->j", self.A, self.A)
        self.large_size = 4000
        self.stats = dict(factorisations=0, pdas_iterations=0, pdas_failures=0)

    def _reduced(self, free):
        key = free.tobytes()
        red = self._cache.get(key)
        if red is None:
            if len(self._cache) > 6:
                self._cache.pop(next(iter(self._cache)))
            red = _Reduced(self.A, self.Q, free, self.ridge)
            self.stats["factorisations"] += 1
            self._cache[key] = red
        return red

    def objective(self, x, mu, b):
        res = self.A @ x - self.y
        return float(res @ res + mu * (x @ (self.Q @ x) - 2.0 * (b @ x)))

    def gradient(self, x, mu, b):
        return 2.0 * (self.A.T @ (self.A @ x - self.y) + mu * (self.Q @ x - b))

    def solve(self, mu: float, r=None, x0=None, tol: float = 1e-10, maxit: int = 200, b=None):
        """Minimiser for trade-off ``mu``.  The regularisation is (x - r)^T Q (x - r), or more
        generally x^T Q x - 2 b^T x (pass ``b`` instead of ``r``)."""
        n = self.A.shape[1]
        if b is None:
            b = np.zeros(n) if r is None else self.Q @ np.asarray(r, float)
        r = np.asarray(b, float)
        lo, hi = self.lower, self.upper
        x = np.clip(np.zeros(n) if x0 is None else np.asarray(x0, float), lo, hi)
        if n >= self.large_size and np.any(np.isfinite(lo) | np.isfinite(hi)):
            xp, done = self._pdas(mu, r, x)
            if done:
                return xp
            if self.objective(xp, mu, r) < self.objective(x, mu, r):
                x = xp
        f = self.objective(x, mu, r)
        diagH = 2.0 * (self.diag_AtA + mu * (self.Q.diagonal() + self.ridge))
        gscale = None
        for it in range(maxit):
            g = self.gradient(x, mu, r)
            if gscale is None:
                gscale = max(np.max(np.abs(g)), 1e-300)
            pg = x - np.clip(x - g / diagH, lo, hi)
            pgn = np.max(np.abs(pg * diagH))
            if pgn <= tol * gscale:
                break
            eps = min(1e-8 * (1 + np.abs(hi - lo)).max(initial=1.0), float(np.max(np.abs(pg))))
            act = ((x <= lo + eps) & (g > 0)) | ((x >= hi - eps) & (g < 0))
            free = ~act
            d = np.zeros(n)
            if free.any():
                red = self._reduced(free)
                d[free] = -red.solve(0.5 * g[free], mu)
            d[act] = -g[act] / diagH[act]
            alpha = 1.0
            accepted = False
            for _ in range(40):
                xn = np.clip(x + alpha * d, lo, hi)
                fn = self.objective(xn, mu, r)
                dec = -(g[free] @ (alpha * d[free])) + g[act] @ (x[act] - xn[act])
                if f - fn >= 1e-4 * dec or (f - fn >= 0 and dec <= 1e-300):
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break
            step = np.max(np.abs(xn - x))
            x, f = xn, fn
            if step <= 1e-13 * (1 + np.max(np.abs(x))):
                break
        return x

    def misfit(self, x):
        res = self.A @ x - self.y
        return float(res @ res)

    def _pdas(self, mu, b, x0, maxit: int = 25):
        """Primal-dual active set iterations; returns (x, converged)."""
        lo, hi = self.lower, self.upper
        c = self.A.T @ self.y + mu * b

        def Hx(v):
            return self.A.T @ (self.A @ v) + mu * (self.Q @ v + self.ridge * v)
        kap = self.diag_AtA + mu * (self.Q.diagonal() + self.ridge)
        x = x0.copy()
        lam = c - Hx(x)
        inside = (x > lo) & (x < hi)
        lam[inside] = 0.0
        seen = set()
        last = None
        best, fbest = x.copy(), self.objective(x, mu, b)
        for it in range(maxit):
            up = x + lam / kap > hi
            dn = (x + lam / kap < lo) & ~up
            key = up.tobytes() + dn.tobytes()
            if key in seen:
                self.stats["pdas_failures"] += it > 0 and key != last
                return best, key == last
            seen.add(key)
            last = key
            free = ~(up | dn)
            xa = np.where(up, hi, np.where(dn, lo, 0.0))
            x = xa.copy()
            if free.any():
                rhs = (c - Hx(xa))[free]
                x[free] = self._reduced(free).solve(rhs, mu)
            self.stats["pdas_iterations"] += 1
            lam = c - Hx(x)
            lam[free] = 0.0
            xc = np.clip(x, lo, hi)
            fc = self.objective(xc, mu, b)
            if fc < fbest:
                best, fbest = xc, fc
        self.stats["pdas_failures"] += 1
        return best, False


def box_least_squares(A, y, lower, upper, eps: float = 0.0, tol: float = 1e-9, maxit: int = 100):
    """min ||A x - y||^2 + eps ||x||^2 subject to lower <= x <= upper, by a primal-dual interior
    point method.  The Newton systems  (A^T A + diag)  are solved with the Woodbury identity, so a
    step costs O(n m^2) for m data and n unknowns.  Used where many unknowns end at a limit (the
    bound problem), which active-set steps identify slowly."""
    A = np.asarray(A, float)
    y = np.asarray(y, float)
    m, n = A.shape
    l = np.broadcast_to(np.asarray(lower, float), (n,)).astype(float)
    u = np.broadcast_to(np.asarray(upper, float), (n,)).astype(float)
    c = A.T @ y
    x = 0.5 * (l + u)
    width = np.maximum(u - l, 1e-300)
    zl = np.ones(n) * np.max(np.abs(c)) / np.max(width) + 1e-12
    zu = zl.copy()
    I_m = np.eye(m)
    for it in range(maxit):
        sl, su = x - l, u - x
        Hx = A.T @ (A @ x) + eps * x
        rd = Hx - c - zl + zu
        gap = (sl @ zl + su @ zu) / (2 * n)
        if np.max(np.abs(rd)) <= tol * (1 + np.max(np.abs(c))) and gap <= tol * (1 + abs(x @ c)) / n:
            break
        sigma = 0.1 if it > 3 else 0.3
        mu_t = sigma * gap
        E = eps + zl / sl + zu / su
        rhs = -rd + (mu_t / sl - zl) - (mu_t / su - zu)
        Ei = 1.0 / E
        AE = A * Ei
        S = I_m + AE @ A.T
        t = np.linalg.solve(S, AE @ rhs)
        dx = Ei * rhs - Ei * (A.T @ t)
        dzl = (mu_t - sl * zl - zl * dx) / sl
        dzu = (mu_t - su * zu + zu * dx) / su
        alpha = 1.0
        for v, dv in ((sl, dx), (su, -dx), (zl, dzl), (zu, dzu)):
            neg = dv < 0
            if neg.any():
                alpha = min(alpha, 0.995 * float(np.min(-v[neg] / dv[neg])))
        x = x + alpha * dx
        zl = zl + alpha * dzl
        zu = zu + alpha * dzu
    return np.clip(x, l, u)


def smallest_feasible_bound(A, y, tolerance, pointwise: bool = False, lo=0.0, hi=None, rel_tol=1e-3):
    """Smallest B such that some x with |x| <= B fits the data (Parker, 1974, on the mesh).

    ``A`` and ``y`` are the unweighted sensitivities and data; ``tolerance`` is
    the allowed RMS misfit (or the largest misfit at every point when
    ``pointwise``), in data units.  Limits below this value cannot fit the data.

    Parker, R. L. (1974). Best bounds on density and depth from gravity data.
    Geophysics 39(5), 644-649. https://doi.org/10.1190/1.1440454
    """
    A = np.asarray(A, float)
    y = np.asarray(y, float)
    m, n = A.shape
    if pointwise:
        from scipy.optimize import linprog
        c = np.zeros(n + 1)
        c[-1] = 1.0
        I = sp.identity(n, format="csr")
        one = sp.csr_matrix(np.ones((n, 1)))
        Aub = sp.vstack([sp.hstack([I, -one]), sp.hstack([-I, -one]),
                         sp.hstack([sp.csr_matrix(A), sp.csr_matrix((m, 1))]),
                         sp.hstack([sp.csr_matrix(-A), sp.csr_matrix((m, 1))])]).tocsr()
        bub = np.concatenate([np.zeros(2 * n), y + tolerance, -(y - tolerance)])
        res = linprog(c, A_ub=Aub, b_ub=bub, bounds=[(None, None)] * n + [(0, None)], method="highs")
        if not res.success:
            raise RuntimeError(f"bound problem not solved: {res.message}")
        return float(res.x[-1])
    target = m * tolerance ** 2
    if hi is None:
        # an unbounded least squares model fits (m << n); its largest value is an upper bracket
        x_ls = np.linalg.lstsq(A, y, rcond=None)[0]
        hi = float(np.max(np.abs(x_ls))) * 1.01 + 1e-12
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        x = box_least_squares(A, y, -mid, mid, eps=1e-10 * float(np.mean(np.einsum("ij,ij->j", A, A))))
        r = A @ x - y
        if r @ r <= target:
            hi = mid
        else:
            lo = mid
        if hi - lo <= rel_tol * hi:
            break
    return float(hi)
