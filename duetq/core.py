"""Exact small-scale laboratory for joint codebook/assignment optimisation.

Model (the lab's own formalisation, inspired by the DuetQ abstract,
arXiv:2612.41241; only the abstract was read, so this is NOT a
reproduction of the DuetQ algorithm, its reformulation, or its
experiments):

  * A layer has scalar weights ``w_i`` (exact ``Fraction``) and a
    diagonal Hessian proxy ``h_i > 0``.  A codebook of ``k`` levels
    ``c_0..c_{k-1}`` with assignment ``a_i`` costs the layer-wise
    reconstruction loss ``sum_i h_i (w_i - c_{a_i})^2``.
  * The exact oracle is the classic 1-D k-means dynamic program over
    contiguous segments of the sorted weights (optimal clusters are
    contiguous in 1-D even with per-point weights), cross-checked
    against brute force over all ``k^n`` assignments.
  * Lloyd alternation (nearest assignment, weighted-centroid update)
    is the "exact subproblem" alternation: each half-step is solved
    exactly, so the loss is monotone -- but it still lands in local
    minima.  Sloppy variants (unweighted centroid under a skewed
    Hessian, nearest assignment under a correlated Hessian) break
    monotonicity or the fixed point.
  * Affine quantizers force ``c_j = a + s*j``; the oracle enumerates
    weak compositions (levels may be unused) and fits ``(a, s)`` by
    exact weighted least squares per partition.  Round-to-nearest
    (RTN) is the min-max grid.
  * A continuous proxy ``x`` decouples reconstruction from the
    discrete codebook through a penalty ``rho``:
    ``sum h_i (x_i - w_i)^2 + rho * sum h_i (x_i - c_{a_i})^2``,
    alternated exactly.  With a fixed assignment the centre error
    contracts by exactly ``rho/(1+rho)`` per iteration.
  * A correlated Hessian ``H`` (full matrix) couples coordinates:
    exact assignment given centres is a brute-force ``k^n`` search,
    exact centres given assignment solve a ``k x k`` linear system.

Everything in the diagonal model is exact ``Fraction`` arithmetic.
The correlated-Hessian helpers accept ``Fraction`` too (used in the
tests at small ``n``); the benchmark uses floats there for speed and
says so.
"""

from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product

F = Fraction


# ----------------------------------------------------------------------
# Diagonal-Hessian model: exact oracle, Lloyd, affine, RTN
# ----------------------------------------------------------------------

def segment_cost(ws, hs, i, j):
    """Exact (cost, weighted mean) of sorted segment ws[i:j]."""
    H = sum(hs[i:j])
    mu = sum(h * w for w, h in zip(ws[i:j], hs[i:j])) / H
    cost = sum(h * (w - mu) ** 2 for w, h in zip(ws[i:j], hs[i:j]))
    return cost, mu


def oracle_dp(ws, hs, k):
    """Exact optimum (loss, centres) via contiguous-segment DP.

    Requires at least ``k`` points; empty clusters are not allowed
    here (an unused level can only help an affine grid, handled in
    ``affine_oracle``), so ``k <= n``.
    """
    n = len(ws)
    if not 1 <= k <= n:
        raise ValueError("need 1 <= k <= n")
    idx = sorted(range(n), key=lambda i: ws[i])
    w = [ws[i] for i in idx]
    h = [hs[i] for i in idx]
    seg = {}
    for i in range(n):
        for j in range(i + 1, n + 1):
            seg[(i, j)] = segment_cost(w, h, i, j)
    dp = [[None] * (n + 1) for _ in range(k + 1)]
    par = [[None] * (n + 1) for _ in range(k + 1)]
    dp[0][0] = F(0)
    for c in range(1, k + 1):
        for j in range(c, n + 1):
            for i in range(c - 1, j):
                if dp[c - 1][i] is None:
                    continue
                v = dp[c - 1][i] + seg[(i, j)][0]
                if dp[c][j] is None or v < dp[c][j]:
                    dp[c][j] = v
                    par[c][j] = i
    centres = []
    j = n
    for c in range(k, 0, -1):
        i = par[c][j]
        centres.append(seg[(i, j)][1])
        j = i
    return dp[k][n], sorted(centres)


def assign_nearest(ws, centres):
    """Nearest-centre assignment; ties go to the lower index.

    Note ``h_i`` never appears: per-coordinate assignment is
    Hessian-invariant in the diagonal model.  All Hessian influence
    flows through the centroid update and the oracle partition.
    """
    return [
        min(range(len(centres)), key=lambda j: (abs(w - centres[j]), j))
        for w in ws
    ]


def loss_diag(ws, hs, centres, assignment=None):
    a = assign_nearest(ws, centres) if assignment is None else assignment
    return sum(h * (w - centres[j]) ** 2 for w, h, j in zip(ws, hs, a))


def brute_force_diag(ws, hs, k):
    """Exact optimum by enumerating all k^n assignments (small n)."""
    best = None
    for a in product(range(k), repeat=len(ws)):
        centres = []
        ok = True
        for j in range(k):
            pts = [(w, h) for w, h, aj in zip(ws, hs, a) if aj == j]
            if not pts:
                ok = False
                break
            centres.append(
                sum(h * w for w, h in pts) / sum(h for w, h in pts))
        if not ok:
            continue
        v = loss_diag(ws, hs, centres, list(a))
        if best is None or v < best[0]:
            best = (v, sorted(centres))
    return best


def lloyd(ws, hs, centres, weighted=True, max_iter=200):
    """Alternating exact assignment / centroid update.

    ``weighted=False`` is the sloppy variant: plain mean centroid
    even when the Hessian is skewed.  Empty clusters keep their old
    centre (no rescue), which is exactly how a level dies.
    Returns (centres, final loss, loss history per assignment step).
    """
    centres = list(centres)
    history = []
    for _ in range(max_iter):
        a = assign_nearest(ws, centres)
        history.append(loss_diag(ws, hs, centres, a))
        new = []
        for j in range(len(centres)):
            pts = [(w, h) for w, h, aj in zip(ws, hs, a) if aj == j]
            if not pts:
                new.append(centres[j])
            elif weighted:
                new.append(sum(h * w for w, h in pts)
                           / sum(h for w, h in pts))
            else:
                new.append(sum(w for w, h in pts) / len(pts))
        if new == centres:
            break
        centres = new
    return centres, loss_diag(ws, hs, centres), history


def affine_oracle(ws, hs, k):
    """Exact best affine grid c_j = a + s*j (s >= 0), levels may be
    unused.  Enumerates weak compositions of the sorted weights into
    k (possibly empty) contiguous groups and fits (a, s) by exact
    weighted least squares; the reported loss reassigns each weight
    to its nearest level, which can only lower it.
    """
    n = len(ws)
    idx = sorted(range(n), key=lambda i: ws[i])
    w = [ws[i] for i in idx]
    h = [hs[i] for i in idx]
    best = None
    for cuts in combinations_with_replacement(range(1, n), k - 1):
        bounds = (0,) + cuts + (n,)
        groups = [range(bounds[t], bounds[t + 1]) for t in range(k)]
        s0 = sum(h)
        s1 = sum(h[i] * j for j, g in enumerate(groups) for i in g)
        s2 = sum(h[i] * j * j for j, g in enumerate(groups) for i in g)
        t0 = sum(h[i] * w[i] for i in range(n))
        t1 = sum(h[i] * j * w[i] for j, g in enumerate(groups) for i in g)
        det = s0 * s2 - s1 * s1
        if det == 0:
            continue
        a = (t0 * s2 - t1 * s1) / det
        s = (s0 * t1 - s1 * t0) / det
        if s < 0:
            continue
        centres = [a + s * j for j in range(k)]
        v = loss_diag(w, h, centres)
        if best is None or v < best[0]:
            best = (v, centres)
    return best


def rtn(ws, hs, k):
    """Round-to-nearest on the min-max affine grid."""
    lo, hi = min(ws), max(ws)
    s = (hi - lo) / (k - 1) if k > 1 else F(0)
    centres = [lo + s * j for j in range(k)]
    return loss_diag(ws, hs, centres), centres


def quantile_init(ws, k):
    qs = sorted(ws)
    n = len(qs)
    return [qs[min(n - 1, (j * n) // k)] for j in range(k)]


# ----------------------------------------------------------------------
# Continuous proxy decoupling (penalty rho)
# ----------------------------------------------------------------------

def proxy_alternate(ws, hs, k, rho, centres0, iters=80):
    """Exact alternation for the decoupled proxy objective

        sum_i h_i (x_i - w_i)^2 + rho * sum_i h_i (x_i - c_{a_i})^2

    over continuous x, centres c and assignment a.  Each block is
    solved exactly, in the order assignment (nearest for x), proxy
    x_i = (w_i + rho * c_{a_i}) / (1 + rho), centres (weighted means
    of x).  With the assignment held fixed the centre error obeys
    c' - mu = rho/(1+rho) * (c - mu) exactly, where mu is the
    weighted cluster mean of w: stronger coupling (larger rho)
    converges *slower*.  Returns (centres, quantisation loss on w,
    objective history).  The objective history is non-increasing by
    construction; the quantisation loss need not be.
    """
    centres = list(centres0)
    x = list(ws)
    objectives = []
    for _ in range(iters):
        a = assign_nearest(x, centres)
        x = [(w + rho * centres[a[i]]) / (1 + rho)
             for i, w in enumerate(ws)]
        new = []
        for j in range(k):
            pts = [(x[i], hs[i]) for i in range(len(ws)) if a[i] == j]
            if pts:
                new.append(sum(h * v for v, h in pts)
                           / sum(h for v, h in pts))
            else:
                new.append(centres[j])
        centres = new
        objectives.append(sum(
            h * (x[i] - ws[i]) ** 2
            + rho * h * (x[i] - centres[a[i]]) ** 2
            for i, h in enumerate(hs)))
    return centres, loss_diag(ws, hs, centres), objectives


# ----------------------------------------------------------------------
# Correlated Hessian H: exact blocks are no longer per-coordinate
# ----------------------------------------------------------------------

def quad_loss(H, w, q):
    n = len(w)
    d = [q[i] - w[i] for i in range(n)]
    return sum(d[i] * H[i][j] * d[j] for i in range(n) for j in range(n))


def solve_linear(A, b):
    """Exact Gaussian elimination (Fraction) / float-safe."""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if M[p][c] == 0:
            raise ValueError("singular system")
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                for j in range(c, n + 1):
                    M[r][j] -= f * M[c][j]
    return [M[i][n] / M[i][i] for i in range(n)]


def centres_given_assignment_H(H, w, a, k):
    """Exact centres minimising (q-w)^T H (q-w), q_i = c_{a_i}."""
    n = len(w)
    A = [[F(0)] * k for _ in range(k)]
    b = [F(0)] * k
    for i in range(n):
        for j in range(n):
            A[a[i]][a[j]] += H[i][j]
        b[a[i]] += sum(H[i][j] * w[j] for j in range(n))
    for j in range(k):
        if A[j][j] == 0:  # empty cluster: pin centre at 0
            A[j][j] = F(1)
    return solve_linear(A, b)


def exact_assignment_H(H, w, centres):
    """Brute-force assignment minimising the correlated loss."""
    k = len(centres)
    best = None
    for a in product(range(k), repeat=len(w)):
        v = quad_loss(H, w, [centres[a[i]] for i in range(len(w))])
        if best is None or v < best[0]:
            best = (v, list(a))
    return best


def brute_force_H(H, w, k):
    """Exact correlated optimum over all assignments + exact centres."""
    best = None
    for a in product(range(k), repeat=len(w)):
        if len(set(a)) < k:
            continue
        centres = centres_given_assignment_H(H, w, list(a), k)
        v = quad_loss(H, w, [centres[a[i]] for i in range(len(w))])
        if best is None or v < best[0]:
            best = (v, centres, list(a))
    return best


def alternate_H(H, w, centres0, exact_assignment=True, max_iter=50):
    """Alternation under a correlated Hessian.

    ``exact_assignment=True`` solves both blocks exactly (monotone,
    still only a local minimum).  ``False`` assigns per-coordinate by
    nearest centre -- the diagonal habit -- while centres are still
    exact for H; the true objective can then increase between steps.
    Returns (centres, final loss, loss history).
    """
    centres = list(centres0)
    history = []
    a = None
    for _ in range(max_iter):
        if exact_assignment:
            v, a = exact_assignment_H(H, w, centres)
        else:
            a = assign_nearest(w, centres)
            v = quad_loss(H, w, [centres[a[i]] for i in range(len(w))])
        history.append(v)
        new = centres_given_assignment_H(H, w, a, len(centres))
        if new == centres:
            break
        centres = new
    if exact_assignment:
        final, _ = exact_assignment_H(H, w, centres)
    else:
        a = assign_nearest(w, centres)
        final = quad_loss(H, w, [centres[a[i]] for i in range(len(w))])
    return centres, final, history
