"""Benchmark tables for duetq-lab.  Run: python3 -m benchmarks.bench

Diagonal-model tables are exact Fraction computations; the
correlated-Hessian table uses floats (labelled) for speed.
Random instances use fixed seeds, stated per table.
"""

import random
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product

from duetq.core import (
    affine_oracle, alternate_H, assign_nearest, brute_force_H,
    centres_given_assignment_H, lloyd, loss_diag, oracle_dp,
    proxy_alternate, quad_loss, quantile_init, rtn,
)


def pct(a, b):
    return f"{100.0 * a / b:.2f}%"


def table1_census():
    print("== 1. Census: Lloyd vs exact oracle ==")
    n = opt = 0
    worst = F(1)
    ratio_sum = F(0)
    ratio_n = 0
    for tup in product(range(4), repeat=6):
        ws = [F(x) for x in tup]
        if len(set(ws)) < 2:
            continue
        hs = [F(1)] * 6
        o, _ = oracle_dp(ws, hs, 2)
        _, L, _ = lloyd(ws, hs, [min(ws), max(ws)])
        n += 1
        opt += L == o
        if o > 0:
            ratio_sum += L / o
            ratio_n += 1
            worst = max(worst, L / o)
    print(f"weights in {{0..3}}^6, k=2, min-max init: {n} instances, "
          f"Lloyd optimal {opt} ({pct(opt, n)}), mean loss/oracle "
          f"{float(ratio_sum / ratio_n):.4f}, worst {float(worst):.4f}")
    n = multi = some_sub = all_opt = 0
    worst = F(1)
    for tup in combinations_with_replacement(range(5), 8):
        ws = [F(x) for x in tup]
        vals = sorted(set(ws))
        if len(vals) < 3:
            continue
        hs = [F(1)] * 8
        o, _ = oracle_dp(ws, hs, 3)
        finals = {}
        for init in combinations(vals, 3):
            c, L, _ = lloyd(ws, hs, [F(x) for x in init])
            finals[tuple(sorted(c))] = L
        n += 1
        multi += len(finals) > 1
        some_sub += any(L > o for L in finals.values())
        all_opt += all(L == o for L in finals.values())
        if o > 0:
            worst = max(worst, max(finals.values()) / o)
    print(f"multisets of {{0..4}} size 8, k=3, every init from distinct "
          f"values: {n} instances, >1 distinct Lloyd fixed point "
          f"{multi} ({pct(multi, n)}), some init suboptimal {some_sub} "
          f"({pct(some_sub, n)}), every init optimal {all_opt} "
          f"({pct(all_opt, n)}), worst final/oracle {float(worst):.4f}")


def table2_basins():
    print("\n== 2. Basins of attraction, every data-point init ==")
    rng = random.Random(1)
    for trial in range(3):
        ws = [F(rng.randint(0, 40), 4) for _ in range(14)]
        hs = [F(1)] * 14
        o, _ = oracle_dp(ws, hs, 4)
        finals = Counter()
        losses = {}
        for init in combinations(range(14), 4):
            c, L, _ = lloyd(ws, hs, [ws[i] for i in init])
            key = tuple(sorted(c))
            finals[key] += 1
            losses[key] = L
        total = sum(finals.values())
        basin = sum(v for key, v in finals.items() if losses[key] == o)
        print(f"seed-trial {trial}: n=14 k=4, {len(finals)} distinct "
              f"fixed points from {total} inits, global basin "
              f"{basin} ({pct(basin, total)}), worst final/oracle "
              f"{float(max(losses.values()) / o):.4f}")


def table3_exact_vs_sloppy():
    print("\n== 3. Exact subproblem steps vs sloppy centroid ==")
    rng = random.Random(2)
    tot = increases = worse = 0
    max_inc = F(0)
    for _ in range(500):
        ws = [F(rng.randint(0, 30), 3) for _ in range(10)]
        hs = [F(2) ** rng.randint(0, 6) for _ in range(10)]
        init = sorted(rng.sample(ws, 3))
        if len(set(init)) < 3:
            continue
        tot += 1
        _, L, hist = lloyd(ws, hs, init, weighted=False)
        ups = [hist[i + 1] - hist[i] for i in range(len(hist) - 1)
               if hist[i + 1] > hist[i]]
        if ups:
            increases += 1
            max_inc = max(max_inc, max(ups))
        _, L_exact, _ = lloyd(ws, hs, init, weighted=True)
        worse += L > L_exact
    print(f"skewed Hessian h in {{1,2,4,...,64}}, unweighted centroid: "
          f"loss increases mid-run in {increases}/{tot} "
          f"({pct(increases, tot)}), final worse than exact-step Lloyd "
          f"in {worse}/{tot} ({pct(worse, tot)}), largest single "
          f"increase {float(max_inc):.3f}")
    ws = [F(i) for i in range(10)]
    hs = [F(1)] * 10
    o, _ = oracle_dp(ws, hs, 3)
    for init in ([F(0), F(1), F(100)], [F(0), F(0), F(9)],
                 [F(4), F(5), F(6)]):
        c, L, _ = lloyd(ws, hs, init)
        print(f"  init {[str(x) for x in init]} -> centres "
              f"{[str(x) for x in c]}, loss {float(L):.3f} "
              f"(oracle {float(o):.3f})")


def table4_hessian_skew():
    print("\n== 4. Hessian skew moves the oracle partition ==")
    ws = [F(0), F(1), F(10), F(11)]
    _, unw = oracle_dp(ws, [F(1)] * 4, 2)
    for r in (1, 16, 256, 1024):
        hs = [F(r), F(r), F(1), F(1)]
        o, oc = oracle_dp(ws, hs, 2)
        ratio = loss_diag(ws, hs, unw) / o
        print(f"  h=({r},{r},1,1): oracle centres "
              f"{[str(x) for x in oc]}, unweighted-oracle codebook "
              f"costs {float(ratio):.4f}x the weighted oracle")
    # exact threshold: partition {0,1}|{10,11} vs {0}|{1,10,11}
    lo, hi = F(1), F(10000)
    for _ in range(60):
        mid = (lo + hi) / 2
        hs = [mid, mid, F(1), F(1)]
        _, oc = oracle_dp(ws, hs, 2)
        if oc[0] == F(1, 2):
            lo = mid
        else:
            hi = mid
    print(f"  partition flips at h-ratio r* in "
          f"({float(lo):.6f}, {float(hi):.6f}): past it the oracle "
          f"spends a whole level on the single heavy weight 0 and "
          f"merges 1 with the light pair 10, 11")


def table5_affine_vs_nonuniform():
    print("\n== 5. Affine grid vs nonuniform codebook vs RTN (k=4) ==")
    rng = random.Random(3)
    gens = [
        ("uniform", lambda: F(rng.randint(0, 60), 6)),
        ("bimodal", lambda: F(rng.choice(
            [rng.randint(0, 6), rng.randint(54, 60)]), 6)),
        ("laplace-ish", lambda: F(
            int(rng.expovariate(1 / 3))
            * (1 if rng.random() < 0.5 else -1), 2)),
    ]
    for name, gen in gens:
        aff_r, rtn_r = [], []
        for _ in range(80):
            ws = [gen() for _ in range(12)]
            if len(set(ws)) < 4:
                continue
            hs = [F(1)] * 12
            o, _ = oracle_dp(ws, hs, 4)
            if o == 0:
                continue
            aff, _ = affine_oracle(ws, hs, 4)
            rt, _ = rtn(ws, hs, 4)
            aff_r.append(aff / o)
            rtn_r.append(rt / o)
        f = lambda v: (f"mean {float(sum(v) / len(v)):.3f} "
                       f"max {float(max(v)):.3f}")
        print(f"  {name}: optimal-affine/oracle {f(aff_r)}; "
              f"RTN/oracle {f(rtn_r)}  ({len(aff_r)} instances)")


def table6_outlier():
    print("\n== 6. One outlier: nonuniform absorbs it, affine cannot ==")
    for M in (2, 4, 8, 16, 32, 64, 128):
        ws = [F(x, 4) for x in range(9)] + [F(M)]
        hs = [F(1)] * 10
        o, oc = oracle_dp(ws, hs, 4)
        aff, _ = affine_oracle(ws, hs, 4)
        rt, _ = rtn(ws, hs, 4)
        print(f"  M={M}: oracle centres {[float(c) for c in oc]}, "
              f"oracle loss {float(o):.4f}, affine/oracle "
              f"{float(aff / o):.3f}, RTN/oracle {float(rt / o):.3f}")


def table7_bits():
    print("\n== 7. Error vs bits (k = 2, 4, 8, 16), exact oracle ==")
    dists = [
        ("uniform 0..63", [F(i) for i in range(64)]),
        ("bimodal blocks", [F(i) for i in range(16)]
         + [F(48 + i) for i in range(16)]),
        ("heavy tail", [F(0)] * 32 + [F(1)] * 16 + [F(2)] * 8
         + [F(4)] * 4 + [F(8)] * 2 + [F(16), F(32)]),
    ]
    for name, ws in dists:
        hs = [F(1)] * len(ws)
        errs = [oracle_dp(ws, hs, k)[0] for k in (2, 4, 8, 16)]
        ratios = [f"{float(errs[i] / errs[i + 1]):.2f}"
                  if errs[i + 1] > 0 else "inf (exact)"
                  for i in range(3)]
        print(f"  {name}: errors {[float(e) for e in errs]}, "
              f"per-bit reduction x{ratios}")


def table8_proxy():
    print("\n== 8. Continuous proxy penalty rho: rate, not fixed point ==")
    rng = random.Random(8)
    for rho in (F(1, 8), F(1, 2), F(2), F(8)):
        diff = better = worse = tot = 0
        for _ in range(60):
            ws = [F(rng.randint(0, 40), 4) for _ in range(12)]
            hs = [F(1)] * 12
            init = sorted(rng.sample(ws, 4))
            if len(set(init)) < 4:
                continue
            tot += 1
            _, L_lloyd, _ = lloyd(ws, hs, init)
            pc, _, _ = proxy_alternate(ws, hs, 4, rho, init, iters=60)
            _, L_proxy, _ = lloyd(ws, hs, pc)  # exact polish
            diff += L_proxy != L_lloyd
            better += L_proxy < L_lloyd
            worse += L_proxy > L_lloyd
        print(f"  rho={rho}: after exact polish, proxy path lands in a "
              f"different basin than Lloyd in {diff}/{tot} "
              f"({pct(diff, tot)}), better {better}, worse {worse}")
    # contraction with a fixed assignment, exact
    ws = [F(0), F(2), F(10), F(12)]
    hs = [F(1)] * 4
    for rho in (F(1, 4), F(1), F(4), F(16)):
        centres, _, objs = proxy_alternate(
            ws, hs, 2, rho, [F(0), F(12)], iters=12)
        err = max(abs(centres[0] - 1), abs(centres[1] - 11))
        predicted = F(1) * (rho / (1 + rho)) ** 12
        print(f"  rho={rho}: centre error after 12 iters {float(err):.3e}"
              f" = (rho/(1+rho))^12 exactly: {err == predicted}; "
              f"objective monotone: "
              f"{all(objs[i + 1] <= objs[i] for i in range(len(objs) - 1))}")


def table9_correlated():
    print("\n== 9. Correlated Hessian H = I + alpha*u*u^T (floats) ==")
    rng = random.Random(7)
    for alpha in (0.0, 0.3, 0.6, 0.9):
        diag_r, exact_r, near_r = [], [], []
        for _ in range(30):
            n, k = 10, 2
            w = [rng.uniform(0, 4) for _ in range(n)]
            u = [rng.uniform(-1, 1) for _ in range(n)]
            H = [[(1.0 if i == j else 0.0) + alpha * u[i] * u[j]
                  for j in range(n)] for i in range(n)]
            opt, _, _ = brute_force_H(H, w, k)
            if opt <= 1e-9:
                continue
            # diagonal-oracle codebook, judged under the true H
            idx = sorted(range(n), key=lambda i: w[i])
            best_diag = None
            Hd = [[H[i][i] if i == j else 0.0 for j in range(n)]
                  for i in range(n)]
            for cut in range(1, n):
                a = [0] * n
                for pos, i in enumerate(idx):
                    a[i] = 0 if pos < cut else 1
                c = centres_given_assignment_H(Hd, w, a, k)
                v = quad_loss(H, w, [c[a[i]] for i in range(n)])
                if best_diag is None or v < best_diag:
                    best_diag = v
            init = [min(w), max(w)]
            _, L_exact, _ = alternate_H(H, w, init, exact_assignment=True)
            _, L_near, _ = alternate_H(H, w, init, exact_assignment=False)
            diag_r.append(best_diag / opt)
            exact_r.append(L_exact / opt)
            near_r.append(L_near / opt)
        f = lambda v: f"{sum(v) / len(v):.3f}"
        print(f"  alpha={alpha}: mean loss/oracle  diagonal-codebook "
              f"{f(diag_r)}  exact-block alternation {f(exact_r)}  "
              f"nearest-assignment alternation {f(near_r)}")


def table10_stability_and_cost():
    print("\n== 10. Stability of the oracle; DP vs brute-force cost ==")
    rng = random.Random(5)
    jumps = []
    for _ in range(200):
        ws = sorted(F(rng.randint(0, 40), 4) for _ in range(12))
        hs = [F(1)] * 12
        _, c1 = oracle_dp(ws, hs, 4)
        ws2 = list(ws)
        ws2[rng.randrange(12)] += F(1, 100)
        _, c2 = oracle_dp(ws2, hs, 4)
        jumps.append(max(abs(a - b) for a, b in zip(c1, c2)))
    big = sum(j > F(1, 10) for j in jumps)
    print(f"  perturb one weight by 0.01 (n=12, k=4): mean max centre "
          f"move {float(sum(jumps) / len(jumps)):.4f}, worst "
          f"{float(max(jumps)):.4f}, moves > 0.1 in {big}/200")
    for n, k in ((12, 4), (32, 4), (128, 16), (1024, 16)):
        dp_cells = k * n * (n + 1) // 2
        import math
        print(f"  n={n} k={k}: DP segment evaluations ~{dp_cells}, "
              f"brute-force assignments {k}^{n} "
              f"(log10 = {n * math.log10(k):.1f})")


def main():
    table1_census()
    table2_basins()
    table3_exact_vs_sloppy()
    table4_hessian_skew()
    table5_affine_vs_nonuniform()
    table6_outlier()
    table7_bits()
    table8_proxy()
    table9_correlated()
    table10_stability_and_cost()


if __name__ == "__main__":
    main()
