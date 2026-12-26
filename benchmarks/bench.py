"""Benchmark tables for gaiposign-lab (standard library only)."""

import itertools
from fractions import Fraction as F

from gaiposign.core import (
    TYPES, advantages, census, census_by_passrate, centred,
    direct_threshold, expected_advantage_by_type, homogeneous_probability,
    indep_threshold_sq, inversion_probability_direct, mc_inversion_rate,
    noise_amplification, normalised_verifier, train_dynamics,
    verifier_advantages, worst_norm_pref_sq,
)

GRID5 = [F(i, 4) for i in range(5)]
METHODS = ("direct", "indep", "gaipo", "gaipo_naive", "soft")


def pct(a, b):
    return f"{100.0 * a / b:.2f}%" if b else "-"


def table1_census_g4():
    print("== 1. Census G=4, preference grid {0,1/4,...,1} "
          "(10,000 groups, 35,000 rollouts with A_v != 0) ==")
    for method in METHODS:
        for lam in (F(1, 4), F(1, 2), F(1)):
            c = census(4, GRID5, method, lam)
            print(f"  {method:12s} lam={str(lam):>4s} inversions "
                  f"{c['inversions']:6d} ({pct(c['inversions'], c['nonzero_v'])})"
                  f"  zeroed {c['zeroed']:6d}  created-in-homogeneous "
                  f"{c['created_signs']:6d}")


def table2_by_passrate():
    print("== 2. Inversions by number of passes k (G=4, grid5) ==")
    for method, lam in (("direct", F(1)), ("indep", F(1, 2)),
                        ("indep", F(1))):
        by = census_by_passrate(4, GRID5, method, lam)
        print(f"  {method} lam={lam}")
        for k in range(5):
            r = by[k]
            print(f"    k={k} pass inv {r['pass_inversions']:5d}/"
                  f"{r['pass_rollouts']:5d} ({pct(r['pass_inversions'], r['pass_rollouts'])})"
                  f"  fail inv {r['fail_inversions']:5d}/"
                  f"{r['fail_rollouts']:5d} ({pct(r['fail_inversions'], r['fail_rollouts'])})")


def table3_g8_binary():
    print("== 3. Census G=8, binary preference {0,1} "
          "(65,536 groups, 520,192 rollouts with A_v != 0) ==")
    for method in ("direct", "indep"):
        for lam in (F(1, 8), F(1, 4), F(1, 2), F(1)):
            c = census(8, [F(0), F(1)], method, lam)
            print(f"  {method:7s} lam={str(lam):>4s} inversions "
                  f"{c['inversions']:7d} ({pct(c['inversions'], c['nonzero_v'])})"
                  f"  zeroed {c['zeroed']:7d}")


def table4_thresholds():
    print("== 4. Worst-case lambda thresholds (preference at one extreme, "
          "rest at the other) ==")
    for G in (4, 8, 16, 32):
        k = G - 1
        spread = F(G - 1, G)
        t_pass, t_fail = direct_threshold(G, k, spread)
        t2_pass, t2_fail = indep_threshold_sq(G, k, worst_norm_pref_sq(G))
        print(f"  G={G:3d} k={k:3d} direct pass lam*={t_pass} "
              f"fail lam*={t_fail} | indep pass lam*^2={t2_pass} "
              f"fail lam*^2={t2_fail} | safe lam <= 1/{G - 1}")
    print("  normalised verifier advantage (pass, fail) by k, G=8:")
    for k in range(1, 8):
        p, f = normalised_verifier(8, k)
        pa, fa = verifier_advantages(8, k)
        print(f"    k={k} centred ({float(pa):+.3f}, {float(fa):+.3f})"
              f"  normalised ({p:+.3f}, {f:+.3f})")


def table5_mc_passrate():
    print("== 5. Monte Carlo G=8, preference ~ uniform grid 0.01 "
          "(4,000 groups per cell, seed 7) ==")
    sampler = lambda rng: F(rng.randrange(101), 100)
    for q in (0.5, 0.8, 0.9, 0.95):
        for method in ("direct", "indep"):
            row = []
            for lam in (F(1, 4), F(1, 2), F(1)):
                c = mc_inversion_rate(8, q, method, lam, 4000, 7, sampler)
                row.append(f"lam={lam}: pass {pct(c['pass_inversions'], c['pass_rollouts'])}"
                           f" fail {pct(c['fail_inversions'], c['fail_rollouts'])}")
            print(f"  q={q:.2f} {method:7s} " + " | ".join(row))


def table6_homogeneous():
    print("== 6. Homogeneous groups: P(all pass or all fail) ==")
    for G in (4, 8, 16, 32):
        cells = []
        for q in (F(1, 2), F(3, 4), F(9, 10), F(19, 20)):
            cells.append(f"q={float(q):.2f}: {float(homogeneous_probability(G, q)):.4f}")
        print(f"  G={G:3d} " + "  ".join(cells))


def table7_expected_advantage():
    print("== 7. Expected advantage by rollout type (G=8, lam=1, exact "
          "group enumeration) ==")
    scenarios = {
        "uniform": [0.25] * 4,
        "correct+ugly dominant": [0.1, 0.7, 0.1, 0.1],
        "pass rate 0.9": [0.45, 0.45, 0.05, 0.05],
    }
    print("  types: " + ", ".join(t[0] for t in TYPES))
    for name, probs in scenarios.items():
        print(f"  [{name}] probs={probs}")
        for method in METHODS:
            ea = expected_advantage_by_type(probs, 8, method, F(1))
            print(f"    {method:12s} " +
                  " ".join(f"{x:+.4f}" for x in ea))


def table8_dynamics():
    print("== 8. Toy training dynamics (80 steps, lr=0.5): "
          "pass rate / mean preference ==")
    for label, init, G in (("uniform init, G=4", None, 4),
                           ("correct+ugly dominant init, G=8", [0, 2, 0, 0], 8)):
        print(f"  [{label}]")
        for method in ("verifier",) + METHODS:
            h = train_dynamics(method, F(1), G=G, steps=80, lr=0.5,
                               init=init)
            print(f"    {method:12s} {h[0][0]:.3f}/{h[0][1]:.3f} -> "
                  f"{h[-1][0]:.4f}/{h[-1][1]:.4f}  probs "
                  + " ".join(f"{x:.3f}" for x in h[-1][2]))


def table9_noise_and_scale():
    print("== 9. Preference-noise amplification (G=8, p = 1/2 +- eps) ==")
    for eps in (F(1, 100), F(1, 10), F(1, 2)):
        direct_max, indep_sq = noise_amplification(8, eps)
        print(f"  eps={str(eps):>5s} direct max |A_p| = {direct_max} "
              f"({float(direct_max):.4f}) | indep max |A_p|/std = "
              f"sqrt({indep_sq}) = {float(indep_sq) ** 0.5:.3f}")
    print("  exact P(inversion | k passes), direct, p uniform {0,1}, G=8:")
    dist = [(F(0), F(1, 2)), (F(1), F(1, 2))]
    for k in (1, 4, 7):
        for lam in (F(1, 4), F(1, 2), F(1)):
            pp, pf = inversion_probability_direct(8, k, lam, dist)
            print(f"    k={k} lam={str(lam):>4s} pass {pp} "
                  f"({float(pp):.4f})  fail {pf} ({float(pf):.4f})")


def table10_suppression():
    print("== 10. Suppression short of inversion (G=4 grid5 census, lam=1): "
          "share of pass rollouts whose advantage is at least halved / "
          "sign-flipped; same for fails (magnitude) ==")
    for method in METHODS:
        stats = {"pass": [0, 0, 0], "fail": [0, 0, 0]}  # n, halved, flipped
        for v in itertools.product((0, 1), repeat=4):
            av = centred([F(x) for x in v])
            for p in itertools.product(GRID5, repeat=4):
                adv = advantages(v, p, method, F(1))
                for i in range(4):
                    if av[i] == 0:
                        continue
                    side = "pass" if v[i] == 1 else "fail"
                    stats[side][0] += 1
                    ratio = float(adv[i]) / float(av[i])
                    if ratio < 0:
                        stats[side][2] += 1
                    elif ratio <= 0.5:
                        stats[side][1] += 1
        cells = []
        for side in ("pass", "fail"):
            n, halved, flipped = stats[side]
            cells.append(f"{side}: halved {pct(halved, n)}, "
                         f"flipped {pct(flipped, n)}")
        print(f"  {method:12s} " + " | ".join(cells))


def main():
    table1_census_g4()
    table2_by_passrate()
    table3_g8_binary()
    table4_thresholds()
    table5_mc_passrate()
    table6_homogeneous()
    table7_expected_advantage()
    table8_dynamics()
    table9_noise_and_scale()
    table10_suppression()


if __name__ == "__main__":
    main()
