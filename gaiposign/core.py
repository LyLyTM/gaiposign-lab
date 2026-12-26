"""Exact small-scale model of rollout-level advantage sign inversions.

A group of G rollouts carries a binary verifier reward v in {0, 1} and a
continuous preference score p.  Group-relative advantages centre each
reward inside the group (dividing by a positive group standard deviation
never changes a sign, so centred advantages decide every sign question).

Methods compared, for a preference weight lam >= 0:

- ``verifier``   A = A_v
- ``direct``     A = A_v + lam * A_p            (coupled additive sum)
- ``indep``      A = A_v/std_v + lam * A_p/std_p (independent normalisation;
                 signs decided exactly, magnitudes returned as floats)
- ``gaipo``      A = A_v * (1 + c * sign(A_v) * (p - mean_p)) with c chosen
                 so the factor stays positive: the verifier fixes the sign,
                 preference only scales the magnitude (sign-aware scaling,
                 so a preferred failure is punished *less*, not more)
- ``gaipo_naive`` A = A_v * (1/2 + p) for p in [0, 1]: sign-preserving too,
                 but a preferred failure is punished *more* -- included to
                 show that "preference scales magnitude" needs care.
- ``soft``       A = A_v + lam * A_p clipped so |correction| <= |A_v| / 2
                 (soft bounded): sign preserved, preference can still move
                 the advantage inside the verifier's half-plane.

A *sign inversion* is a rollout with A_v != 0 whose combined advantage has
the opposite sign; *zeroing* is a combined advantage of exactly 0.
Rollouts in homogeneous groups (all pass or all fail) have A_v = 0: any
nonzero combined advantage there is a sign created by preference alone.

All sign decisions are exact (``Fraction``); the only floats are reported
magnitudes of the independently normalised method and the toy training
dynamics.  Standard library only.
"""

from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction

F = Fraction


def sign(x) -> int:
    return (x > 0) - (x < 0)


def mean(xs) -> Fraction:
    return sum(xs, F(0)) / len(xs)


def centred(xs) -> list[Fraction]:
    m = mean(xs)
    return [x - m for x in xs]


def variance(xs) -> Fraction:
    m = mean(xs)
    return sum(((x - m) ** 2 for x in xs), F(0)) / len(xs)


def advantages(v, p, method: str, lam: Fraction = F(1)):
    """Combined advantages for one group.  Fractions except ``indep``."""
    av = centred([F(x) for x in v])
    ap = centred([F(x) for x in p])
    if method == "verifier":
        return av
    if method == "direct":
        return [a + lam * b for a, b in zip(av, ap)]
    if method == "indep":
        vv, vp = variance([F(x) for x in v]), variance([F(x) for x in p])
        out = []
        for a, b in zip(av, ap):
            t = float(a) / math.sqrt(float(vv)) if vv else 0.0
            s = float(b) / math.sqrt(float(vp)) if vp else 0.0
            out.append(t + float(lam) * s)
        return out
    if method == "gaipo":
        # c = lam / 2 keeps the factor in (1/2, 3/2) for p in [0, 1], lam <= 1;
        # for larger lam the factor is floored at 1/4 to stay positive.
        c = lam / 2
        out = []
        for a, b in zip(av, ap):
            factor = 1 + c * sign(a) * b
            if factor < F(1, 4):
                factor = F(1, 4)
            out.append(a * factor)
        return out
    if method == "gaipo_naive":
        return [a * (F(1, 2) + F(pi)) for a, pi in zip(av, p)]
    if method == "soft":
        out = []
        for a, b in zip(av, ap):
            corr = lam * b
            cap = abs(a) / 2
            if corr > cap:
                corr = cap
            elif corr < -cap:
                corr = -cap
            out.append(a + corr)
        return out
    raise ValueError(method)


def indep_sign(av_i: Fraction, var_v: Fraction,
               ap_i: Fraction, var_p: Fraction, lam: Fraction) -> int:
    """Exact sign of av_i/sqrt(var_v) + lam*ap_i/sqrt(var_p).

    A zero-variance reward contributes 0 (its centred values are all 0).
    """
    t1 = F(0) if var_v == 0 else av_i
    t2 = F(0) if var_p == 0 else lam * ap_i
    if t1 == 0:
        return sign(t2)
    if t2 == 0:
        return sign(t1)
    if sign(t1) == sign(t2):
        return sign(t1)
    left = t1 * t1 / var_v
    right = t2 * t2 / var_p
    if left == right:
        return 0
    return sign(t1) if left > right else sign(t2)


def combined_signs(v, p, method: str, lam: Fraction = F(1)) -> list[int]:
    if method == "indep":
        av = centred([F(x) for x in v])
        ap = centred([F(x) for x in p])
        vv, vp = variance([F(x) for x in v]), variance([F(x) for x in p])
        return [indep_sign(a, vv, b, vp, lam) for a, b in zip(av, ap)]
    return [sign(a) for a in advantages(v, p, method, lam)]


def _pattern_stats(G: int, p_grid):
    v_patterns = []
    for v in itertools.product((0, 1), repeat=G):
        vf = [F(x) for x in v]
        v_patterns.append((v, centred(vf), variance(vf),
                           all(x == v[0] for x in v)))
    p_patterns = []
    for p in itertools.product(p_grid, repeat=G):
        pf = [F(x) for x in p]
        p_patterns.append((p, centred(pf), variance(pf)))
    return v_patterns, p_patterns


def _signs_from_stats(v, av, var_v, p, ap, var_p, method, lam):
    if method == "indep":
        return [indep_sign(a, var_v, b, var_p, lam) for a, b in zip(av, ap)]
    if method == "direct":
        return [sign(a + lam * b) for a, b in zip(av, ap)]
    if method == "verifier":
        return [sign(a) for a in av]
    return combined_signs(v, p, method, lam)


def _int_patterns(G: int, p_grid):
    """Integer-scaled patterns for fast exact direct/indep sign census.

    Verifier: av_i = a_i / G with a_i = G*v_i - k, av_i^2/var_v =
    a_i^2 / (k*(G-k)).  Preference scaled by the lcm of grid denominators:
    ap_i = b_i / (G*scale), ap_i^2/var_p = b_i^2 / (G*sum(P^2) - sum(P)^2).
    """
    from math import gcd
    scale = 1
    for x in p_grid:
        d = F(x).denominator
        scale = scale * d // gcd(scale, d)
    v_patterns = []
    for v in itertools.product((0, 1), repeat=G):
        k = sum(v)
        a = tuple(G * x - k for x in v)
        v_patterns.append((v, a, k * (G - k), all(x == v[0] for x in v)))
    p_patterns = []
    grid_int = [int(F(x) * scale) for x in p_grid]
    for pat in itertools.product(grid_int, repeat=G):
        total = sum(pat)
        b = tuple(G * x - total for x in pat)
        denom = G * sum(x * x for x in pat) - total * total
        p_patterns.append((pat, b, denom))
    return scale, v_patterns, p_patterns


def _fast_signs(a, denom_v, b, denom_p, method, lam, scale):
    if method == "direct":
        # sign(a_i/G + lam*b_i/(G*scale)) = sign(a_i*scale*lam.den + lam.num*b_i)
        ln, ld = lam.numerator, lam.denominator
        return [sign(ai * scale * ld + ln * bi) for ai, bi in zip(a, b)]
    # indep
    ln2 = lam.numerator ** 2
    ld2 = lam.denominator ** 2
    out = []
    for ai, bi in zip(a, b):
        t1 = 0 if denom_v == 0 else sign(ai)
        t2 = 0 if denom_p == 0 or lam == 0 else sign(bi)
        if t1 == 0:
            out.append(t2)
        elif t2 == 0 or t1 == t2:
            out.append(t1)
        else:
            left = ai * ai * denom_p * ld2
            right = ln2 * bi * bi * denom_v
            out.append(0 if left == right else (t1 if left > right else t2))
    return out


def census(G: int, p_grid, method: str, lam: Fraction = F(1)) -> dict:
    """Exhaustive census over all verifier patterns and preference grids."""
    counts = dict(groups=0, rollouts=0, nonzero_v=0, inversions=0,
                  pass_inversions=0, fail_inversions=0, pass_rollouts=0,
                  fail_rollouts=0, zeroed=0, homogeneous_groups=0,
                  created_signs=0, homogeneous_rollouts=0)
    if method in ("direct", "indep"):
        scale, v_patterns, p_patterns = _int_patterns(G, p_grid)
        for v, a, denom_v, homogeneous in v_patterns:
            av_signs = [sign(x) for x in a]
            for _pat, b, denom_p in p_patterns:
                counts["groups"] += 1
                cs = _fast_signs(a, denom_v, b, denom_p, method, lam, scale)
                if homogeneous:
                    counts["homogeneous_groups"] += 1
                for i in range(G):
                    counts["rollouts"] += 1
                    if av_signs[i] == 0:
                        counts["homogeneous_rollouts"] += 1
                        if cs[i] != 0:
                            counts["created_signs"] += 1
                        continue
                    counts["nonzero_v"] += 1
                    if v[i] == 1:
                        counts["pass_rollouts"] += 1
                    else:
                        counts["fail_rollouts"] += 1
                    if cs[i] == 0:
                        counts["zeroed"] += 1
                    elif cs[i] != av_signs[i]:
                        counts["inversions"] += 1
                        if v[i] == 1:
                            counts["pass_inversions"] += 1
                        else:
                            counts["fail_inversions"] += 1
        return counts
    v_patterns, p_patterns = _pattern_stats(G, p_grid)
    for v, av, var_v, homogeneous in v_patterns:
        for p, ap, var_p in p_patterns:
            counts["groups"] += 1
            cs = _signs_from_stats(v, av, var_v, p, ap, var_p, method, lam)
            if homogeneous:
                counts["homogeneous_groups"] += 1
            for i in range(G):
                counts["rollouts"] += 1
                if av[i] == 0:
                    counts["homogeneous_rollouts"] += 1
                    if cs[i] != 0:
                        counts["created_signs"] += 1
                    continue
                counts["nonzero_v"] += 1
                if v[i] == 1:
                    counts["pass_rollouts"] += 1
                else:
                    counts["fail_rollouts"] += 1
                if cs[i] == 0:
                    counts["zeroed"] += 1
                elif cs[i] != sign(av[i]):
                    counts["inversions"] += 1
                    if v[i] == 1:
                        counts["pass_inversions"] += 1
                    else:
                        counts["fail_inversions"] += 1
    return counts


def census_by_passrate(G: int, p_grid, method: str,
                       lam: Fraction = F(1)) -> dict:
    """Inversion counts split by the number k of passes in the group."""
    out = {}
    for k in range(G + 1):
        out[k] = dict(pass_rollouts=0, pass_inversions=0,
                      fail_rollouts=0, fail_inversions=0, groups=0)
    if method in ("direct", "indep"):
        scale, v_patterns, p_patterns = _int_patterns(G, p_grid)
        for v, a, denom_v, _hom in v_patterns:
            k = sum(v)
            av_signs = [sign(x) for x in a]
            for _pat, b, denom_p in p_patterns:
                out[k]["groups"] += 1
                cs = _fast_signs(a, denom_v, b, denom_p, method, lam, scale)
                for i in range(G):
                    if av_signs[i] == 0:
                        continue
                    side = "pass" if v[i] == 1 else "fail"
                    out[k][side + "_rollouts"] += 1
                    if cs[i] != 0 and cs[i] != av_signs[i]:
                        out[k][side + "_inversions"] += 1
        return out
    v_patterns, p_patterns = _pattern_stats(G, p_grid)
    for v, av, var_v, _hom in v_patterns:
        k = sum(v)
        for p, ap, var_p in p_patterns:
            out[k]["groups"] += 1
            cs = _signs_from_stats(v, av, var_v, p, ap, var_p, method, lam)
            for i in range(G):
                if av[i] == 0:
                    continue
                side = "pass" if v[i] == 1 else "fail"
                out[k][side + "_rollouts"] += 1
                if cs[i] != 0 and cs[i] != sign(av[i]):
                    out[k][side + "_inversions"] += 1
    return out


# --------------------------------------------------------------------------
# Closed forms
# --------------------------------------------------------------------------

def verifier_advantages(G: int, k: int):
    """(pass advantage, fail advantage) with k of G passing, centred."""
    q = F(k, G)
    return 1 - q, -q


def normalised_verifier(G: int, k: int):
    """(pass, fail) verifier advantage after dividing by the group std.

    Pass: sqrt((1-q)/q); fail: -sqrt(q/(1-q)).  Returns floats.
    """
    q = k / G
    return math.sqrt((1 - q) / q), -math.sqrt(q / (1 - q))


def direct_threshold(G: int, k: int, spread: Fraction):
    """Smallest lam at which a pass with preference deficit ``spread``
    below the group mean is inverted by the direct sum (exact Fraction),
    and the same for a fail with preference surplus ``spread``."""
    q = F(k, G)
    return (1 - q) / spread, q / spread


def indep_threshold_sq(G: int, k: int, norm_pref_sq: Fraction):
    """Squared lam threshold for inverting a pass / a fail under
    independent normalisation, given squared normalised preference
    advantage ``norm_pref_sq``.  Exact Fractions."""
    q = F(k, G)
    return (1 - q) / (q * norm_pref_sq), q / ((1 - q) * norm_pref_sq)


def worst_norm_pref_sq(G: int) -> Fraction:
    """Largest squared normalised preference advantage in a group of G:
    one rollout at one extreme, the rest at the other gives G - 1."""
    return F(G - 1)


def homogeneous_probability(G: int, q: Fraction) -> Fraction:
    """P(all pass or all fail) when each rollout passes independently."""
    return q ** G + (1 - q) ** G


def expected_abs_verifier_advantage(G: int, q: Fraction) -> Fraction:
    """E|A_v| for a rollout in a group with pass rate q (large-group
    identity: q(1-q) + (1-q)q = 2q(1-q))."""
    return 2 * q * (1 - q)


def inversion_probability_direct(G: int, k: int, lam: Fraction,
                                 p_dist) -> Fraction:
    """Exact P(a given pass is inverted) / P(a given fail is inverted)
    under the direct sum when preference scores are i.i.d. from the
    discrete distribution ``p_dist`` = [(value, prob), ...], conditional
    on the group having k passes.  Enumerates the other G-1 scores.
    """
    values = [val for val, _ in p_dist]
    probs = [pr for _, pr in p_dist]
    pass_adv, fail_adv = verifier_advantages(G, k)
    p_pass_inv = F(0)
    p_fail_inv = F(0)
    for own_idx, own in enumerate(values):
        for others in itertools.product(range(len(values)), repeat=G - 1):
            prob = probs[own_idx]
            for j in others:
                prob *= probs[j]
            mean_p = (own + sum(values[j] for j in others)) / G
            ap = own - mean_p
            if pass_adv + lam * ap < 0:
                p_pass_inv += prob
            if fail_adv + lam * ap > 0:
                p_fail_inv += prob
    return p_pass_inv, p_fail_inv


# --------------------------------------------------------------------------
# Toy training dynamics: four rollout types, exact group enumeration
# --------------------------------------------------------------------------

# (name, verifier, preference)
TYPES = (
    ("correct+pretty", 1, F(1)),
    ("correct+ugly", 1, F(0)),
    ("wrong+pretty", 0, F(1)),
    ("wrong+ugly", 0, F(0)),
)


def expected_advantage_by_type(probs, G: int, method: str,
                               lam: Fraction = F(1)):
    """E[advantage | rollout type] by exact enumeration of group
    compositions (multinomial weights); rollouts of one type share
    (v, p), hence share their advantage inside a group."""
    totals = [0.0] * len(TYPES)
    weights = [0.0] * len(TYPES)
    n = len(TYPES)
    # compositions of G into n parts
    def comps(remaining, parts):
        if parts == 1:
            yield (remaining,)
            return
        for c in range(remaining + 1):
            for rest in comps(remaining - c, parts - 1):
                yield (c,) + rest
    for counts in comps(G, n):
        w = float(math.factorial(G))
        group = []
        for t, c in enumerate(counts):
            w /= math.factorial(c)
            w *= probs[t] ** c
            group.extend([t] * c)
        if w == 0.0:
            continue
        v = [TYPES[t][1] for t in group]
        p = [TYPES[t][2] for t in group]
        adv = advantages(v, p, method, lam)
        seen = {}
        for pos, t in enumerate(group):
            seen[t] = float(adv[pos])
        for t, c in enumerate(counts):
            if c:
                totals[t] += w * c * seen[t]
                weights[t] += w * c
    return [totals[t] / weights[t] if weights[t] else 0.0
            for t in range(len(TYPES))]


def train_dynamics(method: str, lam: Fraction = F(1), G: int = 4,
                   steps: int = 60, lr: float = 0.5, init=None):
    """Softmax policy over the four types, logit update lr * pi_a *
    (E[A|a] - sum_b pi_b E[A|b]) -- the exact policy gradient of the
    group-relative objective in this toy.  Returns a list of snapshots
    (pass_rate, mean_preference, probs)."""
    logits = list(init) if init else [0.0] * len(TYPES)
    history = []
    for _ in range(steps + 1):
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        probs = [e / sum(exps) for e in exps]
        pass_rate = sum(probs[t] for t in range(len(TYPES)) if TYPES[t][1])
        mean_pref = sum(probs[t] * float(TYPES[t][2])
                        for t in range(len(TYPES)))
        history.append((pass_rate, mean_pref, tuple(probs)))
        ea = expected_advantage_by_type(probs, G, method, lam)
        baseline = sum(probs[t] * ea[t] for t in range(len(TYPES)))
        logits = [logits[t] + lr * probs[t] * (ea[t] - baseline)
                  for t in range(len(TYPES))]
    return history


# --------------------------------------------------------------------------
# Preference-noise amplification and scale sensitivity
# --------------------------------------------------------------------------

def noise_amplification(G: int, eps: Fraction):
    """Preference scores are pure noise of size eps around a constant:
    p_i = 1/2 + eps * s_i, s_i in {-1, +1}.  Returns (direct max |A_p|
    contribution at lam=1, indep max |normalised A_p|) over all sign
    patterns with both signs present -- exact Fractions for the direct
    part, and the squared normalised value for the indep part."""
    max_direct = F(0)
    max_indep_sq = F(0)
    for s in itertools.product((-1, 1), repeat=G):
        if all(x == s[0] for x in s):
            continue
        p = [F(1, 2) + eps * x for x in s]
        ap = centred(p)
        vp = variance(p)
        for a in ap:
            if abs(a) > max_direct:
                max_direct = abs(a)
            val = a * a / vp
            if val > max_indep_sq:
                max_indep_sq = val
    return max_direct, max_indep_sq


def sample_groups(G: int, q: float, trials: int, seed: int,
                  p_sampler):
    """Monte Carlo groups: verifier Bernoulli(q), preference from
    ``p_sampler(rng)`` returning a Fraction.  Yields (v, p)."""
    rng = random.Random(seed)
    for _ in range(trials):
        v = [1 if rng.random() < q else 0 for _ in range(G)]
        p = [p_sampler(rng) for _ in range(G)]
        yield v, p


def mc_inversion_rate(G: int, q: float, method: str, lam: Fraction,
                      trials: int, seed: int, p_sampler) -> dict:
    counts = dict(pass_rollouts=0, pass_inversions=0, fail_rollouts=0,
                  fail_inversions=0, homogeneous=0, groups=0)
    for v, p in sample_groups(G, q, trials, seed, p_sampler):
        counts["groups"] += 1
        if all(x == v[0] for x in v):
            counts["homogeneous"] += 1
        av = centred([F(x) for x in v])
        cs = combined_signs(v, p, method, lam)
        for i in range(G):
            if av[i] == 0:
                continue
            side = "pass" if v[i] == 1 else "fail"
            counts[side + "_rollouts"] += 1
            if cs[i] != 0 and cs[i] != sign(av[i]):
                counts[side + "_inversions"] += 1
    return counts
