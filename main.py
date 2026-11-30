#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one irregularly sampled vibration series per .in file (JSON line with
``timestamps`` and ``values``) from MAKEFUN_INPUT_DIR (default /input) and
writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output) with
the same stem: {"label": <one of five labels>, "onset_time": <number|null>}.

Method (log-amplitude space, standard library only, fully deterministic):
  1. Split off low "floor" readings logged during inactive periods: the
     largest gap in sorted log-amplitudes, when it separates a low cluster
     that sits far below the active level. A pure time-prefix split with
     similar sampling density on both sides is a step, not floor, and is
     rejected.
  2. Rules A/B on the active readings (floor excluded, isolated glitches
     during active periods counted): fewer than 15 active readings, or an
     active span under 14 days, is insufficient_data.
  3. Remove isolated glitches (a reading far from its neighbours' median)
     from level estimation, keeping their timestamps for the rules.
  4. Smooth with a rolling 70th percentile and scan for the best upward
     changepoint (segment-mean difference on the smoothed series, verified
     with 70th/75th percentiles of the raw levels). A peak scan catches
     spikes whose post median is diluted by the recovery.
  5. Shape: a post-change level that peaks and returns toward the baseline
     is spike_recovery; a post-change level that keeps climbing is
     sustained_rise; a flat new plateau is step_stable; a return to an
     earlier high regime is no_change.
  6. Onset: walk back from the changepoint along the run of smoothed values
     above a noise-aware threshold (tolerating up to two dipping readings);
     the onset is the midpoint of the bracketing active readings.
  7. With no confirmed change, a clear upward departure confined to the
     last 2-5 elevated readings (and under 7 days from its midpoint) is
     rule C insufficient_data; a restart transient, a return to an earlier
     high regime, or a lone glitch does not trigger it.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def lev(xs):
    """Stable level of a segment: 70th percentile of log values.

    For a unimodal series this is the median plus a constant offset; for a
    two-operating-level series it locks onto the upper level instead of
    flipping between levels the way a median does.
    """
    return quantile(xs, 0.70)


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return ("insufficient_data", None)
    logs = [math.log(v) if v > 0 else -20.0 for v in vs]

    # --- floor split: largest log gap with a substantial lower cluster ---
    order = sorted(range(n), key=lambda i: logs[i])
    sl = [logs[i] for i in order]
    cand_gaps = []
    for j in range(n - 1):
        g = sl[j + 1] - sl[j]
        if g >= 0.4 and j + 1 >= 3 and n - (j + 1) >= 3:
            cand_gaps.append((g, j))
    cand_gaps.sort(reverse=True)
    floor_thr = None
    for _gap, bj in cand_gaps:
        lower = sl[:bj + 1]
        upper = sl[bj + 1:]
        if median(lower) <= median(upper) - math.log(2.5):
            # Step protection: a lower cluster that is a pure time-prefix
            # with sampling density similar to the upper cluster and long
            # spans on both sides is a step, not floor. (An inactive-first
            # half has sparse floor sampling, so it stays a floor split.)
            thr = 0.5 * (sl[bj] + sl[bj + 1])
            low_idx = [i for i in range(n) if logs[i] < thr]
            high_idx = [i for i in range(n) if logs[i] >= thr]
            step_like = False
            if low_idx and high_idx and max(low_idx) < min(high_idx):
                lspan = ts[low_idx[-1]] - ts[low_idx[0]]
                hspan = ts[high_idx[-1]] - ts[high_idx[0]]
                ldens = len(low_idx) / max(lspan, 1e-9)
                hdens = len(high_idx) / max(hspan, 1e-9)
                if (len(low_idx) >= 6 and lspan >= 10.0 and hspan >= 14.0
                        and ldens > 0.7 * hdens):
                    step_like = True
            if not step_like:
                floor_thr = thr
                break
    is_floor = [False] * n
    if floor_thr is not None:
        for i in range(n):
            if logs[i] < floor_thr:
                is_floor[i] = True

    # --- active readings for rules A/B: non-floor, plus isolated singleton
    # floor readings whose neighbours within 3 days are active (glitches
    # during active periods count). ---
    active_rule = [not f for f in is_floor]
    for i in range(n):
        if is_floor[i]:
            if (i == 0 or not is_floor[i - 1]) and (i == n - 1 or not is_floor[i + 1]):
                prev_a = next((j for j in range(i - 1, -1, -1) if not is_floor[j]), None)
                next_a = next((j for j in range(i + 1, n) if not is_floor[j]), None)
                if prev_a is not None and next_a is not None:
                    if ts[i] - ts[prev_a] <= 3.0 and ts[next_a] - ts[i] <= 3.0:
                        active_rule[i] = True

    act_idx = [i for i in range(n) if active_rule[i]]
    if len(act_idx) < 15:
        return ("insufficient_data", None)
    if ts[act_idx[-1]] - ts[act_idx[0]] < 14.0:
        return ("insufficient_data", None)

    # --- level series: active readings, isolated glitches removed ---
    lvl_idx = [i for i in act_idx if not is_floor[i]]
    lt = [ts[i] for i in lvl_idx]
    ly = [logs[i] for i in lvl_idx]
    m = len(lt)
    keep = [True] * m
    for a in range(m):
        neigh = [ly[b] for b in range(max(0, a - 5), min(m, a + 6)) if b != a]
        if len(neigh) >= 3:
            med = median(neigh)
            spread = quantile(neigh, 0.75) - quantile(neigh, 0.25)
            if abs(ly[a] - med) > 0.7 and spread < 0.6:
                keep[a] = False
    ct = [lt[a] for a in range(m) if keep[a]]
    cy = [ly[a] for a in range(m) if keep[a]]
    if len(ct) < 15:
        ct, cy = lt, ly
    cn = len(ct)

    def smooth(y, w=7):
        out = []
        half = w // 2
        for a in range(len(y)):
            lo = max(0, a - half)
            hi = min(len(y), a + half + 1)
            out.append(quantile(y[lo:hi], 0.70))
        return out

    sm = smooth(cy, 7)

    # --- changepoint scan on the smoothed series (prefix sums of sm) ---
    psm = [0.0] * (cn + 1)
    for i in range(cn):
        psm[i + 1] = psm[i] + sm[i]
    cands = []
    grid = max(1, cn // 300)
    for k in range(6, cn - 6, grid):
        if ct[k - 1] - ct[0] < 10.0 or ct[-1] - ct[k] < 14.0:
            continue
        pre_m = psm[k] / k
        post_m = (psm[cn] - psm[k]) / (cn - k)
        diff = post_m - pre_m
        # Mean-of-smoothed diffs run ~0.02-0.03 below level diffs (the
        # smoothing smears the transition); this scan only generates
        # candidates, the level check below decides.
        if diff > 0.12:
            score = diff * (min(k, cn - k) ** 0.25)
            cands.append((score, k, pre_m, post_m, diff))
    cands.sort(reverse=True)
    best = None
    for score, k, _pm, _qm, _d in cands[:5]:
        q75_pre = quantile(cy[:k], 0.75)
        q75_post = quantile(cy[k:], 0.75)
        if q75_post - q75_pre > 0.08:
            pre_med = lev(cy[:k])
            post_med = lev(cy[k:])
            if post_med - pre_med >= 0.15:
                best = (score, k, pre_med, post_med, post_med - pre_med)
                break
    if best is None and cands:
        score, k, _pm, _qm, _d = cands[0]
        pre_med = lev(cy[:k])
        post_med = lev(cy[k:])
        if post_med - pre_med >= 0.15:
            best = (score, k, pre_med, post_med, post_med - pre_med)

    def tail_rule_c():
        """Rule C: clear upward departure confined to the very end."""
        if cn < 10:
            return False
        base = lev(cy[:-5])
        a = cn - 1
        last_run = []
        while a >= 0 and cy[a] > base + 0.35:
            last_run.append(a)
            a -= 1
        last_run.reverse()
        if not (2 <= len(last_run) <= 5):
            return False
        if median([cy[x] for x in last_run]) - base < 0.40:
            return False
        first_tail = last_run[0]
        if first_tail == 0:
            return False
        mid = 0.5 * (ct[first_tail - 1] + ct[first_tail])
        if ct[-1] - mid >= 7.0:
            return False
        # A restart transient (right after a gap, decaying) is not C.
        gap_before = ct[first_tail] - ct[first_tail - 1]
        tail_ys = [cy[x] for x in last_run]
        declining = len(tail_ys) >= 3 and tail_ys[-1] < tail_ys[0] - 0.15
        if gap_before > 7.0 and declining:
            return False
        # A return to an earlier high regime is not C.
        tail_med = median(tail_ys)
        earlier = [cy[x] for x in range(first_tail - 1) if abs(cy[x] - tail_med) < 0.15]
        if len(earlier) >= max(3, (first_tail - 1) // 4):
            return False
        return True

    # --- peak scan: spikes whose post median is diluted by the recovery ---
    spike_k = None
    spike_peak = None
    spike_pre = None
    step_grid = max(1, cn // 120)
    for k in range(6, cn - 6, step_grid):
        if ct[k - 1] - ct[0] < 10.0 or ct[-1] - ct[k] < 14.0:
            continue
        pre_med_k = median(sm[max(0, k - 5):k])
        nxt = cy[k:k + 12]
        if len(nxt) < 4:
            continue
        pk = quantile(nxt, 0.9)
        lc = k + 5 * (cn - k) // 6
        late_k = median(sm[max(0, lc - 2):lc + 3])
        if (pk - pre_med_k > 0.45 and late_k - pre_med_k < 0.20
                and (late_k - pre_med_k) < 0.45 * (pk - pre_med_k)):
            spike_k = k
            spike_peak = pk
            spike_pre = pre_med_k
            break
    if spike_k is not None:
        onset = _walk_back_onset(ct, cy, sm, spike_k, spike_pre, spike_peak,
                                  0.15, 0.06, 1.0)
        return ("spike_recovery", onset)

    if best is None:
        if tail_rule_c():
            return ("insufficient_data", None)
        return ("no_change", None)

    _score, k, pre_med, post_med, diff = best
    post_y = cy[k:]
    pn = len(post_y)
    third = max(1, pn // 3)
    early_post = lev(post_y[:third])
    late_post = lev(post_y[-third:])
    peak = quantile(post_y, 0.9)
    elev_thr = pre_med + 0.5 * (peak - pre_med)
    best_run = (0.0, 0)
    run_start = None
    for a in range(k, cn):
        if sm[a] > elev_thr:
            if run_start is None:
                run_start = a
        else:
            if run_start is not None:
                d = ct[a - 1] - ct[run_start]
                c = a - run_start
                if (d, c) > best_run:
                    best_run = (d, c)
                run_start = None
    if run_start is not None:
        d = ct[-1] - ct[run_start]
        c = cn - run_start
        if (d, c) > best_run:
            best_run = (d, c)
    ep_dur, ep_cnt = best_run

    recovered = late_post - pre_med
    elevated = peak - pre_med
    pre_early = lev(cy[: max(3, k // 2)]) if k >= 6 else pre_med
    is_return = abs(late_post - pre_early) < 0.15 and abs(pre_med - pre_early) > 0.25

    if (elevated > 0.30 and recovered < 0.45 * elevated
            and ((ep_dur >= 2.0 and ep_cnt >= 4) or ep_cnt >= 8)):
        label = "spike_recovery"
        level_for_onset = peak
    elif is_return:
        return ("no_change", None)
    elif late_post - early_post > 0.28:
        label = "sustained_rise"
        level_for_onset = late_post
    else:
        label = "step_stable"
        level_for_onset = post_med

    if label == "sustained_rise":
        frac, floor, mad_mult = 0.08, 0.06, 1.0
    elif label == "spike_recovery":
        frac, floor, mad_mult = 0.15, 0.06, 1.0
    else:
        frac, floor, mad_mult = 0.20, 0.08, 2.5
    onset = _walk_back_onset(ct, cy, sm, k, pre_med, level_for_onset,
                             frac, floor, mad_mult,
                             late_post if label == "sustained_rise" else None)
    return (label, onset)


def _walk_back_onset(ct, cy, sm, k, base_level, top_level, frac, floor,
                     mad_mult, late_post=None):
    """Onset: walk back from the changepoint along the run of smoothed
    values above a noise-aware threshold (tolerating up to two dipping
    readings); the onset is the midpoint of the bracketing readings."""
    cn = len(ct)
    pre_all = cy[:k]
    base = base_level
    mad_pre = median([abs(y - base) for y in pre_all]) if pre_all else 0.05
    if late_post is not None:
        # For a rise the pre segment already contains the rise, which
        # inflates mad_pre; use the first half of the pre segment for the
        # noise scale instead.
        early_n = max(6, k // 2)
        early_lev = lev(cy[:early_n])
        mad_pre = median([abs(y - early_lev) for y in cy[:early_n]]) if early_n else mad_pre
    total_o = top_level - base
    thr_o = base + max(floor, frac * total_o, mad_mult * mad_pre)
    # The threshold must stay below the post level, or the smoothed curve
    # can never cross it (a small step plus wide pre drift inflates MAD).
    if total_o > 0:
        thr_o = min(thr_o, base + 0.6 * total_o)
    anchor = k
    if anchor >= cn:
        anchor = cn - 1
    if sm[anchor] <= thr_o:
        fwd = next((a for a in range(k, cn) if sm[a] > thr_o), None)
        anchor = fwd if fwd is not None else k
    start = anchor
    dips = 0
    j = anchor
    while j > 0:
        j -= 1
        if sm[j] > thr_o:
            start = j
            dips = 0
        else:
            dips += 1
            if dips >= 3:
                break
    onset_idx = start if start > 0 else anchor
    if onset_idx <= 0:
        onset = ct[0]
    else:
        onset = 0.5 * (ct[onset_idx - 1] + ct[onset_idx])
    onset = max(ct[0], min(ct[-1], onset))
    return round(onset, 4)


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    try:
        label, onset = classify(ts, vs)
    except Exception:
        label, onset = "no_change", None
    if label not in LABELS:
        label, onset = "no_change", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None or not math.isfinite(onset):
            onset = round(0.5 * (ts[0] + ts[-1]), 4) if ts else 0.0
        onset = max(ts[0], min(ts[-1], onset))
    else:
        onset = None
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.isfile(in_dir):
        stems = [in_dir]
    else:
        stems = sorted(
            os.path.join(in_dir, name)
            for name in os.listdir(in_dir)
            if name.endswith(".in")
        )
    for in_path in stems:
        stem = os.path.splitext(os.path.basename(in_path))[0]
        process_file(in_path, os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
