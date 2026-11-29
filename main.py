"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file in
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output). Python 3.13, standard library only.

Method (every threshold is relative to the series' own scale, in log space,
so values from 0.27 to 1e6 are handled the same way):
  * log-transform values, so relative changes are additive;
  * drop long low "floor" stretches (inactive periods) from the active set;
  * rules A/B for insufficient_data (too few active readings / span < 14d);
  * detect recurring operating levels (two interleaved levels) and, when
    present, build the level curve from the upper level only;
  * build a robust level curve (median per index bin);
  * detect a significant elevation, then tell apart spike (recovers),
    step (new plateau) and sustained rise (keeps climbing);
  * onset = midpoint of the two active readings bracketing the change,
    which is how the reference onsets are defined;
  * unconfirmed tail-only departures are insufficient_data (rule C),
    while a decayed tail is just a transient (no_change).
"""

import json
import math
import os

# A change must lift the level by at least this much (log ratio) to count.
CHANGE_MIN = 0.17
# Capped quadratic loss: residuals beyond 0.5 in log space are capped, so
# isolated sensor glitches cannot dominate a fit.
CAP = 0.25


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def bin_level(seg):
    """Robust level of a small group of log-values.

    If the values split into two clusters separated by a wide gap, the
    upper cluster is the operating level (recurring operating levels, or
    the real readings above a floor), so use its median. Otherwise use the
    plain median (robust to brief transients, whose gaps are small).
    """
    s = sorted(seg)
    best = 0.0
    bi = -1
    for k in range(len(s) - 1):
        g = s[k + 1] - s[k]
        if g > best:
            best = g
            bi = k
    need = max(2, len(s) // 4)
    if best > 0.30 and bi + 1 >= need and len(s) - bi - 1 >= need:
        return median(s[bi + 1:])
    return median(s)


def two_means_split(vals):
    """Best 2-way split of log-values by within-cluster variance.

    Returns (threshold, low_count) or None. Used to find the two operating
    levels (or the two sides of a step) without being fooled by values that
    merely bridge a gap.
    """
    s = sorted(vals)
    n = len(s)
    if n < 6:
        return None
    tot = sum(s)
    tot2 = sum(x * x for x in s)
    pre = 0.0
    pre2 = 0.0
    best = None
    bestk = None
    for k in range(1, n):
        pre += s[k - 1]
        pre2 += s[k - 1] * s[k - 1]
        n1 = k
        n2 = n - k
        ss = (pre2 - pre * pre / n1) + ((tot2 - pre2) - (tot - pre) * (tot - pre) / n2)
        if best is None or ss < best:
            best = ss
            bestk = k
    if bestk is None:
        return None
    return (0.5 * (s[bestk - 1] + s[bestk]), bestk)


def has_operating_levels(ta, ya):
    """True when the series toggles between two interleaved levels.

    The two clusters from a 2-means split must both hold a good share of
    the readings, sit far apart, and be interleaved in time (a step's two
    sides are temporally separated, so they fail this test).
    """
    r = two_means_split(ya)
    if r is None:
        return False
    thr, k = r
    n = len(ya)
    if k < 0.2 * n or n - k < 0.2 * n:
        return False
    s = sorted(ya)
    if s[k] - s[k - 1] < 0.3:
        return False
    low = [i for i in range(n) if ya[i] < thr]
    high = [i for i in range(n) if ya[i] >= thr]
    if math.exp(median([ya[i] for i in low]) - median([ya[i] for i in high])) > 0.35:
        return False
    hs = set(high)
    ls = set(low)

    def frac(group, other):
        c = 0
        for i in group:
            for j in range(max(0, i - 5), min(n, i + 6)):
                if j in other:
                    c += 1
                    break
        return c / len(group) if group else 0.0

    return frac(low, hs) > 0.5 and frac(high, ls) > 0.5


def floor_indices(t, y):
    """Indices belonging to long low floor stretches (inactive periods).

    A reading counts as low when it sits well below the series' median
    level (a largest-gap split is fooled when glitches and a rise bridge
    the gap). A run of such low readings only counts as a floor stretch
    when it lasts several readings and several days and sits far below the
    upper level of its neighbours (the neighbours' 75th percentile, so a
    low operating level next to a floor does not mask it). Isolated
    glitches never form a run, and a low operating level is not far enough
    below its neighbours to count.
    """
    n = len(y)
    if n < 6:
        return set()
    med = median(y)
    low = [v < med - 1.2 for v in y]
    if sum(low) < 3 or sum(low) >= 0.5 * n:
        return set()
    removed = set()
    start = None
    runs = []
    for i, flag in enumerate(low + [False]):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    for a, b in runs:
        if b - a + 1 < 4 or t[b] - t[a] < 3:
            continue
        near = []
        j = a - 1
        c = 0
        while j >= 0 and c < 10:
            if not low[j]:
                near.append(y[j])
                c += 1
            j -= 1
        j = b + 1
        c = 0
        while j < len(y) and c < 10:
            if not low[j]:
                near.append(y[j])
                c += 1
            j += 1
        if not near:
            continue
        near_sorted = sorted(near)
        hi = near_sorted[int(0.75 * (len(near_sorted) - 1))]
        if math.exp(median(y[a:b + 1]) - hi) < 0.15:
            removed.update(range(a, b + 1))
    return removed


def level_curve(ta, ya):
    """Binned robust level curve: list of (time, level, start_idx, end_idx)."""
    n = len(ta)
    per = max(6, n // 12)
    bins = []
    for s in range(0, n, per):
        seg = ya[s:s + per]
        bins.append((ta[s + len(seg) // 2], bin_level(seg), s, s + len(seg)))
    return bins


def cap_loss(r):
    return r * r if abs(r) <= 0.5 else CAP


def step_split(ta, ya, b0, b1, klo, khi):
    """Best split index for a two-level model with fixed levels.

    Minimises the capped loss of "b0 before the split, b1 after it" over the
    readings in [klo, khi). Returns the split index.
    """
    best = None
    bestk = None
    for k in range(klo, khi):
        s = 0.0
        for i in range(klo, khi):
            r = ya[i] - (b0 if i < k else b1)
            s += cap_loss(r)
        if best is None or s < best:
            best = s
            bestk = k
    return bestk


def snap_onset(ta, t_est):
    """Snap a time estimate to the midpoint of the bracketing active readings."""
    if len(ta) < 2:
        return ta[0] if ta else 0.0
    if t_est <= ta[0]:
        return 0.5 * (ta[0] + ta[1])
    if t_est >= ta[-1]:
        return 0.5 * (ta[-2] + ta[-1])
    for k in range(1, len(ta)):
        if ta[k] >= t_est:
            return 0.5 * (ta[k - 1] + ta[k])
    return 0.5 * (ta[-2] + ta[-1])


def tail_departure(ta, ya, base):
    """True when the series ends in a clear upward departure only (rule C).

    The last 2-5 active readings are all clearly above the baseline, the
    midpoint between the last pre-departure reading and the first elevated
    tail reading is under 7 days before the end, and the readings just
    before the tail sit at the baseline. Checked on the raw active readings
    because a short tail is diluted away by binning.
    """
    n = len(ta)
    for k in range(5, 1, -1):
        if n - k < 3:
            continue
        # The tail is a departure when its typical (median) level is
        # clearly above the baseline, the readings just before it sit
        # clearly at the baseline, and the tail jumps clearly above them.
        # A few noisy readings among the tail do not hide it, and a few
        # high noise readings do not fake it. A partially recovered spike
        # fails this because its pre-tail readings are already elevated.
        tail_med = median(ya[n - k:])
        pre = ya[max(0, n - k - 5):n - k]
        if not pre:
            continue
        pre_med = median(pre)
        if (tail_med > base + 0.25 and pre_med < base + 0.10
                and tail_med > pre_med + 0.30):
            mid = 0.5 * (ta[n - k - 1] + ta[n - k])
            if ta[-1] - mid < 7:
                return True
    return False


def classify(t, v):
    y = [math.log(x) for x in v]
    drop = floor_indices(t, y)
    act = [k for k in range(len(t)) if k not in drop]
    ta = [t[k] for k in act]
    ya = [y[k] for k in act]
    n = len(ta)
    # Rule A: fewer than 15 active readings. Rule B: active span < 14 days.
    if n < 15 or ta[-1] - ta[0] < 14:
        return ("insufficient_data", None)

    # Curve set: drop the low operating level (if any) from the level curve.
    upper = has_operating_levels(ta, ya)
    if upper:
        r = two_means_split(ya)
        thr = r[0]
        cidx = [i for i in range(n) if ya[i] >= thr]
        if len(cidx) < 15:
            cidx = list(range(n))
    else:
        cidx = list(range(n))
    cta = [ta[i] for i in cidx]
    cya = [ya[i] for i in cidx]

    bins = level_curve(cta, cya)
    bl = [b[1] for b in bins]
    # Base: median of the three lowest bins, ignoring bins that sit far
    # below the typical bin level (a whole bin of floor readings drags the
    # baseline down when the floor detector misses a stretch).
    med_bl = median(bl)
    low_bins = [b for b in bl if b > med_bl + math.log(0.2)]
    base = median(sorted(low_bins)[:3]) if len(low_bins) >= 3 else median(sorted(bl)[:3])
    # Peak: median of the three highest bins, unless the single highest bin
    # is a genuine peak (at least two of its readings clearly elevated --
    # operating levels can hide the rest of a spike's readings).
    top3 = sorted(bl)[-3:]
    peak = median(top3)
    pmax = max(bl)
    if pmax - peak > 0.3:
        bi = bl.index(pmax)
        s0b, s1b = bins[bi][2], bins[bi][3]
        cnt = sum(1 for i in range(s0b, s1b) if cya[i] > base + 0.5 * (pmax - base))
        if cnt >= 2:
            peak = pmax
    end = median(bl[-3:])
    rise = peak - base
    if rise < CHANGE_MIN:
        # Rule C (direct): a clear upward departure only at the very end
        # is insufficient_data even when the binned peak is too diluted to
        # pass the change threshold. Only checked when no binned change
        # was found -- a confirmed change is handled by the normal path.
        if tail_departure(ta, ya, base):
            return ("insufficient_data", None)
        return ("no_change", None)

    # Coarse transition: the first bin whose level (and the median of the
    # next three bins) is clearly above the baseline. Requiring the
    # following bins to stay up rejects brief transients at the series start.
    thr = base + max(0.20, 0.25 * rise)
    ci = None
    for i in range(len(bins)):
        nxt = [b[1] for b in bins[i:i + 3]]
        if median(nxt) > thr and bins[i][1] > base + max(0.12, 0.15 * rise):
            ci = i
            break
    if ci is None:
        ci = len(bins) - 1

    # Shape: does the elevation last to the end, or does it recover?
    rec = (end - base) / rise if rise > 0 else 0.0
    if rec < 0.5:
        shape = "spike_recovery"
    else:
        post = bins[ci:]
        if len(post) >= 4:
            first = median([b[1] for b in post[:max(1, len(post) // 3)]])
            last = median([b[1] for b in post[-max(1, len(post) // 3):]])
            shape = "sustained_rise" if last - first > 0.22 else "step_stable"
        else:
            shape = "step_stable"

    # A spike must be a genuine multi-reading, multi-day elevation, not a
    # brief restart transient. The bar is counted at a lower cut because a
    # spike's ramp and decay readings sit below half its peak, and
    # operating levels can hide some of them.
    if shape == "spike_recovery":
        cut = base + 0.30 * rise
        hi = [cta[i] for i in range(len(cta)) if cya[i] > cut]
        if len(hi) < 3 or (hi and hi[-1] - hi[0] < 2):
            return ("no_change", None)

    pre_bins = [b[1] for b in bins[:ci]] or [base]
    lb0 = median(pre_bins)
    _, _, s0, s1 = bins[ci]
    ttrans = bins[ci][0]
    cn = len(cta)

    if shape == "spike_recovery":
        # Onset: the first clearly elevated curve-set reading, confirmed
        # by another elevated reading nearby (a lone glitch does not
        # count). A two-level fit is wrong for a spike because the level
        # recovers after it, which would drag the split late.
        cut = base + 0.5 * rise
        onset_t = None
        for i in range(cn):
            if cya[i] > cut:
                conf = any(cya[j] > cut for j in range(i + 1, min(cn, i + 6))
                           if cta[j] - cta[i] <= 5)
                if conf or i == cn - 1:
                    onset_t = cta[i]
                    break
        if onset_t is None:
            onset_t = cta[s0]
        onset = snap_onset(ta, onset_t)
    elif shape == "sustained_rise":
        # Onset: first time a short running median crosses a small fraction
        # of the total rise above the baseline. A small fraction keeps slow
        # rises from being found late. Computed on a subsampled curve set
        # so very dense series stay fast; the result is snapped to the
        # bracketing active readings.
        delta = max(0.10, 0.10 * rise)
        thr2 = lb0 + delta
        st = max(1, cn // 300) if cn > 300 else 1
        idx = list(range(0, cn, st))
        onset_t = None
        prev = None
        for p, i in enumerate(idx):
            lo = idx[p - 1] if p >= 1 else i
            hi2 = idx[p + 1] if p + 1 < len(idx) else i
            lv = bin_level(cya[lo:hi2 + 1])
            if lv > thr2:
                if prev is not None:
                    f = (thr2 - prev[1]) / (lv - prev[1]) if lv != prev[1] else 0.0
                    onset_t = prev[0] + f * (cta[i] - prev[0])
                else:
                    onset_t = cta[i]
                break
            prev = (cta[i], lv)
        if onset_t is None:
            onset_t = cta[s0]
        onset = snap_onset(ta, onset_t)
    else:
        # Step: fit the two-level model around the transition. The upper
        # level is the plateau that follows.
        lb1 = median([b[1] for b in bins[ci + 1:]] or [peak])
        klo = 0
        while klo < cn and cta[klo] < ttrans - 20:
            klo += 1
        khi = cn
        while khi > klo + 1 and cta[khi - 1] > ttrans + 20:
            khi -= 1
        klo = max(1, klo)
        khi = min(cn - 1, khi)
        if khi - klo > 120:
            step = (khi - klo) // 120 + 1
            sub = list(range(klo, khi, step))
            sub_t = [cta[i] for i in sub]
            sub_y = [cya[i] for i in sub]
            kk = step_split(sub_t, sub_y, lb0, lb1, 1, len(sub))
            onset_t = 0.5 * (sub_t[kk - 1] + sub_t[kk]) if kk else cta[s0]
        else:
            k = step_split(cta, cya, lb0, lb1, klo, khi)
            if k is None or k <= 0 or k >= cn:
                onset_t = cta[s0]
            else:
                onset_t = 0.5 * (cta[k - 1] + cta[k])
        onset = snap_onset(ta, onset_t)

    # Split index in the active set for the confirmation check.
    k = 1
    while k < n and ta[k] < onset:
        k += 1
    pre = ta[:k]
    post = ta[k:]
    pre_ok = len(pre) >= 6 and len(pre) > 1 and pre[-1] - pre[0] >= 10
    post_ok = len(post) >= 7 and len(post) > 1 and post[-1] - post[0] >= 14
    if not (pre_ok and post_ok):
        if not post_ok:
            # Tail-only departure: rule C when the tail stays clearly
            # elevated (2-5 readings, midpoint span < 7 days); a tail that
            # has decayed back, or was never clearly up, is only a
            # transient or noise.
            if len(post) >= 2 and len(post) <= 5 and median(ya[k:]) > lb0 + 0.25:
                mid = 0.5 * ((pre[-1] if pre else post[0]) + post[0])
                if ta[-1] - mid < 7:
                    return ("insufficient_data", None)
            if len(post) <= 5 and median(ya[k:]) < lb0 + 0.5 * rise:
                return ("no_change", None)
            # A marginal elevation that cannot be confirmed is drift or
            # noise, not a change; only a clear change stays unconfirmed.
            return ("no_change", None) if rise < 0.30 else ("insufficient_data", None)
        return ("no_change", None) if rise < 0.30 else ("insufficient_data", None)
    return (shape, onset)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        return
    name = names[0]
    stem = name[:-3]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
        data = json.load(f)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    try:
        label, onset = classify(t, v)
    except Exception:
        label, onset = "no_change", None
    if onset is not None:
        onset = round(float(onset), 4)
        if onset < t[0]:
            onset = round(float(t[0]), 4)
        if onset > t[-1]:
            onset = round(float(t[-1]), 4)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
