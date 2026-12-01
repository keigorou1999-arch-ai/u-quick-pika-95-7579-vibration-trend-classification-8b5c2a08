import json, os, math
from bisect import bisect_left, bisect_right

L25, L65 = math.log(2.5), math.log(6.5)


def med(a):
    b = sorted(a)
    n = len(b)
    return b[n // 2] if n % 2 else (b[n // 2 - 1] + b[n // 2]) / 2


def quant(a, q):
    b = sorted(a)
    k = (len(b) - 1) * q
    i = int(k)
    return b[i] if i + 1 >= len(b) else b[i] + (b[i + 1] - b[i]) * (k - i)


def runmed(y, k):
    h = k // 2
    return [med(y[max(0, i - h):i + h + 1]) for i in range(len(y))]


def widequant(t, y, days, cap, mn, q):
    out = []
    n = len(y)
    for i in range(n):
        lo = max(bisect_left(t, t[i] - days), i - cap)
        hi = min(bisect_right(t, t[i] + days), i + cap + 1)
        if hi - lo < mn:
            lo = max(0, i - mn // 2)
            hi = min(n, lo + mn)
            lo = max(0, hi - mn)
        out.append(quant(y[lo:hi], q))
    return out


def slope(t, y):
    n = len(t)
    mt = sum(t) / n
    my = sum(y) / n
    sxx = sum((a - mt) ** 2 for a in t)
    return sum((a - mt) * (b - my) for a, b in zip(t, y)) / sxx if sxx > 0 else 0.0


def knee(t, y, lo, hi):
    """Least-squares onset of a flat-then-power-law rise y = a + c (t - tau)^p."""
    g = max(1, -(-len(t) // 600))
    t, y = t[::g], y[::g]
    lo, hi = lo // g, max(lo // g + 1, hi // g)
    n = len(t)
    Y = sum(y)
    YY = sum(b * b for b in y)

    def sse(k, p):
        c = t[k]
        h = [(a - c) ** p if a > c else 0.0 for a in t]
        sh = sum(h)
        shh = sum(x * x for x in h)
        shy = sum(x * b for x, b in zip(h, y))
        det = n * shh - sh * sh
        if det <= 1e-12:
            return None
        a0 = (Y * shh - sh * shy) / det
        c0 = (n * shy - sh * Y) / det
        return YY - (a0 * Y + c0 * shy) if c0 > 0 else None

    best = None
    step = max(1, (hi - lo) // 80)
    for p in (0.6, 1.0, 1.5):
        for k in range(lo, hi, step):
            v = sse(k, p)
            if v is not None and (best is None or v < best[0]):
                best = (v, k, p)
    if best is None:
        return t[lo]
    _, k0, p0 = best
    for k in range(max(lo, k0 - step), min(hi, k0 + step + 1)):
        v = sse(k, p0)
        if v is not None and v < best[0]:
            best = (v, k, p0)
    return t[best[1]]


def classify(t, v):
    n = len(t)
    y = [math.log(x) for x in v]
    # --- floor (inactive) readings: a wide multiplicative gap below the active levels
    ys = sorted(y)
    cut = None
    gaps = sorted(((ys[i] - ys[i - 1], i) for i in range(1, n)), reverse=True)
    for small in (False, True):
        for g, i in gaps:
            if g < L25:
                break
            if n - i >= 3 and (i >= 3 or small) and med(ys[i:]) - med(ys[:i]) > L65:
                cut = ys[i]
                break
        if cut is not None:
            break
    isfloor = [cut is not None and x < cut for x in y]
    for i in range(1, n - 1):  # a lone active reading inside an inactive period is a glitch
        if not isfloor[i] and isfloor[i - 1] and isfloor[i + 1] and cut is not None:
            isfloor[i] = True
    act = []
    shape = []
    restart = set()
    for i in range(n):
        if isfloor[i]:
            if 0 < i < n - 1 and not isfloor[i - 1] and not isfloor[i + 1]:
                act.append(i)  # a lone floor reading between active ones: counted, not shaped
            continue
        act.append(i)
        if i > 0 and isfloor[i - 1] and (i < 2 or isfloor[i - 2]):
            restart.add(len(shape))
        shape.append(i)
    if len(act) < 15 or t[act[-1]] - t[act[0]] < 14:
        return "insufficient_data", None
    if len(shape) < 8:
        return "no_change", None
    ts = [t[i] for i in shape]
    yv = [y[i] for i in shape]
    m = len(ts)
    # --- single-reading glitches
    G = max(5.25 * med([abs(yv[i] - yv[i - 1]) for i in range(1, m)]), 0.4)
    keep = []
    for i in range(m):
        a = yv[i - 1] if i > 0 else None
        b = yv[i + 1] if i < m - 1 else None
        if a is not None and b is not None:
            if (yv[i] - a) * (yv[i] - b) > 0 and min(abs(yv[i] - a), abs(yv[i] - b)) > G and abs(a - b) < G / 2:
                continue
        elif a is None and abs(yv[i] - b) > G and abs(b - yv[2]) < G / 2:
            continue
        elif b is None and abs(yv[i] - a) > G and abs(a - yv[m - 3]) < G / 2:
            continue
        keep.append(i)
    restart = {keep.index(i) for i in restart if i in keep}
    return shape_label([ts[i] for i in keep], [yv[i] for i in keep], restart, [t[i] for i in act])


def shape_label(ts, yv, restart, tact):
    m = len(ts)
    full_t, full_y = ts, yv
    if m > 1600:  # bin dense series
        g = -(-m // 1200)
        ts = [med(ts[i:i + g]) for i in range(0, m, g)]
        yv = [med(yv[i:i + g]) for i in range(0, m, g)]
        restart = {i // g for i in restart}
        m = len(ts)
    s = runmed(yv, 5)
    sig = max(1.4826 * med([abs(a - b) for a, b in zip(yv, s)]), 0.01)
    # --- brief elevated blips (transients, clusters of glitches) are not changes: drop them
    b = widequant(ts, yv, 10, 60, 9, 0.75)
    thr_e = max(3 * sig, 0.1)
    el = [yv[i] - b[i] > thr_e for i in range(m)]
    drop = set()
    i = 0
    while i < m:
        if not el[i]:
            i += 1
            continue
        j = i
        while j + 1 < m and (el[j + 1] or (j + 2 < m and el[j + 2])):
            j += 1
        if j < m - 1 and i > 0:
            before = med(yv[max(0, i - 5):i])
            after = med(yv[j + 1:j + 6])
            mid = (before + max(yv[i:j + 1])) / 2
            hi_t = [ts[k] for k in range(i, j + 1) if yv[k] > mid]
            if hi_t and hi_t[-1] - hi_t[0] < 1.5 and abs(after - before) < thr_e:
                drop.update(range(i, j + 1))
        i = j + 1
    if drop and m - len(drop) >= 8:
        keep = [i for i in range(m) if i not in drop]
        restart = {keep.index(i) for i in restart if i in keep}
        ts = [ts[i] for i in keep]
        yv = [yv[i] for i in keep]
        m = len(ts)
        s = runmed(yv, 5)
        sig = max(1.4826 * med([abs(a - b) for a, b in zip(yv, s)]), 0.01)
    # --- end level and the first persistent departure above the pre-change levels
    E = med(yv[min(bisect_left(ts, ts[-1] - 10), m - 5):])
    k0 = max(6, bisect_right(ts, ts[0] + 10))
    k = k0
    Bc = med(s[:k])

    def first_above(mid, lo):
        """Earliest index from which the level stays above mid (9 readings in 10 allowed to dip)."""
        k2 = m
        cnt = 0
        for i in range(m - 1, lo - 1, -1):
            cnt += s[i] > mid
            if s[i] > mid and cnt >= 0.9 * (m - i):
                k2 = i
        return k2

    for _ in range(5):
        k2 = first_above((Bc + E) / 2, 3)
        if k2 == k or k2 < 3:
            break
        k = k2
        Bc = med(s[:k])
    j = k
    for _ in range(4):  # walk the departure back to where the level left the pre-change band
        Bh = quant(s[:j], 0.9)
        lim = min(Bh + 2 * sig, (Bh + E) / 2)
        j2 = k
        while j2 > 1 and s[j2 - 1] > lim:
            j2 -= 1
        if j2 == j:
            break
        j = j2
    j = max(j, 3)
    Bc = med(s[:j])
    Bh = quant(s[:j], 0.9)
    thr1, thr2 = max(0.12, 3 * sig), max(0.06, 1.5 * sig)
    pre_ok = j >= 6 and ts[j - 1] - ts[0] >= 10
    if k < m and pre_ok and E - Bc > thr1 and E - Bh > thr2:
        onset = (ts[j - 1] + ts[j]) / 2
        if m - j >= 7 and ts[-1] - ts[j] >= 14:
            p = max(range(j, m), key=lambda i: s[i])
            K = s[p]
            lim = (Bh + K) / 2
            hi_t = [ts[i] for i in range(j, m) if s[i] > lim]
            if (K - E) / (K - Bh) >= 0.6 and len(hi_t) >= 3 and hi_t[-1] - hi_t[0] >= 1.5:
                lim = min(Bh + 2 * sig, lim)
                while p > 1 and s[p - 1] > lim:
                    p -= 1
                return "spike_recovery", (ts[p - 1] + ts[p]) / 2
            h = min(j + (m - j) // 2, m - 5)
            R = slope(ts[h:], yv[h:]) * (ts[-1] - ts[h])
            # still rising at the end: the last quarter of the post period sits above its second quarter
            q = [bisect_left(ts, ts[j] + i * (ts[-1] - ts[j]) / 4) for i in (1, 2, 3)]
            if q[1] - q[0] < 3 or m - q[2] < 3:
                q = [j + i * (m - j) // 4 for i in (1, 2, 3)]
            T24 = med(s[q[2]:]) - med(s[q[0]:q[1]])
            thrT = max(0.08, 2.5 * sig)
            if T24 > thrT or (T24 > thrT / 2 and R > max(0.12, 4 * sig * math.sqrt(12 / (m - h)))):
                # a slow rise already under way before the level leaves the band: lean on the fitted knee
                kk = bisect_left(ts, knee(ts, s, 6, m - 7))
                if j - kk >= 4 and slope(ts[kk:j], s[kk:j]) * (ts[j - 1] - ts[kk]) > max(0.03, 1.5 * sig):
                    return "sustained_rise", ts[kk]
                return "sustained_rise", onset
            return "step_stable", onset
        kk = bisect_left(ts, knee(ts, s, 6, m - 7))
        if (j - kk >= 4 and m - kk >= 7 and ts[-1] - ts[kk] >= 14
                and slope(ts[kk:j], s[kk:j]) * (ts[j - 1] - ts[kk]) > max(0.05, 2 * sig)):
            return "sustained_rise", ts[kk]
        if any(abs(r - j) <= 2 for r in restart):
            return "no_change", None
        return "insufficient_data", None
    # --- spike: a multi-day elevation that recovers
    best = None
    for p in range(6, m - 7):
        if ts[p] - ts[0] >= 10 and (best is None or s[p] > s[best]):
            best = p
    if best is not None:
        p = best
        K = s[p]
        a = min(k0, p)
        for _ in range(4):
            Bh = quant(s[:a], 0.9)
            Bc = med(s[:a])
            mid = (Bh + K) / 2
            a2 = p
            while a2 > 1 and s[a2 - 1] > mid:
                a2 -= 1
            if a2 == a:
                break
            a = a2
        e = p
        while e + 1 < m and s[e + 1] > mid:
            e += 1
        ok = (K - Bh > max(0.15, 3 * sig) and K - Bc > thr1 and e - a >= 2 and ts[e] - ts[a] >= 1.5
              and a >= 6 and ts[a - 1] - ts[0] >= 10 and m - a >= 7 and ts[-1] - ts[a] >= 14
              and E - Bc <= 0.5 * (K - Bc) and not any(0 <= a - r <= 2 for r in restart))
        if ok:
            lim = min(Bh + 2 * sig, mid)
            j = a
            while j < p and yv[j] <= lim:
                j += 1
            while j > 1 and yv[j - 1] > lim:
                j -= 1
            return "spike_recovery", (ts[j - 1] + ts[j]) / 2
    # --- rule C: a short elevated tail
    fm = len(full_y)
    if fm <= 2000:
        ref = quant(runmed(full_y[:fm - 7], 5), 0.9) + max(0.12, 3 * sig)
        L = 0
        while L < 7 and full_y[fm - 1 - L] > ref:
            L += 1
        if 2 <= L <= 6:
            t0 = full_t[fm - L]
            i = bisect_left(tact, t0)
            if i > 0 and tact[-1] - (tact[i - 1] + t0) / 2 < 7:
                if any(abs(r - (m - L)) <= 2 for r in restart):
                    return "no_change", None
                return "insufficient_data", None
    return "no_change", None


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for f in os.listdir(ind):
        if not f.endswith(".in"):
            continue
        with open(os.path.join(ind, f), encoding="utf-8") as fh:
            d = json.loads(fh.readline())
        try:
            label, onset = classify([float(x) for x in d["timestamps"]], [float(x) for x in d["values"]])
        except Exception:
            label, onset = "no_change", None
        if onset is not None:
            onset = round(min(max(onset, d["timestamps"][0]), d["timestamps"][-1]), 4)
        with open(os.path.join(outd, f[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


main()
