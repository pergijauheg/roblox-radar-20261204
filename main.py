"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out.  Stdlib only, deterministic, no network.

Method (fitted on the 12 public practice snapshots):
  * spike-robust log-linear trend of each game's 14 daily visits
    (one-day spikes are replaced by their neighbours before fitting);
  * a logistic model scores every eligible game (visits < 25000) from
    trend, level vs. the visits still needed for 100k, growth,
    favourites share, session length, age and spike behaviour;
  * the week's kind is read off the established games (visits >= 25000):
    when their daily visits drift down the week has no breakout and the
    answer is the empty list; otherwise the pick count adapts to the
    drift and to the summed breakout probability.
"""
import json
import math
import os
import sys

# Logistic model fitted on p01-p12 (59 breakouts / 2315 eligible games).
# Features, in order:
#   slope, log_ratio, log_med3req, growth, log_fav, log_sess, log_days,
#   new, r2, cons, spike_last3, log_jump_last, log_max_jump,
#   peak_age, post_decline
W = [0.6096542228033662, 1.2061214390716108, -0.17294416624148057,
     0.3393469612647903, 0.4527738712990541, 0.29409591567916155,
     -0.11037459524612765, 0.16849023338215924, 0.03234184761961415,
     0.05830375613347963, -0.11399479355328268, 0.21292981318946042,
     -0.5326594974467445, 0.08489050247072805, 0.4529951549016092]
B = -4.859038532848077
MU = [0.015703513592918016, -3.3686632149395423, -3.5097959958117957,
      0.12119505161828632, -3.1134478396372107, 2.459892476786995,
      3.5727746340272715, 0.12731182795698925, 0.3373940932315756,
      0.5026693617016198, 0.018494623655913978, 0.024385523479464117,
      0.6631489022592746, 5.462795698924731, 0.6773331513959757]
SD = [0.0718601841815487, 1.6021117345179698, 1.7327498265672938,
      0.8157933201318004, 0.5982040179508085, 0.6200913314377849,
      1.581743115502804, 0.3333219561013634, 0.33617638037200775,
      0.2002415767843694, 0.13473148314978234, 0.4666108956592029,
      0.8096941992273906, 4.7121910903781865, 0.26952860714125054]


def spike_mask(d):
    n = len(d)
    m = [False] * n
    for i, v in enumerate(d):
        if v <= 0:
            continue
        neigh = []
        if i > 0 and d[i - 1] > 0:
            neigh.append(d[i - 1])
        if i < n - 1 and d[i + 1] > 0:
            neigh.append(d[i + 1])
        if neigh and v > 3.0 * max(neigh) and v > 300:
            m[i] = True
    if n >= 4 and d[-1] > 0:
        prev = [x for x in d[-4:-1] if x > 0]
        if prev and d[-1] > 3.0 * max(prev) and d[-1] > 300:
            m[-1] = True
    return m


def game_features(g):
    d = list(g["daily_visits"])
    n = len(d)
    m = spike_mask(d)
    dc = []
    for i, v in enumerate(d):
        if not m[i]:
            dc.append(v)
            continue
        neigh = [d[j] for j in (i - 1, i + 1)
                 if 0 <= j < n and not m[j] and d[j] > 0]
        if neigh:
            dc.append(int(sum(neigh) / len(neigh)))
        elif dc:
            dc.append(dc[-1])
        else:
            dc.append(0)
    pos = [(i, v) for i, v in enumerate(dc) if v > 0]
    slope = 0.0
    level = dc[-1] if dc else 0
    r2 = 0.0
    if len(pos) >= 3:
        xs = [i for i, _ in pos]
        ys = [math.log(v) for _, v in pos]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den:
            slope = sum((x - mx) * (y - my)
                        for x, y in zip(xs, ys)) / den
            inter = my - slope * mx
            level = math.exp(inter + slope * (n - 1))
            ss_tot = sum((y - my) ** 2 for y in ys)
            ss_res = sum((y - (inter + slope * x)) ** 2
                         for x, y in zip(xs, ys))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    elif pos:
        level = pos[-1][1]
    slope_c = max(-0.10, min(0.35, slope))
    last3 = sum(dc[-3:]) / 3.0
    med3 = sorted(dc[-3:])[len(dc[-3:]) // 2]
    first3 = sum(v for _, v in pos[:3]) / max(len(pos[:3]), 1)
    growth = math.log(max(last3, 1.0) / max(first3, 1.0))
    inc = 0
    tot = 0
    for a, b in zip(dc, dc[1:]):
        if a > 0 and b > 0:
            tot += 1
            if b >= a:
                inc += 1
    cons = inc / max(tot, 1)
    if len(pos) < 7:
        # A launch's first days are launch dynamics, not a growth signal:
        # the fitted slope and fit quality are neutralised for such games.
        slope_c = 0.0
        r2 = 0.0
    jumps = [d[i] / max(d[i - 1], 1) for i in range(1, n)
             if d[i] > 0 and d[i - 1] > 0]
    max_jump = max(jumps) if jumps else 1.0
    jump_last = (d[-1] / max(d[-2], 1)
                 if n >= 2 and d[-2] > 0 else 1.0)
    pk = max(range(n), key=lambda i: d[i])
    peak_age = float((n - 1) - pk)
    post_decline = d[-1] / max(d[pk], 1) if d[pk] > 0 else 1.0
    visits = g["visits"]
    req = (100000 - visits) / 30.0
    fav = g["favorites"] / max(visits, 1)
    return [
        slope_c,
        math.log(max(level, 1.0) / req),
        math.log(max(med3, 1.0) / req),
        growth,
        math.log(max(fav, 0.005)),
        math.log(max(g["avg_session_min"], 1.0)),
        math.log(max(g["days_since_release"], 1)),
        1.0 if g["days_since_release"] <= 4 else 0.0,
        r2,
        cons,
        1.0 if any(m[-3:]) else 0.0,
        math.log(max(min(jump_last, 20.0), 0.05)),
        math.log(max(min(max_jump, 30.0), 1.0)),
        peak_age,
        post_decline,
    ]


def prob(feat):
    z = B
    for w, x, mu, sd in zip(W, feat, MU, SD):
        z += w * (x - mu) / sd
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def drift_inelig(games):
    big = [g for g in games if g["visits"] >= 25000]
    pool = big if big else games
    if not pool:
        return 1.0
    n = len(pool[0]["daily_visits"])
    if n < 3:
        return 1.0
    first = sum(sum(g["daily_visits"][i] for g in pool)
                for i in range(3)) / 3.0
    last = sum(sum(g["daily_visits"][i] for g in pool)
               for i in range(n - 3, n)) / 3.0
    return last / first if first > 0 else 1.0


def rank(snap):
    games = snap["games"]
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        scored.append((prob(game_features(g)), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    drift = drift_inelig(games)
    if drift < 0.93:
        return []
    cap = 3 if drift < 1.05 else (6 if drift < 1.20 else 10)
    total = sum(p for p, _ in scored)
    k = max(3, min(cap, round(0.7 * total)))
    return [gid for p, gid in scored if p >= 0.05][:k]


def main():
    in_dir = sys.argv[1] if len(sys.argv) > 1 else "/input"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "/output"
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        picks = rank(snap)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
