#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from each
/input/<id>.in and writes {"ranked": [...]} to /output/<id>.out.

A game is eligible when visits < 25,000 and breaks out when its visits
reach 100,000 within the 30 days after the snapshot.  The forecaster is a
logistic model over per-game features, fitted on the 12 public practice
snapshots (see the design notes in the comments).  It runs offline on the
standard library only and is fully deterministic.

Design, in brief
----------------
* Spike-robust trend: a one-day spike (a day more than 3x both neighbours)
  is replaced by the neighbours' mean, so a single-day flash cannot pose
  as growth.  The log-linear trend (slope, R^2, fitted end level) is then
  fitted over the game's *active* window only, from its first nonzero day,
  so a launch's leading zeros do not inflate the slope.
* Fresh launches (released < 7 days ago) get their slope neutralised: with
  only a few days of history the slope is noise, and level, favorites
  share and session length decide instead.
* The key quantity is the *required rate*: the exponential daily growth
  rate a game would need, from its current level (median of the last
  3 days), for its next 30 days to carry it from its current visits to
  100,000.  The margin (slope minus required rate) is the model's main
  growth signal, next to the fitted level versus the visits still needed.
* Staying power shows in the favorites share and session length; fading
  after a peak shows in peak age and post-peak decline.
* Week type: the established games (>= 25,000 visits, not eligible but
  visible in the same snapshot) reveal the platform drift.  Their median
  daily-visits ratio (last 3 days / first 3 days, and second week / first
  week, averaged) is far below 1 in a week where nothing breaks out
  (0.80-0.83 in practice) and 0.90+ in every breakout week, so drift
  below 0.87 answers with an empty list.  The same drift also enters the
  model as a feature (viral weeks lift every game's odds) and sets the
  pick cap (3 / 6 / 10).
* Pick count is adaptive: k = max(3, min(cap, round(0.7 * sum(P)))),
  only games with P >= 0.05 are picked.  Extra picks dilute the DCG
  score on quiet weeks, while on viral weeks (10+ breakouts) a full
  list of 10 costs nothing extra.
"""

import json
import math
import os
import sys
from statistics import median

# ---------------------------------------------------------------------------
# Fitted model (logistic regression on the 12 practice snapshots, ridge
# lambda 3, winsorised + standardised features).  Feature order:
# slope, slope_r2, r2, margin, med3_need, fit_need, growth, fav, sess,
# logage, launch, peak_age, decline, spike, drift, launch_drift, logactive.
# ---------------------------------------------------------------------------
WEIGHTS = [
    -0.10176583982098866,  # slope (launch-neutralised, active-window log-linear)
    0.8996484866533926,   # slope * r2 (growth only counts when it is consistent)
    -0.20715957487079456,  # r2 of the trend fit
    0.4967087758855168,   # margin: slope minus the rate still required to reach 100k
    -0.6042569689921226,  # log1p(median last-3-days * 30 / visits still needed)
    1.2596469209650851,   # log1p(fitted end level * 30 / visits still needed)
    -0.78491818048257,    # log growth, second week vs first week (clipped)
    0.4571121087879392,   # favorites share
    0.542773345963238,    # log session length
    -0.3886307165414172,  # log age
    0.043356458703203295,  # fresh launch (< 7 days)
    0.03482937362714469,  # days since the (cleaned) peak
    -0.7338135249594039,  # post-peak decline
    0.0,                  # one-day spike flag (fitted weight 0; kept for the record)
    0.6189248107731211,   # platform drift of established games
    0.6149849918485805,   # launch * drift (launches ride viral weeks)
    -0.01864871029340892,  # log active days
]
BIAS = -5.750345419739288

# Per-feature (winsorise low, winsorise high, mean, std), same fit.
SCALER = {
    "slope": (-0.1312910034521413, 0.23590994250135464, 0.015959110106455485, 0.07238668586727537),
    "slope_r2": (-0.11961765221350691, 0.201037302826194, 0.008115436290508912, 0.05386822369691872),
    "r2": (0.0, 1.0, 0.41871546229179357, 0.3449147825379375),
    "margin": (-0.34859934335933757, 0.16441889904433465, -0.15295544506263709, 0.11282451749919187),
    "med3_need": (0.0, 0.5010546160024777, 0.07823269754601049, 0.10394831667598071),
    "fit_need": (0.0009411612514360893, 0.4499579515936391, 0.08222266839434857, 0.10163700671176974),
    "growth": (-0.791630710244458, 3.0, 0.741580946136242, 1.1959483568620077),
    "fav": (0.011046041087166211, 0.14878451576823, 0.052337429796417534, 0.029240490055376017),
    "sess": (0.9555114450274363, 3.5856271228869803, 2.460202415096587, 0.6139970511008506),
    "logage": (0.0, 6.181588525981257, 3.5725798653832754, 1.581420328754086),
    "launch": (0.0, 1.0, 0.15741935483870967, 0.3641956912991614),
    "peak_age": (0.0, 13.0, 5.457204301075269, 4.7147898995576405),
    "decline": (0.0, 0.946784717190699, 0.3211137112205203, 0.26761959506554667),
    "spike": (0.0, 0.0, 0.0, 1.0),
    "drift": (0.8031950525928193, 1.292090464646292, 1.0057181758227924, 0.17520889912487358),
    "launch_drift": (0.0, 1.2879460261060318, 0.1567147541033477, 0.3687048097575596),
    "logactive": (0.0, 2.6390573296152584, 2.35329440602309, 0.6219803434936491),
}
FEATURES = list(SCALER.keys())

# Pick rule.
GATE = 0.87      # drift below this: a no-breakout week, answer []
P_MIN = 0.05     # minimum probability to be picked
FACTOR = 0.7     # k ~ 0.7 * expected number of breakouts
CAP_LO = 0.95    # drift below this: at most 3 picks
CAP_HI = 1.10    # drift below this: at most 6 picks, else 10
TARGET = 100000
ELIGIBLE_BELOW = 25000


def clean_spikes(daily):
    """Replace a one-day spike (>3x both neighbours) by their mean."""
    d = list(daily)
    for i in range(1, len(d) - 1):
        left, cur, right = d[i - 1], d[i], d[i + 1]
        if cur > 3 * max(left, 1) and cur > 3 * max(right, 1):
            d[i] = (left + right) / 2
    return d


def log_linear(xs, ys):
    """Least-squares slope/intercept of ys on xs; returns (slope, r2, fit_last)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    fit_last = math.exp(my + slope * (xs[-1] - mx)) - 1.0
    return slope, r2, max(fit_last, 0.0)


def required_rate(level, need):
    """Daily exponential rate r with level*(exp(30r)-1)/r == need (0 if flat suffices)."""
    if level <= 0:
        return 0.5
    if level * 30 >= need:
        return 0.0
    lo, hi = 0.0, 0.5
    for _ in range(40):
        mid = (lo + hi) / 2
        val = level * (math.exp(30 * mid) - 1) / mid if mid > 0 else level * 30
        if val < need:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def game_features(game, drift):
    """Feature dict for one eligible game (drift already computed for the week)."""
    daily = game["daily_visits"]
    cleaned = clean_spikes(daily)
    n = len(cleaned)
    # Active window: from the first nonzero day, so leading zeros (a game
    # released mid-window) cannot fake a steep slope.
    first = next((i for i, v in enumerate(cleaned) if v > 0), n - 1)
    window = cleaned[first:]
    na = len(window)
    if na >= 2:
        slope, r2, fit_last = log_linear(
            list(range(na)), [math.log(v + 1) for v in window]
        )
    else:
        slope, r2 = 0.0, 0.0
        fit_last = float(window[-1]) if window else 0.0

    visits = game["visits"]
    need = max(TARGET - visits, 1)
    med3 = median(cleaned[-3:])
    level = max(med3, 1.0)
    first_week = sum(cleaned[:7])
    second_week = sum(cleaned[7:])
    growth = math.log((second_week + 10) / (first_week + 10))
    growth = max(-3.0, min(3.0, growth))
    fav = game["favorites"] / max(visits, 1)
    age = game["days_since_release"]
    launch = 1.0 if age < 7 else 0.0
    # Fresh launches: neutralise the slope, level/favorites/session decide.
    slope_used = 0.0 if launch else slope
    peak_i = cleaned.index(max(cleaned))
    peak_age = float((n - 1) - peak_i)
    peak_val = cleaned[peak_i]
    decline = (peak_val - cleaned[-1]) / max(peak_val, 1) if peak_val > 0 else 0.0
    spike = 1.0 if max(daily) > 3 * max(max(cleaned), 1) else 0.0
    dr = drift if drift is not None else 1.0

    return {
        "slope": slope_used,
        "slope_r2": slope_used * r2,
        "r2": r2,
        "margin": slope_used - required_rate(level, need),
        "med3_need": math.log1p(med3 * 30 / need),
        "fit_need": math.log1p(fit_last * 30 / need),
        "growth": growth,
        "fav": fav,
        "sess": math.log(max(game["avg_session_min"], 0.1)),
        "logage": math.log(max(age, 1)),
        "launch": launch,
        "peak_age": peak_age,
        "decline": decline,
        "spike": spike,
        "drift": dr,
        "launch_drift": launch * dr,
        "logactive": math.log(max(na, 1)),
    }


def breakout_probability(feats):
    """Logistic model: winsorise + standardise each feature, dot, sigmoid."""
    z = BIAS
    for name, w in zip(FEATURES, WEIGHTS):
        lo, hi, mean, sd = SCALER[name]
        v = feats[name]
        if v < lo:
            v = lo
        elif v > hi:
            v = hi
        z += w * (v - mean) / sd
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def week_drift(games):
    """Platform drift from established games (>= 25k visits).

    Median over those games of (last 3 days / first 3 days) and of
    (second week / first week), averaged.  Returns None when too few
    established games exist to read the week (e.g. the tiny example).
    """
    established = [g for g in games if g["visits"] >= ELIGIBLE_BELOW]
    if len(established) < 20:
        return None

    def median_ratio(days_a, days_b):
        ratios = []
        for g in established:
            d = g["daily_visits"]
            a = sum(d[days_a])
            b = sum(d[days_b])
            if a > 0:
                ratios.append(b / a)
        return median(ratios) if ratios else 1.0

    short = median_ratio(slice(0, 3), slice(-3, None))
    long = median_ratio(slice(0, 7), slice(7, None))
    return (short + long) / 2


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games", [])
    drift = week_drift(games)
    if drift is not None and drift < GATE:
        return []  # a week where nothing breaks out: empty list scores 1

    scored = []
    total_p = 0.0
    for game in games:
        if game["visits"] >= ELIGIBLE_BELOW:
            continue
        p = breakout_probability(game_features(game, drift))
        total_p += p
        if p >= P_MIN:
            scored.append((game["id"], p))
    if not scored:
        return []

    # Highest probability first; id breaks ties so the output is stable.
    scored.sort(key=lambda item: (-item[1], item[0]))
    d = drift if drift is not None else 1.0
    cap = 3 if d < CAP_LO else (6 if d < CAP_HI else 10)
    k = max(3, min(cap, round(FACTOR * total_p)))
    return [gid for gid, _ in scored[:k]]


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(
        name for name in os.listdir(in_dir) if name.endswith(".in")
    )
    for name in names:
        case_id = name[: -len(".in")]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        with open(
            os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8"
        ) as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main(sys.argv)
