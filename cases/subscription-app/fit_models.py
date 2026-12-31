"""Read the regional test and fit every version of the marketing mix model.

This is the slow step (about an hour on two cores). It saves draws to results/draws.npz,
so analyze.py can be rerun in seconds.

Usage:
    python cases/subscription-app/fit_models.py
    python cases/subscription-app/fit_models.py --only held_mid held_low   # refit some versions
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "src")]

from mmx import geotest, model  # noqa: E402
from simulate import CHANNELS, TEST_WEEKS, WEEKS  # noqa: E402

TYPICAL_VALUE = 80.0  # first-year margin from a typical subscriber; sets the scale of Meridian's priors
STEPS = np.round(np.arange(0.6, 1.401, 0.05), 2)  # spending levels to price, as multiples of today's
RECENT = 26


def grid(df, column, start, stop):
    d = df[(df.week_number >= start) & (df.week_number < stop)]
    return d.pivot(index="region", columns="week_number", values=column).to_numpy(float)


def read_test(df, adjusted=True):
    """The 8 weeks with search off, against the 8 weeks before."""
    dark = df[df.week_number == WEEKS].sort_values("region").search_off.to_numpy()
    before = grid(df, "signups", WEEKS - 8, WEEKS)
    during = grid(df, "signups", WEEKS, WEEKS + TEST_WEEKS)
    interest = np.log(grid(df, "search_interest", WEEKS, WEEKS + TEST_WEEKS).mean(1)
                      / grid(df, "search_interest", WEEKS - 8, WEEKS).mean(1))
    lift = geotest.read_dark_test(before.mean(1), during.mean(1), dark, interest if adjusted else None)
    saved = grid(df, "search_spend_planned", WEEKS, WEEKS + TEST_WEEKS)[dark].sum()
    out = geotest.signups_per_dollar(lift, during.sum(1), dark, saved)
    weeks = sorted(df.week.unique())
    return {k: float(v) for k, v in out.items()} | {
        "channel": "search", "spend": float(saved), "dark_regions": int(dark.sum()),
        "pct_lost": float(100 * -np.expm1(lift["log_effect"])),
        "pct_low": float(100 * -np.expm1(lift["high"])), "pct_high": float(100 * -np.expm1(lift["low"])),
        "start": weeks[WEEKS], "end": str((pd.Timestamp(weeks[-1]) + pd.Timedelta(days=6)).date())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="refit just these versions and keep the rest")
    only = ap.parse_args().only
    df = pd.read_csv(ROOT / "data" / "weekly.csv")
    history = df[df.week_number < WEEKS]
    recent = sorted(history.week.unique())[-RECENT:]
    test = read_test(df)
    res = HERE / "results"
    res.mkdir(exist_ok=True)
    (res / "test.json").write_text(json.dumps(test | {"unadjusted": read_test(df, adjusted=False)}, indent=2))

    plain = model.build_input(history, CHANNELS, TYPICAL_VALUE)
    with_interest = model.build_input(history, CHANNELS, TYPICAL_VALUE, ("promo", "search_interest"))
    per, se = test["signups_per_dollar"], test["se"]
    held = lambda x: model.held_at_test(CHANNELS, "search", x, TYPICAL_VALUE)
    # Three values with the same average and spread as the test's own uncertainty.
    versions = {
        "alone": (plain, None),
        "alone_with_interest": (with_interest, None),
        "test_as_belief": (plain, model.test_as_starting_belief(plain, test)),
        "held_mid": (plain, held(per)),
        "held_low": (plain, held(per - 1.22 * se)),
        "held_high": (plain, held(per + 1.22 * se)),
        "held_with_interest": (with_interest, held(per)),
    }
    draws, checks = {}, {}
    if only:
        draws = {k: v for k, v in np.load(res / "draws.npz").items() if k != "steps"}
        checks = json.loads((res / "convergence.json").read_text())
    for name, (data, prior) in versions.items():
        if only and name not in only:
            continue
        t = time.time()
        m = model.fit(data, prior)
        history_total = model.signups_caused(m) / WEEKS
        curve = np.stack([model.signups_caused(m, s, recent) for s in STEPS]) / RECENT
        keep = np.linspace(0, len(history_total) - 1, 500).astype(int)
        draws[f"{name}__history"] = history_total[keep].astype("float32")
        draws[f"{name}__curve"] = curve[:, keep].astype("float32")
        checks[name] = {"worst_rhat": model.worst_rhat(m), "seconds": round(time.time() - t)}
        print(name, checks[name], np.median(history_total, 0).round(), flush=True)
        np.savez_compressed(res / "draws.npz", steps=STEPS, **draws)
        (res / "convergence.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
