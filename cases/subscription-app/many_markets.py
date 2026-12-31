"""Repeat the case on fresh simulated markets, to check it isn't one lucky dataset.

Each market gets its own regions, demand, campaigns and coin flips. The model is
fitted twice, alone and with search held at that market's own test. Each fit
takes minutes, so the number of markets is small. Results are saved as they arrive, and a rerun picks up where
it stopped.

Usage:
    python cases/subscription-app/many_markets.py --markets 6
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]

from analyze import RECENT, budgets, recent_spend, subscriber_values  # noqa: E402
from fit_models import STEPS, TYPICAL_VALUE, read_test  # noqa: E402
from mmx import model  # noqa: E402
from simulate import CHANNELS, WEEKS, simulate  # noqa: E402

SETTLED = 1.2  # the level at which Meridian itself starts to warn
RESULTS = HERE / "results" / "many_markets.csv"


def settled_fit(data, prior):
    """Fit, and start again with more chains and a longer warm-up if the chains disagree."""
    m = model.fit(data, prior, chains=2, adapt=700, burn=300, keep=400)
    for attempt in (2, 3):
        if model.worst_rhat(m) <= SETTLED:
            break
        m = model.fit(data, prior, chains=4, adapt=1000, burn=500, keep=400, seed=attempt)
    return m


def one_market(seed):
    df, claims, cohorts, truth = simulate(seed)
    history = df[df.week_number < WEEKS]
    recent = sorted(history.week.unique())[-RECENT:]
    test = read_test(df)
    data = model.build_input(history, CHANNELS, TYPICAL_VALUE)
    true = {c: truth["caused"][c] / WEEKS for c in CHANNELS}
    row = {"seed": seed, **{f"true_{c}": v for c, v in true.items()},
           "test_search": test["signups_per_dollar"] * truth["spend"]["search"] / WEEKS}
    curves = {"test_as_belief": None}
    for name, prior in (("alone", None), ("corrected", model.held_at_test(CHANNELS, "search", test["signups_per_dollar"], TYPICAL_VALUE))):
        m = settled_fit(data, prior)
        curves[name] = np.stack([model.signups_caused(m, s, recent) for s in STEPS]) / RECENT
        mid = np.median(model.signups_caused(m), 0) / WEEKS
        row |= {f"{name}_{c}": v for c, v in zip(CHANNELS, mid)} | {f"{name}_rhat": model.worst_rhat(m)}
    values = subscriber_values(cohorts)
    plans = budgets(curves, STEPS, np.array([claims[c] / WEEKS for c in CHANNELS]), recent_spend(df),
                    np.array([values[c]["first_year_value"] for c in CHANNELS]), truth)
    return row | {f"gain_{k}": v["net_gain"] for k, v in plans.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", type=int, default=6)
    args = ap.parse_args()
    done = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame(columns=["seed", "alone_rhat", "corrected_rhat"])
    for seed in range(1000, 1000 + args.markets):  # none of these is the case study's seed
        if seed not in set(done.seed):
            done = pd.concat([done, pd.DataFrame([one_market(seed)])], ignore_index=True)
            done.to_csv(RESULTS, index=False)
            print(f"finished market {seed}", flush=True)
    # A market counts only if both of its fits settled. The rest stay in the CSV, in plain sight.
    settled = done[["alone_rhat", "corrected_rhat"]].astype(float).max(axis=1) <= SETTLED
    summary = {"markets_run": len(done), "never_settled": done.seed[~settled].tolist()}
    done = done[settled]
    summary |= {"markets_counted": len(done), "worst_rhat": done[["alone_rhat", "corrected_rhat"]].max().max()}
    for name in ("alone", "corrected"):
        for c in CHANNELS:
            ratio = done[f"{name}_{c}"] / done[f"true_{c}"]
            summary[f"{name}_{c}_as_multiple_of_truth"] = {"average": ratio.mean(), "lowest": ratio.min(), "highest": ratio.max()}
    for k in [c for c in done if c.startswith("gain_")]:
        summary[k] = {"average": done[k].mean(), "lowest": done[k].min(), "highest": done[k].max(), "markets_with_a_gain": int((done[k] > 0).sum())}
    (HERE / "results" / "many_markets.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
