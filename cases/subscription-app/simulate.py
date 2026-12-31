"""Simulate a subscription app that advertises on search, social, TV and email.

The market is 40 regions over 104 weeks, followed by an 8-week test in which
search ads go dark in half the regions, chosen at random. Each channel's true
effect is set here, so every measurement can be graded.

Four features make the measurement hard, and all four are common in practice:

1. Search spending follows demand. When more people want the app, more of them
   search for it, and the company pays for those clicks.
2. TV makes people search, so search platforms claim sign-ups TV created.
3. TV and social campaigns run in the same weeks.
4. Subscribers from social cancel much faster than the rest.

Usage:
    python cases/subscription-app/simulate.py --seed 5
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ["search", "social", "tv", "email"]
REGIONS, WEEKS, TEST_WEEKS = 40, 104, 8
START = pd.Timestamp("2024-12-30")
SEED = 5  # the case study
MONTHLY_MARGIN = 10.0  # what one active subscriber is worth per month, in dollars

# Truth, stated at the average spending level.
WEEKLY_SPEND = {"search": 300_000, "social": 250_000, "tv": 250_000, "email": 40_000}
WEEKLY_EFFECT = {"search": 1_800, "social": 4_500, "tv": 5_000, "email": 550}  # sign-ups the ads truly cause
HALF_POINT = {"search": 0.5, "social": 1.5, "tv": 3.0, "email": 1.0}  # lower means it saturates sooner
CARRYOVER = {"search": 0.1, "social": 0.3, "tv": 0.6, "email": 0.2}   # share of an ad's effect that lasts to the next week
CANCEL = {"search": 0.06, "social": 0.20, "tv": 0.05, "email": 0.05}  # share who cancel each month
WEEKLY_BASELINE = 10_500  # sign-ups that would happen with no ads at all


def adstock(x, keep, lags=8):
    """Spread each week's spending over the following weeks. Weights sum to one."""
    w = keep ** np.arange(lags + 1)
    w = w / w.sum()
    return sum(w[k] * np.pad(x, ((0, 0), (k, 0)), mode="edge")[:, : x.shape[1]] for k in range(lags + 1))


def effect(channel, relative_spend, pop_share, region_strength):
    """True weekly sign-ups caused in each region. relative_spend is 1.0 at average spending."""
    k = HALF_POINT[channel]
    carried = adstock(relative_spend, CARRYOVER[channel])
    return WEEKLY_EFFECT[channel] * pop_share[:, None] * region_strength[:, None] * (1 + k) * carried / (carried + k)


def ar1(rng, shape, keep, sd):
    x = np.zeros(shape)
    x[:, 0] = rng.normal(0, sd, shape[0])
    for t in range(1, shape[1]):
        x[:, t] = keep * x[:, t - 1] + rng.normal(0, sd * np.sqrt(1 - keep**2), shape[0])
    return x


def simulate(seed):
    """Return the observed weekly data and everything needed to grade against the truth."""
    rng = np.random.default_rng(seed)
    n_t = WEEKS + TEST_WEEKS
    t = np.arange(n_t)
    pop = np.round(rng.lognormal(np.log(6e6), 0.6, REGIONS))
    share = pop / pop.sum()
    strength = {c: rng.lognormal(0, 0.15, REGIONS) for c in CHANNELS}

    season = 0.10 * np.cos(2 * np.pi * (t - 2) / 52) + 0.0012 * t       # a New Year peak and slow growth
    local_demand = ar1(rng, (REGIONS, n_t), 0.92, 0.10)                 # interest in the app, region by region
    promo = np.zeros(n_t)
    for s in range(6, n_t, 13):
        promo[s : s + 2] = 1

    # TV runs in bursts, and social is planned around it.
    burst = np.tile(np.r_[np.full(5, 1.45), np.full(4, 0.45)], n_t // 9 + 1)[:n_t]
    rel = {
        "tv": burst * np.exp(ar1(rng, (REGIONS, n_t), 0.5, 0.25)),
        "social": burst**0.6 * np.exp(rng.normal(0, 0.12, n_t)) * np.exp(ar1(rng, (REGIONS, n_t), 0.5, 0.25)),
        "email": (0.8 + 0.6 * promo) * np.exp(rng.normal(0, 0.25, (REGIONS, n_t))),
    }
    tv_buzz = adstock(rel["tv"], 0.4)
    rel["search"] = np.exp(2.0 * local_demand + 0.8 * season + rng.normal(0, 0.12, (REGIONS, n_t))) * (0.75 + 0.25 * tv_buzz)
    rel = {c: rel[c] / rel[c][:, :WEEKS].mean() for c in CHANNELS}

    # The test: regions are paired by size, and a coin flip in each pair turns search off in one.
    order = np.argsort(-pop)
    dark = np.zeros(REGIONS, bool)
    for a, b in order.reshape(-1, 2):
        dark[a if rng.random() < 0.5 else b] = True
    planned_search = rel["search"].copy()
    rel["search"][np.ix_(dark, t >= WEEKS)] = 0

    base = WEEKLY_BASELINE * share[:, None] * np.exp(season + local_demand + 0.12 * promo)
    caused = {c: effect(c, rel[c], share, strength[c]) for c in CHANNELS}
    signups = rng.poisson(base + sum(caused.values()) * np.exp(rng.normal(0, 0.03, (REGIONS, n_t))))

    dates = [(START + pd.Timedelta(weeks=int(w))).date().isoformat() for w in t]
    r, w = np.meshgrid(np.arange(REGIONS), t, indexing="ij")
    df = pd.DataFrame({
        "region": [f"R{i + 1:02d}" for i in r.ravel()], "week": [dates[i] for i in w.ravel()],
        "week_number": w.ravel(), "population": pop[r.ravel()], "promo": promo[w.ravel()],
        "search_off": (dark[:, None] & (t >= WEEKS)).ravel(),
        # An index of how often people look up the app's name. It moves with demand, noisily.
        "search_interest": np.exp(local_demand + season + 0.15 * (tv_buzz - 1) + rng.normal(0, 0.08, (REGIONS, n_t))).ravel(),
    })
    spend = {c: WEEKLY_SPEND[c] * share[:, None] * rel[c] for c in CHANNELS}
    for c in CHANNELS:
        df[f"{c}_spend"] = spend[c].ravel().round(2)
    df["search_spend_planned"] = (WEEKLY_SPEND["search"] * share[:, None] * planned_search).ravel().round(2)
    df["signups"] = signups.ravel()

    # What each platform claims: what it caused, plus sign-ups it merely touched.
    past = slice(0, WEEKS)
    total = lambda x: x[:, past].sum()
    everyone = {"base": total(base), **{c: total(caused[c]) for c in CHANNELS}}
    claims = {
        "search": everyone["search"] + 0.60 * everyone["base"] + 0.60 * everyone["tv"] + 0.20 * everyone["social"],
        "social": everyone["social"] + 0.50 * everyone["base"] + 0.30 * everyone["tv"] + 0.30 * everyone["search"],
        "tv": 0.12 * everyone["tv"],  # only people who type in the code from the ad
        "email": everyone["email"] + 0.05 * everyone["base"],
    }

    # Six months of cancellations among subscribers each source could tag.
    cohorts = []
    for c in CHANNELS:
        left = tagged = 4_000
        for month in range(1, 7):
            left = rng.binomial(left, 1 - CANCEL[c])
            cohorts.append({"source": c, "month": month, "tagged": tagged, "still_active": left})

    # What switching search off truly cost in the test regions, for grading the test itself.
    planned = effect("search", planned_search, share, strength["search"])
    truth = {
        "lost_in_test": (planned - caused["search"])[dark][:, WEEKS:].sum(),
        "share": share, "strength": strength, "relative_spend": rel, "pop": pop,
        "caused": {c: everyone[c] for c in CHANNELS}, "baseline": everyone["base"],
        "spend": {c: total(spend[c]) for c in CHANNELS},
    }
    return df, {c: float(round(v)) for c, v in claims.items()}, pd.DataFrame(cohorts), truth


def true_value(cancel):
    """First-year margin from one new subscriber."""
    return MONTHLY_MARGIN * sum((1 - cancel) ** m for m in range(12))


def true_weekly_signups(truth, channel, multiplier, window=26):
    """Sign-ups the channel would truly cause per week if its recent spending were scaled."""
    recent = slice(WEEKS - window, WEEKS)
    rel = truth["relative_spend"][channel][:, :WEEKS] * multiplier
    return effect(channel, rel, truth["share"], truth["strength"][channel])[:, recent].sum(0).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    df, claims, cohorts, truth = simulate(args.seed)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    df.to_csv(out / "weekly.csv", index=False)
    cohorts.to_csv(out / "cancellations.csv", index=False)
    (out / "platform_claims.json").write_text(json.dumps(claims, indent=2))
    print(f"wrote {len(df):,} region-weeks to {out}/")


if __name__ == "__main__":
    main()
