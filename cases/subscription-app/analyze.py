"""Compare what each source says, build a budget from each, and grade them all.

Run simulate.py and fit_models.py first (the fitted draws are already in results/).

Usage:
    python cases/subscription-app/analyze.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "src")]

from mmx.budget import plan, slice_returns  # noqa: E402
from mmx.charts import BLUE, GRID, INK, LIGHT, MUTED, finish, plt  # noqa: E402
from simulate import (CANCEL, CHANNELS, MONTHLY_MARGIN, SEED, WEEKS, simulate,  # noqa: E402
                      true_value, true_weekly_signups)

RECENT, QUARTER, TYPICAL_VALUE = 26, 13, 80.0
NAMES = {"search": "Search", "social": "Social", "tv": "TV", "email": "Email"}


def subscriber_values(cohorts):
    """First-year margin per subscriber from each source, from six months of cancellations."""
    out = {}
    for c, d in cohorts.sort_values("month").groupby("source"):
        at_risk = np.r_[d.tagged.iloc[0], d.still_active.to_numpy()[:-1]]
        monthly = 1 - d.still_active.sum() / at_risk.sum()
        out[c] = {"monthly_cancel_pct": 100 * monthly,
                  "first_year_value": MONTHLY_MARGIN * sum((1 - monthly) ** m for m in range(12))}
    return out


def recent_spend(df):
    d = df[(df.week_number >= WEEKS - RECENT) & (df.week_number < WEEKS)]
    return np.array([d[f"{c}_spend"].sum() / RECENT for c in CHANNELS])


def true_curve(truth, steps):
    return np.array([[true_weekly_signups(truth, c, s) for c in CHANNELS] for s in steps])[:, None, :]


def grade(multipliers, truth, spend):
    """What a budget would truly add next quarter, against leaving spending alone."""
    value = np.array([true_value(CANCEL[c]) for c in CHANNELS])
    now = np.array([true_weekly_signups(truth, c, 1.0) for c in CHANNELS])
    new = np.array([true_weekly_signups(truth, c, m) for c, m in zip(CHANNELS, multipliers)])
    margin = QUARTER * float((value * (new - now)).sum())
    extra_spend = QUARTER * float((spend * (np.array(multipliers) - 1)).sum())
    return {"change_in_signups": QUARTER * float((new - now).sum()), "change_in_margin": margin,
            "change_in_spend": extra_spend, "net_gain": margin - extra_spend}


def budgets(draws, steps, claims_per_week, spend, values, truth):
    typical = np.full(len(CHANNELS), TYPICAL_VALUE)
    # A platform dashboard shows one average, so its reader assumes the next dollar does as well as the last.
    platform_curve = (steps[:, None] * claims_per_week)[:, None, :]
    perfect_value = np.array([true_value(CANCEL[c]) for c in CHANNELS])
    sources = {
        "platforms": (platform_curve, typical),
        "model_alone": (draws["alone"], values),
        "test_as_belief": (draws["test_as_belief"], values),
        "corrected_ignoring_cancellations": (draws["corrected"], typical),
        "corrected": (draws["corrected"], values),
        "perfect_knowledge": (true_curve(truth, steps), perfect_value),
    }
    out = {}
    for name, (curve, v) in sources.items():
        if curve is None:
            continue
        m = plan(slice_returns(curve, v, spend, steps), spend, steps)
        out[name] = {"multipliers": dict(zip(CHANNELS, m.tolist())),
                     "weekly_spend": dict(zip(CHANNELS, (spend * m).tolist()))} | grade(m, truth, spend)
    return out


def summarize(x):
    return {c: {"mid": float(np.median(x[:, i])), "low": float(np.quantile(x[:, i], 0.025)),
                "high": float(np.quantile(x[:, i], 0.975))} for i, c in enumerate(CHANNELS)}


def chart_sources(r, path):
    """One panel per channel: weekly sign-ups credited by each source, against the truth."""
    rows = [("Ad platforms", "platforms"), ("Mix model alone", "alone"),
            ("Test as a starting belief", "test_as_belief"), ("Search held at the test", "corrected")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    for ax, c in zip(axes, CHANNELS):
        true = r["true_weekly_signups"][c] / 1000
        ax.axvline(true, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=1)
        top = true
        for i, (_, key) in enumerate(rows):
            e = r["weekly_signups"][key][c]
            lo, mid, hi = e.get("low", e["mid"]) / 1000, e["mid"] / 1000, e.get("high", e["mid"]) / 1000
            ax.plot([lo, hi], [i, i], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(mid, i, "o", ms=8, color=BLUE, mec="white", mew=1.5, zorder=3)
            top = max(top, hi)
        ax.set_title(NAMES[c], loc="left", fontsize=11)
        ax.set_xlim(0, top * 1.12)
        ax.set_ylim(3.5, -0.6)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}k" if v else "0")
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(4), [n for n, _ in rows], color=INK)
    fig.supxlabel("Sign-ups credited per week. Dashed line: the truth. Bars: 95% ranges.", fontsize=9.5, color=MUTED)
    fig.tight_layout(w_pad=1.5)
    finish(fig, path)


def chart_budget(r, path):
    """The memo's chart: weekly spending now and proposed."""
    now, new = r["weekly_spend_now"], r["budgets"]["corrected"]["weekly_spend"]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for i, c in enumerate(CHANNELS):
        ax.barh(i - 0.19, now[c] / 1000, height=0.34, color=LIGHT, label="Now" if i == 0 else None)
        ax.barh(i + 0.19, new[c] / 1000, height=0.34, color=BLUE, label="Proposed" if i == 0 else None)
        change = new[c] / now[c] - 1
        note = "no change" if abs(change) < 0.01 else f"{change:+.0%}".replace("-", "−")
        ax.text(new[c] / 1000 + 5, i + 0.19, f"${new[c] / 1000:.0f}k  ({note})", va="center", fontsize=9.5)
        ax.text(now[c] / 1000 + 5, i - 0.19, f"${now[c] / 1000:.0f}k", va="center", fontsize=9.5, color=MUTED)
    ax.set_yticks(range(4), [NAMES[c] for c in CHANNELS], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(now.values()), max(new.values())) / 1000 * 1.25)
    ax.xaxis.set_major_formatter(lambda v, _: f"${v:.0f}k" if v else "$0")
    ax.set_xlabel("Spending per week")
    ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    finish(fig, path)


def chart_gains(r, path):
    rows = [("Follow the ad platforms", "platforms"), ("Follow the mix model alone", "model_alone"),
            ("Use the test as a starting belief", "test_as_belief"),
            ("Hold search at the test", "corrected"), ("Perfect knowledge", "perfect_knowledge")]
    x = [r["budgets"][k]["net_gain"] / 1e6 for _, k in rows]
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    ax.barh(range(len(rows)), x, height=0.55, color=[BLUE] * 4 + [LIGHT])
    pad = 0.02 * (max(x) - min(0, min(x)))
    for i, v in enumerate(x):
        ax.text(v + (pad if v >= 0 else -pad), i, f"{'+' if v >= 0 else '−'}${abs(v):.2f}M", va="center",
                ha="left" if v >= 0 else "right", fontsize=9.5)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_yticks(range(len(rows)), [n for n, _ in rows], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(min(0, min(x)) - 11 * pad, max(x) + 11 * pad)
    ax.xaxis.set_major_formatter(lambda v, _: f"{'−' if v < 0 else ''}${abs(v):g}M" if v else "$0")
    ax.set_xlabel("True change in first-year margin, after ad costs, from one quarter of each budget")
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    finish(fig, path)


def main():
    data, res = ROOT / "data", HERE / "results"
    df = pd.read_csv(data / "weekly.csv")
    claims = json.loads((data / "platform_claims.json").read_text())
    values_table = subscriber_values(pd.read_csv(data / "cancellations.csv"))
    values = np.array([values_table[c]["first_year_value"] for c in CHANNELS])
    saved = np.load(res / "draws.npz")
    steps = saved["steps"].astype(float)
    *_, truth = simulate(SEED)  # used only for grading

    pooled = lambda kind, axis: np.concatenate([saved[f"held_{v}__{kind}"] for v in ("low", "mid", "high")], axis=axis)
    history = {k: saved[f"{k}__history"] for k in ("alone", "alone_with_interest", "test_as_belief", "held_with_interest")}
    history["corrected"] = pooled("history", 0)
    curves = {k: saved[f"{k}__curve"].astype(float) for k in ("alone", "test_as_belief")} | {"corrected": pooled("curve", 1).astype(float)}

    past = df[df.week_number < WEEKS]
    spend = recent_spend(df)
    per_week = np.array([claims[c] / WEEKS for c in CHANNELS])
    now = int(np.argmin(np.abs(steps - 1)))
    returns = slice_returns(curves["corrected"], values, spend, steps)
    r = {
        "signups_per_week": past.signups.sum() / WEEKS,
        "claims_total_share_of_signups": sum(claims.values()) / past.signups.sum(),
        "test": json.loads((res / "test.json").read_text()),
        "true_signups_lost_in_test": truth["lost_in_test"],
        "convergence": json.loads((res / "convergence.json").read_text()),
        "true_weekly_signups": {c: truth["caused"][c] / WEEKS for c in CHANNELS},
        "weekly_signups": {"platforms": {c: {"mid": claims[c] / WEEKS} for c in CHANNELS}}
                          | {k: summarize(v) for k, v in history.items()},
        "subscriber_values": values_table,
        "true_first_year_value": {c: true_value(CANCEL[c]) for c in CHANNELS},
        "weekly_spend_now": dict(zip(CHANNELS, spend.tolist())),
        "average_cost_per_signup": {
            "platforms": {c: past[f"{c}_spend"].sum() / claims[c] for c in CHANNELS},
            "corrected": {c: past[f"{c}_spend"].sum() / WEEKS / float(np.median(history["corrected"][:, i])) for i, c in enumerate(CHANNELS)},
            "truth": {c: truth["spend"][c] / truth["caused"][c] for c in CHANNELS}},
        "next_dollar": {c: {"return_mid": float(np.median(returns[now, :, i])), "low": float(np.quantile(returns[now, :, i], 0.025)),
                            "high": float(np.quantile(returns[now, :, i], 0.975)), "chance_it_pays": float((returns[now, :, i] > 1).mean())}
                        for i, c in enumerate(CHANNELS)},
        "true_next_dollar": dict(zip(CHANNELS, slice_returns(true_curve(truth, steps), np.array([true_value(CANCEL[c]) for c in CHANNELS]), spend, steps)[now, 0].tolist())),
        "budgets": budgets(curves, steps, per_week, spend, values, truth),
    }
    # What the memo can promise: the corrected model's own forecast for its budget, with a range.
    level = [int(np.argmin(np.abs(steps - r["budgets"]["corrected"]["multipliers"][c]))) for c in CHANNELS]
    gained = sum(values[i] * (curves["corrected"][level[i], :, i] - curves["corrected"][now, :, i]) for i in range(len(CHANNELS)))
    forecast = QUARTER * (gained - (spend * (steps[level] - 1)).sum())
    r["forecast_net_gain"] = {"mid": float(np.median(forecast)), "low": float(np.quantile(forecast, 0.025)),
                              "high": float(np.quantile(forecast, 0.975))}
    (res / "metrics.json").write_text(json.dumps(r, indent=2, default=float))
    chart_sources(r, res / "sources.png")
    chart_budget(r, res / "budget.png")
    chart_gains(r, res / "gains.png")
    print(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    main()
