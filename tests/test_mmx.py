"""Fast checks on the test reader, the budget rule and the simulator. No model fitting."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "cases" / "subscription-app")]

from mmx.budget import plan, slice_returns  # noqa: E402
from mmx.geotest import read_dark_test  # noqa: E402
from simulate import CHANNELS, WEEKS, simulate  # noqa: E402

STEPS = np.round(np.arange(0.6, 1.401, 0.05), 2)


def test_dark_test_recovers_a_known_loss():
    rng = np.random.default_rng(0)
    before = rng.lognormal(6, 0.5, 200)
    dark = np.arange(200) % 2 == 0
    drift = rng.normal(0, 0.1, 200)
    during = before * np.exp(drift + rng.normal(0, 0.02, 200) - 0.08 * dark)
    plain, adjusted = read_dark_test(before, during, dark), read_dark_test(before, during, dark, drift)
    assert abs(adjusted["log_effect"] + 0.08) < 0.01
    assert adjusted["se"] < plain["se"]


def curve(per_dollar, spend):
    """Straight-line sign-ups: every dollar brings the same number."""
    return (STEPS[:, None] * spend * per_dollar)[:, None, :]


def test_budget_cuts_losers_and_raises_winners_within_todays_total():
    spend = np.array([100.0, 100.0])
    m = plan(slice_returns(curve(np.array([0.5, 2.0]), spend), 1.0, spend, STEPS), spend, STEPS)
    assert np.allclose(m, [0.6, 1.4]) and (m * spend).sum() <= spend.sum() + 1


def test_budget_leaves_uncertain_channels_alone():
    spend = np.array([100.0])
    draws = np.concatenate([curve(np.array([x]), spend) for x in (0.5, 1.5)], axis=1)
    assert np.allclose(plan(slice_returns(draws, 1.0, spend, STEPS), spend, STEPS), [1.0])


def test_simulated_market_has_the_built_in_traps():
    df, claims, _, truth = simulate(3)
    past = df[df.week_number < WEEKS]
    assert sum(claims.values()) > past.signups.sum()  # platforms claim more than everything
    assert claims["search"] > 3 * truth["caused"]["search"] and claims["tv"] < truth["caused"]["tv"]
    test = df[df.search_off]
    assert (test.search_spend == 0).all() and test.region.nunique() == 20
    assert set(CHANNELS) == {"search", "social", "tv", "email"}
