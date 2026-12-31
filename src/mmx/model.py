"""A thin wrapper around Google's Meridian, the open-source marketing mix model.

Meridian estimates how many sign-ups each channel caused, using how spending and
sign-ups moved together across regions and weeks. It allows for three things a
plain regression misses: ads keep working after they run (adstock), extra
spending brings less and less (saturation), and sign-ups would happen without
ads (the baseline).
"""

import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
from meridian import backend  # noqa: E402
from meridian.analysis import analyzer  # noqa: E402
from meridian.data import data_frame_input_data_builder as builder  # noqa: E402
from meridian.model import model, prior_distribution, spec  # noqa: E402
from meridian.model.calibration import prior_builder  # noqa: E402


def build_input(df, channels, value_per_signup, controls=("promo",)):
    d = df.rename(columns={"region": "geo", "week": "time"}).copy()
    d["value"] = float(value_per_signup)
    spend = [f"{c}_spend" for c in channels]
    return (
        builder.DataFrameInputDataBuilder(
            kpi_type="non_revenue", default_kpi_column="signups", default_revenue_per_kpi_column="value")
        .with_kpi(d).with_revenue_per_kpi(d).with_population(d)
        .with_controls(d, control_cols=list(controls))
        .with_media(d, media_cols=spend, media_spend_cols=spend, media_channels=list(channels))
        .build()
    )


def test_as_starting_belief(data, test):
    """Meridian's own route: the test shapes the prior, and the history can still overrule it."""
    calibrated = prior_builder.CalibrationBuilder(data).with_incrementality_experiment_result(
        test["channel"], point_estimates=test["signups_per_dollar"], standard_errors=test["se"],
        experiment_kpi_types="non_revenue", experiment_total_spends=test["spend"],
        experiment_start_dates=test["start"], experiment_end_dates=test["end"]).build()
    return prior_distribution.PriorDistribution(roi_m=calibrated.roi_m)


def held_at_test(channels, channel, signups_per_dollar, value_per_signup):
    """Fix one channel at the test's answer. The others keep Meridian's default prior.

    The spread has to be tiny. At 0.02 (a 2% tolerance), two years of history still
    dragged search 17% above the test, so the channel wasn't really held.
    """
    center = [np.log(signups_per_dollar * value_per_signup) if c == channel else 0.2 for c in channels]
    spread = [0.001 if c == channel else 0.9 for c in channels]
    return prior_distribution.PriorDistribution(roi_m=backend.tfd.LogNormal(np.array(center), np.array(spread)))


def fit(data, prior=None, knots=16, chains=4, adapt=700, burn=300, keep=500, seed=1):
    prior = prior or prior_distribution.PriorDistribution()
    m = model.Meridian(input_data=data, model_spec=spec.ModelSpec(prior=prior, knots=knots))
    m.sample_posterior(n_chains=chains, n_adapt=adapt, n_burnin=burn, n_keep=keep, seed=seed)
    return m


def signups_caused(m, multiplier=1.0, weeks=None):
    """Draws of total sign-ups caused by each channel, shaped (draws, channels)."""
    x = analyzer.Analyzer(m).incremental_outcome(
        use_kpi=True, scaling_factor1=float(multiplier), selected_times=weeks, include_non_paid_channels=False)
    x = np.asarray(x)
    return x.reshape(-1, x.shape[-1])


def worst_rhat(m):
    """Convergence check: values near 1 mean the chains agree. Above 1.1 is a warning."""
    return float(max(np.nanmax(np.asarray(v)) for v in analyzer.Analyzer(m).get_rhat().values() if np.size(v)))
