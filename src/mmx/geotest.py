"""Read a regional on/off test. The region is the unit, because regions were what got randomized."""

import numpy as np
from scipy import stats


def read_dark_test(before, during, dark, adjust=None):
    """Percent of sign-ups lost where a channel was turned off, on the log scale.

    before, during: average weekly sign-ups per region in the two periods.
    adjust: an optional region-level change that the test can't have caused, such as
    a shift in local demand. Accounting for it removes noise, not bias.
    """
    y = np.log(during / before)
    cols = [np.ones(len(y)), dark.astype(float)]
    if adjust is not None:
        cols.append(adjust - adjust.mean())
    X = np.column_stack(cols)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ b
    dof = len(y) - X.shape[1]
    inv = np.linalg.inv(X.T @ X)
    # Robust errors (HC3): regions may differ in how noisy they are.
    lev = np.einsum("ij,jk,ik->i", X, inv, X)
    meat = X.T @ (X * ((resid / (1 - lev)) ** 2)[:, None])
    se = np.sqrt((inv @ meat @ inv)[1, 1])
    t = stats.t.ppf(0.975, dof)
    return {"log_effect": b[1], "se": se, "low": b[1] - t * se, "high": b[1] + t * se}


def signups_per_dollar(test, during, dark, spend_saved):
    """Turn the loss into sign-ups per dollar of the spending that was switched off."""
    lost = lambda b: during[dark].sum() * np.expm1(-b)
    est = lost(test["log_effect"])
    return {"signups_lost": est, "low": lost(test["high"]), "high": lost(test["low"]),
            "signups_per_dollar": est / spend_saved,
            "se": during[dark].sum() * np.exp(-test["log_effect"]) * test["se"] / spend_saved}
