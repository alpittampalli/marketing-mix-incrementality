"""Turn response curves into a budget, one 5% slice of spending at a time."""

import numpy as np


def slice_returns(signups, value, spend, steps):
    """Dollars of first-year margin per ad dollar, for each slice between spending levels.

    signups is shaped (steps, draws, channels). The result is (steps - 1, draws, channels).
    """
    return np.diff(signups, axis=0) * value / (spend * np.diff(steps)[:, None, None])


def plan(returns, spend, steps, sure=0.8):
    """Move money only when the evidence is strong, and never spend more than today.

    Cut a channel slice by slice while at least `sure` of the draws say the slice loses
    money. Then raise channels, best return first, while at least `sure` of the draws say
    the slice pays for itself and there is money freed by the cuts.
    """
    now = int(np.argmin(np.abs(steps - 1)))
    pays = (returns > 1).mean(1)
    level = np.full(len(spend), now)
    for c in range(len(spend)):
        while level[c] > 0 and pays[level[c] - 1, c] <= 1 - sure:
            level[c] -= 1
    budget = spend.sum()
    cut = level < now
    while True:
        options = [(returns[level[c], :, c].mean(), c) for c in range(len(spend))
                   if not cut[c] and level[c] < len(steps) - 1 and pays[level[c], c] >= sure
                   and (spend * steps[level]).sum() + spend[c] * (steps[level[c] + 1] - steps[level[c]]) <= budget + 1]
        if not options:
            return steps[level]
        level[max(options)[1]] += 1
