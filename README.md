# Marketing mix and incrementality: which ads cause sales, and which just take credit?

A company's marketing numbers rarely agree. Ad platforms claim every sale they touched. A marketing mix model gives a different answer. A test gives a third. This project turns that conflict into a budget.

The mistake it prevents is **giving ads credit for sales you would have made anyway.**

| Case | Question | What goes wrong | Methods |
| --- | --- | --- | --- |
| [Subscription app](cases/subscription-app/) | Where should the next marketing dollar go? | The platforms and the mix model both overrate search | Marketing mix model ([Google's Meridian](https://github.com/google/meridian)), randomized regional test, customer value |

## Two of the three sources would have lost money

![What each budget would truly gain or lose](cases/subscription-app/results/gains.png)

The data is simulated, so each budget can be run against the truth. Following the ad platforms loses $1.4 million in a quarter. Following the mix model alone loses $1.1 million. Correcting the model with one regional test gains $2.1 million, nearly all that was possible under the same rules.

The [memo](cases/subscription-app/) gives the recommendation. The [analysis page](cases/subscription-app/analysis.md) shows how the sources were reconciled, including why handing the test result to the model wasn't enough.

## The methods in plain words

- **Marketing mix model:** estimates each channel's effect from how spending and sales moved together across regions and weeks. It allows for ads that keep working after they run (*adstock*), extra spending that brings less and less (*saturation*), and sales that would happen with no ads (the *baseline*).
- **Regional test:** turns a channel off in regions chosen at random and measures what is lost. That loss is the channel's *incrementality*.
- **Calibration:** uses the test to correct the model.
- **Customer value:** counts what a new subscriber is worth, not only that they signed up.

## Reproduce

Tested on Python 3.13. The model fits are the slow part, so their results are saved in the repo.

```bash
pip install -r requirements.txt
python cases/subscription-app/simulate.py       # writes data/
python cases/subscription-app/analyze.py        # estimates, budgets and charts, a few seconds
python -m pytest

python cases/subscription-app/fit_models.py     # optional: refit all seven models, about an hour on 2 cores
python cases/subscription-app/many_markets.py   # optional: 6 fresh markets, a few hours more
```

Refitting on another machine can move the estimates slightly, because the model draws random samples.

## Layout

```
src/mmx/
  model.py               a thin wrapper around Meridian
  geotest.py             reads the regional test, with the region as the unit
  budget.py              turns response curves into a budget
  charts.py              chart styling
cases/subscription-app/
  README.md              the memo
  analysis.md            how the answer was reached and tested
  simulate.py            the market, with each channel's true effect known
  fit_models.py          every model fit (slow)
  analyze.py             every number and chart (fast)
  many_markets.py        the same case on fresh simulated markets
  results/               the numbers, charts and saved draws
tests/                   checks on the test reader, the budget rule and the simulator
```

Further reading: Jin, Y. et al. (2017), "Bayesian methods for media mix modeling with carryover and shape effects," Google; Meridian's guide to [ROI priors and calibration](https://developers.google.com/meridian/docs/advanced-modeling/roi-priors-and-calibration).

Code: MIT License.
