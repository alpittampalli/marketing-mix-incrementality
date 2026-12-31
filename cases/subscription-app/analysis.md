# How the analysis works: three sources disagree, and a test settles it

This page is the reasoning behind [the memo](README.md). The data is simulated, so each channel's true effect is known. The analysis never sees it. It is used only for grading, and it appears as dashed lines in the chart.

![What each source credits to each channel](results/sources.png)

The company advertises in 40 regions. The history covers 104 weeks and averages 23,111 sign-ups a week.

## 1. The ad platforms claim more sign-ups than the company got

Together the four platforms claim 114% of all sign-ups. Each one counts everyone it touched. If someone sees a TV ad, looks up the app and clicks the search ad, search claims the sign-up, and TV gets nothing. So search claims 12,570 sign-ups a week and truly causes 1,773. TV claims 591 and truly causes 4,924.

## 2. The mix model fixes some of that, and falls into a trap of its own

I built the model with [Meridian](https://github.com/google/meridian), Google's open-source tool. It compares spending and sign-ups across regions and weeks, and allows for carryover, saturation and a baseline.

It gets social roughly right. But it credits search with **8,234 sign-ups a week, nearly five times the truth,** and shortchanges TV. Its 95% range for search, 7,333 to 9,371, isn't close to the right answer.

**The trap is that search spending follows demand.** When more people in Denver want the app, more of them search for it, so the company pays for more clicks and also gets more sign-ups. The model sees the two rise together and concludes that the ads did it.

The usual remedy is to add an index of how often people look up the brand. Here it lowers search only to 7,201, because the index tracks demand imperfectly.

## 3. A regional test measures search directly

I paired the 40 regions by size and turned search ads off in one of each pair, by coin flip, for eight weeks. Sign-ups fell **6.8%** in those regions (95% interval 4.4% to 9.3%). That is one lost sign-up for every $201 saved.

- **The region is the unit,** because regions were what got randomized.
- **The reading adjusts for local demand,** using the change in search interest, which switching off ads doesn't affect in this market. Without that adjustment, the estimate is 3.7% and its interval (−0.6% to 7.8%) can't rule out zero.
- **The test read its own eight weeks well.** It measured 6,851 lost sign-ups, and the truth was 7,151. But those weeks fell in the New Year peak, when the company spends more on search and each dollar does a little less. So the test runs somewhat below search's two-year average.

## 4. Telling the model about the test wasn't enough

Meridian can take a test result as its starting belief about a channel. I tried that first. **Search fell only from 8,234 to 7,118.** Two years of history from 40 regions outvoted eight weeks of testing.

More data normally should win. Here, though, the history is wrong in a way that more of it can't fix, while the test was randomized. So I held search at the test's answer and let the model estimate everything else. To carry the test's own uncertainty through, I fitted the model at a low, a middle and a high reading of the test and pooled the results.

| Sign-ups credited per week | Search | Social | TV | Email |
| --- | --- | --- | --- | --- |
| Ad platforms | 12,570 | 12,040 | 591 | 1,152 |
| Mix model alone | 8,234 | 3,609 | 3,265 | 430 |
| Test as a starting belief | 7,118 | 3,617 | 3,350 | 451 |
| **Search held at the test** | **1,495** | **3,502** | **5,033** | **611** |
| Truth | 1,773 | 4,195 | 4,924 | 569 |

**Fixing search also fixed TV.** Once the model stopped crediting search for sign-ups TV had created, TV rose to 5,033, within 2% of the truth, though nobody had tested TV.

**The brand-interest index now does harm.** With search held and the index added back, TV drops to 4,127. TV ads make people look up the brand, so the index soaks up credit that belongs to TV. I left it out.

**Social is still a little low.** The truth sits just above the top of its range (2,959 to 4,177). TV and social campaigns run in the same weeks, which makes them hard to separate.

## 5. A sign-up isn't worth the same from every channel

Six months of cancellations show that social subscribers leave at 20% a month, against 5% to 6% for the others. At an assumed $10 of margin a month, a subscriber from social is worth $47 in the first year. One from TV is worth $93.

## 6. The budget moves money only when the evidence is strong

The model prices each 5% slice of spending. A slice is cut if at least 80% of the scenarios say it loses money, and added if at least 80% say it pays. No channel moves more than 40%, and the total can't rise.

Email shows why the rule helps. Its next dollar returns about $0.82, but the range runs from $0.33 to $1.47. That isn't enough to act on, so email stays where it is.

![What each budget would truly gain or lose](results/gains.png)

Because the truth is known, each source's budget can be run for a quarter and scored:

| Budget built from | Search | Social | TV | Email | True gain in a quarter |
| --- | --- | --- | --- | --- | --- |
| Ad platforms | 0% | +40% | −40% | 0% | −$1.39M |
| Mix model alone | +40% | −40% | −20% | −35% | −$1.05M |
| Test as a starting belief | +40% | −40% | −20% | −30% | −$1.06M |
| Corrected, ignoring cancellations | −40% | −35% | +20% | −5% | +$1.94M |
| **Corrected** | **−40%** | **−40%** | **+40%** | **0%** | **+$2.09M** |
| Perfect knowledge, same rules | −40% | −40% | +40% | −40% | +$2.13M |

Almost all of the gain comes from correcting search. Counting cancellations adds about $0.15 million more.

## 7. Fresh markets tell the same story

One dataset can flatter a method by luck, so [`many_markets.py`](many_markets.py) repeats the case on new markets with new regions, campaigns and coin flips. Each fit takes minutes, so there are only a few. I ran six and count five. In the sixth, the corrected model never settled on an answer after three attempts, so I left it out.

| Across five fresh markets | Mix model alone | Search held at the test |
| --- | --- | --- |
| Search credit, as a multiple of the truth | 4.3× (4.1 to 4.5) | 0.8× (0.7 to 1.0) |
| TV credit, as a multiple of the truth | 0.6× (0.6 to 0.7) | 0.9× (0.8 to 1.1) |
| True gain from its budget in a quarter | −$1.2M (−$1.4M to −$1.1M) | **+$1.9M** (+$1.8M to +$2.0M) |

Following the ad platforms loses money in all five, by $1.3 million on average. Counting cancellations is worth more here than in the main case, about $0.4 million a quarter.

## What to know about the simulation

- **I designed the problem.** The channel effects, the link between demand and search, and the cancellation rates are set in [`simulate.py`](simulate.py). They don't describe a real company.
- **The simulation suits the model.** Sign-ups follow the same general pattern of carryover and saturation that Meridian assumes. Real markets are messier.
- **Holding search at the test assumes the test still applies.** A test from one winter says less about other seasons or spending levels, so it should be repeated.
- **The $10 monthly margin, the first-year horizon and the 40% limit are assumptions.** A longer horizon would make every channel look better, TV most of all.
- **All seven fits in the main case converged** (worst R-hat 1.08).
