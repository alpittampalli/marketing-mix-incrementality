# Memo: where should the next marketing dollar go?

*Simulated data and a fictional subscription app. [How the analysis works](analysis.md).*

**The question.** We spend about $848,000 a week on search, social, TV and email. How should we split next quarter's budget?

**The answer.** Put the next dollar into TV. Pay for it by cutting search and social, and keep the rest of the savings.

![Weekly spending now and proposed](results/budget.png)

## The ad platforms point the wrong way

Added up, the platforms claim 14% more sign-ups than we actually got. So we stopped search ads in 20 of our 40 regions for eight weeks, with the regions chosen by coin flip. Sign-ups there fell only 7%. Most people who had clicked a search ad signed up anyway.

We then used that result to correct our marketing mix model, which estimates what each channel really adds:

| | Cost per sign-up, says the platform | Cost per *extra* sign-up, corrected | What a subscriber is worth in a year | Return on the next dollar |
| --- | --- | --- | --- | --- |
| **Search** | $24 | $201 | $88 | $0.36 |
| **Social** | $21 | $71 | $47 | $0.41 |
| **TV** | $421 | $49 | $93 | **$1.32** |
| **Email** | $35 | $65 | $93 | $0.82 |

Social looks cheapest, but 20% of its subscribers cancel every month, against about 5% for the other channels. TV looks worst because its platform sees only the people who type in a code from the ad.

## Recommendation

1. **Raise TV 40%,** to $351,000 a week. Start in half the regions, chosen by coin flip, so the increase doubles as a test.
2. **Cut search and social 40% each.** We limited every move to 40% because we have little experience beyond that.
3. **Leave email alone.** Its estimate is too uncertain to act on.
4. **Bank the remaining $122,000 a week.** No channel has shown that it can use the money at a profit.

We expect this to add about **$1.9 million** (range $1.6 to $2.2 million) in first-year margin, after ad costs, for each quarter once it is fully in place.

## How sure we are

- **Sure: search and social are overfunded.** Every scenario we ran says their next dollar loses money.
- **Fairly sure: TV can take more.** This rests on the model, because we haven't tested TV directly.
- **That is why TV goes up in half the regions first.** If sign-ups there don't rise as expected, we stop.
- **Not counted:** anything a subscriber is worth after the first year.
