# experiment-analysis-toolkit

[![CI](https://github.com/minhazda/experiment-analysis-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/minhazda/experiment-analysis-toolkit/actions/workflows/ci.yml)

A typed, property-tested Python toolkit for the four questions every A/B
experiment forces you to answer:

| Question | Module | Method |
|---|---|---|
| How big must the experiment be? | `exptools.power` | two-sample normal-approximation sample size |
| Can pre-experiment data shrink it? | `exptools.cuped` | CUPED (Deng et al., 2013) |
| Can I stop early without p-hacking? | `exptools.sequential` | mixture SPRT — always-valid p-values (Johari et al., 2017) |
| What do I report? | `exptools.analysis` | Welch t / two-proportion z with CIs |

## Why the tests are the point

Statistical code fails silently — it returns a number either way. So the suite
tests *statistical* properties, not just code paths:

- **Type-I error under continuous peeking**: 400 simulated null experiments,
  20 interim looks each — the sequential test's family-wise false-positive
  rate must stay ≤ α. (A naive t-test peeked like this triples its error rate.)
- **CI coverage**: 95% intervals must cover the true effect ~95% of the time
  over 400 simulations.
- **CUPED safety**: property-based tests (hypothesis) assert variance never
  increases for any correlation, and the treatment effect is never distorted.
- **Textbook anchors**: known closed-form sample sizes reproduced.

## Worked case study

`python scripts/case_study.py` — a simulated 60-store rollout of a new demand
forecasting model ("does it reduce stockouts?"), with known ground truth
(−0.8 stockouts/store-week). Output on the default seed:

```
per-arm store-weeks for 80% power: 221
CUPED variance reduction: 61.7% (theta=0.890)
sequential: keep collecting at 25/50/75% -> STOP at 100% (p=0.0011)
naive:  effect=-0.941  CI=[-1.460, -0.422]
CUPED:  effect=-0.697  CI=[-1.016, -0.378]   <- 39% tighter, truth = -0.800
```

Both intervals cover the truth; CUPED gets you the same answer with a 39%
tighter interval — or equivalently, a materially shorter experiment.

## Use

```bash
pip install -r requirements.txt && pip install -e .
```

```python
from exptools import sample_size_means, cuped_adjust, msprt_normal, analyze_means

n = sample_size_means(effect=0.5, std=3.0)          # plan
adj = cuped_adjust(metric, pre_period_metric)        # shrink variance
look = msprt_normal(m_t, m_c, var, n, alpha=0.05)    # peek safely
final = analyze_means(treatment, control)            # report
```

Pairs with [retail-demand-platform](https://github.com/minhazda/retail-demand-platform):
that repo ships the model; this one measures whether shipping it helped.
