# Geometric Brownian Motion: Monte Carlo Forecasting and Model Validation

**Question:** GBM is the textbook model for stock prices. Are its *probability forecasts* (price ranges, Value-at-Risk, drawdown probabilities) calibrated on real data? Where do they fail, and which fixes actually work?

GBM implies that log returns are i.i.d. normal. That means the model makes no prediction about the *direction* of the price. What it does forecast is the *distribution* of future prices, and that forecast can be tested out of sample. This project builds the model from scratch, calibrates it to 13 assets, and puts it through a rolling backtest of about 60,000 forecasts against four alternatives.

## Headline findings

1. **GBM's volatility estimate is solid, but its drift is close to unknowable.** With 22 years of SPY data, σ = 18.9% ± 0.2% while μ = 11.8% with a 95% CI of [3.8%, 19.7%]. The standard error of μ is σ/√T: it shrinks only with more *calendar time*, not with more frequent sampling.
2. **Returns are not normal.** Every asset has 16–53 days beyond 4σ, where a normal distribution expects 0.3. Excess kurtosis runs from 3.5 to 18.
3. **Volatility clusters.** Returns are nearly uncorrelated, but *squared* returns are strongly autocorrelated (Ljung–Box p ≈ 0 on all 13 assets). σ is not constant.
4. **Out of sample, GBM's 99% VaR is breached 2.2% of the time**, more than twice the 1% target. It fails the Kupiec test on all 13 assets. The breaches also cluster: GBM fails Christoffersen's independence test on 11/13 assets.
5. **These are two separate failures, and each fix addresses only one.** EWMA (time-varying σ, normal tails) fixes the clustering but not the tails. Merton jump-diffusion (fat tails, constant parameters) fixes the tails but not the clustering. **GARCH(1,1) with Student-t errors fixes both.** In the 2008–09 crisis, SPY's 99% VaR was breached 40 times under GBM and 7 times under GARCH-t.
6. **Monte Carlo technique:** using the closed-form *geometric* Asian price as a control variate cuts the variance of the *arithmetic* Asian price **~1,700×**. A Brownian-bridge correction removes the discrete-monitoring bias in barrier-hit probabilities.

## Data
- Daily adjusted closes from Yahoo Finance (via `yfinance`), 2005 to Dec 2026, for 13 assets:
  - Index ETFs: SPY, QQQ, IWM
  - Stocks: AAPL, MSFT, NVDA, JPM, XOM, JNJ, TSLA (from 2010)
  - Other assets: GLD, TLT, BTC-USD (from 2014, 365-day calendar)
- Risk-free rate: 3-month T-bill (FRED `DTB3`)

---

## Phase 1: Brownian motion from scratch
[`scripts/phase1_brownian.py`](scripts/phase1_brownian.py) · [`src/gbm/simulate.py`](src/gbm/simulate.py)

The GBM SDE is dS = μS dt + σS dW. Applying Itô's lemma to log S gives the exact solution S_t = S₀ exp((μ − σ²/2)t + σW_t).

| | |
|---|---|
| ![](figures/p1_brownian_paths.png) | ![](figures/p1_quadratic_variation.png) |

- Var(W_t) = t, and the quadratic variation Σ(ΔW)² → T (1.0006 with 2²⁰ steps). The total variation Σ|ΔW| diverges like √n. That is why ordinary calculus fails for these paths and Itô calculus is needed.
- **Discretisation schemes**, measured on the same Brownian paths:
  - Euler–Maruyama: strong order **0.48** (theory 0.5), weak order **0.99** (theory 1).
  - Milstein: strong order **0.94** (theory 1).

![](figures/p1_convergence.png)

- **Volatility drag:** the mean grows at μ, but the median grows at μ − σ²/2. With μ = 8% and σ = 50%, the expected price after 30 years is 11× the start, yet **69% of paths end below where they started**.

![](figures/p1_mean_vs_median.png)

## Phase 2: Calibration and assumption tests
[`scripts/phase2_calibration.py`](scripts/phase2_calibration.py) · [`src/gbm/calibrate.py`](src/gbm/calibrate.py)

The MLE is closed form: σ̂² = var(r)/dt and μ̂ = mean(r)/dt + σ̂²/2. Standard errors: se(μ̂) ≈ σ/√T, se(σ̂) ≈ σ/√(2n).

![](figures/p2_drift_uncertainty.png)

| | |
|---|---|
| ![](figures/p2_spy_distribution.png) | ![](figures/p2_spy_acf.png) |

![](figures/p2_rolling_vol.png)

Full table: [`results/p2_calibration.md`](results/p2_calibration.md). One caveat: plain Ljung–Box on *raw* returns over-rejects when volatility clusters. The return autocorrelations themselves are economically tiny (|ρ| ≲ 0.1), while the squared-return autocorrelations stay at 0.1–0.4 for weeks.

## Phase 3: Monte Carlo forecasts
[`scripts/phase3_forecasts.py`](scripts/phase3_forecasts.py) · [`src/gbm/montecarlo.py`](src/gbm/montecarlo.py)

Calibrated on the trailing 5 years, as of 2026-12-17:

![](figures/p3_fan_charts.png)

The dashed line shows the forecast median if the drift were the risk-free rate instead of the historical μ̂. The gap between the two lines is the drift uncertainty from Phase 2, made visible.

| asset | σ̂ | P(up in 1y) | P(touch −20% within 1y): reflection principle / MC + bridge | 10d 99% ES: GBM / historical |
|---|---|---|---|---|
| SPY | 17.6% | 72% | 9.0% / 9.0% | 8.5% / 10.3% |
| NVDA | 53.4% | 72% | 50.2% / 50.0% | 23.7% / 24.2% |
| TLT | 15.5% | 29% | 30.4% / 29.9% | 8.2% / 7.8% |
| BTC-USD | 51.3% | 49% | 66.8% / 66.6% | 20.2% / 27.3% |

![](figures/p3_es_comparison.png)

Full table: [`results/p3_forecasts.md`](results/p3_forecasts.md). The P(up) column depends on μ̂, which Phase 2 showed is barely identified. Treat it as an illustration, not a forecast.

## Phase 4: Monte Carlo technique
[`scripts/phase4_mc_technique.py`](scripts/phase4_mc_technique.py)

Error falls as 1/√N, so halving the error costs 4× the paths. Variance reduction lowers the constant in front of that rate.

![](figures/p4_convergence.png)

SPY options, N = 200,000 paths:

| option | closed form | plain | antithetic | control variate | variance reduction (anti / CV) |
|---|---|---|---|---|---|
| European call ATM | 65.892 | 65.73 ± 0.20 | 65.80 ± 0.14 | 65.82 ± 0.08 | 2.1× / 6.5× |
| European call 20% OTM | 16.429 | 16.46 ± 0.11 | 16.61 ± 0.10 | 16.38 ± 0.08 | 1.1× / 2.1× |
| European put ATM | 35.628 | 35.75 ± 0.13 | 35.59 ± 0.10 | 35.76 ± 0.08 | 1.7× / 2.4× |
| **Asian call ATM (arithmetic, monthly)** | none | 38.86 ± 0.12 | 38.95 ± 0.08 | **38.916 ± 0.003** | 2.1× / **1,687×** |

- **European options:** the control variate is the discounted S_T, whose risk-neutral mean is known to be S₀.
- **Asian option:** the control is the *geometric* Asian payoff, which has a closed form (Kemna–Vorst) and is correlated about 0.999 with the arithmetic payoff.
- **Antithetic variates** help least for the OTM call, because a payoff that is zero on most paths is far from linear in Z.

![](figures/p4_barrier_bias.png)

Checking the barrier only at grid points misses crossings *between* them, so the plain estimate is biased low: 5% instead of 9% with quarterly checks. Adding the exact Brownian-bridge crossing probability, exp(−2(x_k − b)(x_{k+1} − b)/(σ²Δt)), for each step gives the right answer at any grid size.

## Phase 5: Out-of-sample backtest
[`scripts/phase5_backtest.py`](scripts/phase5_backtest.py) · [`src/gbm/models.py`](src/gbm/models.py) · [`src/gbm/backtest.py`](src/gbm/backtest.py)

**Setup:**
- Every model is refitted each quarter on the trailing 3 years.
- EWMA and GARCH update their volatility daily.
- Forecasts are made for 1-day returns (every day) and 10-day returns (non-overlapping).
- Every forecast is scored through its PIT value, u = F_forecast(realised). A 99% VaR breach is u < 0.01, and a calibrated model has u ~ Uniform(0, 1).

| model | what it changes from GBM |
|---|---|
| GBM | none: constant σ, normal returns |
| EWMA (λ = 0.94) | σ updates daily (RiskMetrics) |
| GARCH(1,1)-t | σ updates daily and returns are fat-tailed (Student-t) |
| Merton jump-diffusion | Poisson jumps on top of the diffusion, fitted by MLE |
| Bootstrap | empirical distribution of past returns, no model |

**1-day horizon (59,553 forecasts per model):**

| model | 99% VaR breach rate (target 1%) | Kupiec 99% pass | 95% breach rate | Christoffersen (independence) pass | KS distance from uniform |
|---|---|---|---|---|---|
| GBM | **2.18%** | **0/13** | 5.0% | **2/13** | 0.065 |
| EWMA | 1.99% | 0/13 | 5.3% | 11/13 | 0.054 |
| GARCH-t | 1.37% | 6/13 | 6.0% | **11/13** | 0.018 |
| Merton | **1.28%** | **7/13** | 5.5% | 2/13 | 0.016 |
| Bootstrap | 1.31% | 3/13 | 5.3% | 4/13 | **0.009** |

10-day results are in [`results/p5_summary.md`](results/p5_summary.md). Each model makes 10× fewer 10-day forecasts, so the tests have less power there and more models pass. GBM's 99% breach rate is still 2.0%.

![](figures/p5_var_crises.png)

![](figures/p5_breach_heatmap.png)

![](figures/p5_pit_spy.png)

GBM's PIT histogram has a hump in the middle and a spike at u ≈ 0. Its single σ is **too wide in calm periods and too narrow in crashes**.

## Limitations
- Parameters are refitted quarterly. A daily rolling GBM σ would sit somewhere between GBM and EWMA.
- The Merton fit bounds the jump size below by the diffusion's typical move, to keep the mixture likelihood well-behaved.
- Yahoo adjusted closes include dividends but not transaction costs. Nothing here is a trading strategy.
- GARCH-t still over-breaches its 95% VaR (6.0%). A skewed-t distribution or an asymmetric GARCH variant (GJR) would be the natural next step.

## Talking points
- **Why the −σ²/2 term?** Itô's lemma: d(log S) = (μ − σ²/2)dt + σdW, because (dW)² = dt. This is what separates the mean from the median (volatility drag).
- **Why is μ so hard to estimate?** se(μ̂) = σ/√T depends only on the length of history. Sampling every second does not help. σ is the opposite: it is pinned down by the number of observations.
- **Real-world vs risk-neutral measure:** forecasts use μ; option prices use r. That's why μ's uncertainty doesn't matter for Black–Scholes.
- **Two distinct failures of GBM**, each with its own diagnostic and fix:

  | failure | diagnostic | fix |
  |---|---|---|
  | fat tails | Kupiec breach rate, PIT spike at the edge | t errors or jumps |
  | volatility clustering | Christoffersen test, autocorrelation of r² | EWMA or GARCH |

- **Monte Carlo:** error ∝ σ_payoff/√N, so variance reduction attacks σ_payoff. A good control variate is one highly correlated with the payoff and with a known mean.

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
python -m gbm.data                      # download & cache data
python scripts/phase1_brownian.py
python scripts/phase2_calibration.py
python scripts/phase3_forecasts.py
python scripts/phase4_mc_technique.py
python scripts/phase5_backtest.py       # ~1 min on 8 cores; caches PITs in results/p5_pit/
pytest -q                               # 22 tests
```

## Layout
```
src/gbm/      data, simulate, calibrate, montecarlo, models, backtest, plotstyle
scripts/      one script per phase (writes figures/ and results/)
tests/        unit tests, e.g. MC price within 3 SE of Black–Scholes, MLE recovers known params
figures/      charts used in this README
results/      result tables (markdown + CSV)
```
