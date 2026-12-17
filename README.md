# Geometric Brownian Motion: Monte Carlo Forecasting and Model Validation

**Question:** GBM is the textbook model for stock prices. Are its *probability forecasts* (price ranges, Value-at-Risk, hit probabilities) calibrated on real data? Where do they fail, and how much do simple extensions help?

GBM implies that log returns are i.i.d. normal. That means the model makes no prediction about *direction*. What it does make is a forecast of the *distribution* of future prices, and that forecast can be tested.

## Data
- Daily adjusted closes from Yahoo Finance (via `yfinance`), 2005 to present
  - Index ETFs: SPY, QQQ, IWM
  - Stocks: AAPL, MSFT, NVDA, JPM, XOM, JNJ, TSLA
  - Other assets: GLD, TLT, BTC-USD
- Risk-free rate: 3-month T-bill (FRED `DTB3`)

## Roadmap
1. **Brownian motion from scratch**: scaling, quadratic variation, exact vs Euler–Maruyama convergence, mean vs median (the −σ²/2 term)
2. **Calibration and assumption tests**: MLE for μ and σ with confidence intervals; QQ plots, Jarque–Bera, autocorrelation of returns and squared returns, rolling volatility
3. **Monte Carlo forecasts**: fan charts, VaR/ES, barrier-hit probability vs the reflection principle, European options vs Black–Scholes
4. **Monte Carlo technique**: 1/√N convergence, antithetic and control variates, Asian options
5. **Out-of-sample backtest**: rolling interval coverage (Kupiec/Christoffersen), PIT histograms. Compares GBM, GARCH-volatility GBM, Merton jump-diffusion and historical bootstrap.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m gbm.data   # downloads and caches data to data/raw/
```

## Layout
```
src/gbm/      library code (data, simulation, calibration, Monte Carlo, models, backtest)
notebooks/    one notebook per roadmap step
tests/        unit tests (e.g. Monte Carlo price within 3 standard errors of Black–Scholes)
figures/      charts used in this README
```

## Results
_To be filled in as each phase is completed._
