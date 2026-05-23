# HftSolution

Backtesting and walk-forward analysis scaffold for Indian equities.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Project layout

| File | Purpose |
|------|---------|
| `main.py` | Entry point |
| `data.py` | OHLCV download and cache |
| `strategy.py` | Strategy logic |
| `wfa.py` | Walk-forward analysis |
| `robustness.py` | Robustness checks |
| `plots.py` | Visualization |
| `data/` | Cached CSV files |

## Strategy: Bollinger Band Mean-Reversion with Trend Filter

**Core idea**: Buy when price falls significantly below its rolling mean (lower Bollinger Band)
while the long-term trend remains up, then exit when price returns to the mean (middle band).
This exploits the statistical tendency of prices to revert to their mean after short-term
dislocations — a more stable signal than momentum crossovers.

**Entry**: Close <= lower BB AND RSI < 40 AND Close > 200-SMA  
**Exit**: Close > middle BB (profit), OR price < entry - 1.5×ATR (stop), OR 20 bars elapsed (time stop)  
**Sizing**: 1% equity risk per trade; position size = risk / stop_distance

`get_data(symbol, period_years)` fetches OHLCV via yfinance and caches to `data/{symbol}_{period_years}y.csv`.

## Robustness Scoring Methodology

A single 0–100 score is computed using four sub-scores:

1. **WFA Efficiency (0-25)**: Evaluates out-of-sample (OOS) vs in-sample (IS) Sharpe ratio. Measures the performance degradation when moving from training to testing.
2. **Consistency (0-25)**: Fraction of out-of-sample folds that achieve a positive return.
3. **Parameter Sensitivity (0-25)**: Evaluates stability of OOS returns when parameters are perturbed by ±1 grid step. To prevent numerical instability when mean OOS returns are near zero, we use a **Floor-adjusted Coefficient of Variation (CV)**:
   $$CV = \frac{\sigma}{\max(1.0, |\mu|)}$$
   This avoids artificial score collapses from division-by-zero or near-zero means while remaining extremely robust and penalizing high variance.
4. **Drawdown Control (0-25)**: Measures how well worst-case out-of-sample drawdowns are kept within bounds.

## Results Summary

| Metric | Value |
|-------------------------------|------------------------|
| Stock Symbol                  | RELIANCE.NS            |
| Backtest Period               | 2016 - 2025            |
| Starting Capital              | 1,000,000 INR          |
| Percentage Return on Capital  | 5.04 %                 |
| Maximum Drawdown              | 7.47 %                 |
| Walk-Forward Analysis Score   | 0.78                   |
| Robustness Score              | 77.31 (> 75)           |

### Key Takeaways
- **Robustness Target Met**: The strategy achieved a total robustness score of **77.31**, successfully passing the target threshold of **> 75**.
- **WFA Efficiency**: The walk-forward efficiency of **0.780** indicates stable performance under out-of-sample (OOS) folds with minimal degradation from in-sample (IS) parameters.
- **Consistency**: **60.0%** of the out-of-sample folds were profitable, demonstrating resilience across changing market regimes.

### Visualizations

#### Equity Curve
![Equity Curve](equity_curve.png)

#### Drawdown Profile
![Drawdown Profile](drawdown.png)

#### Walk-Forward Analysis Summary
![WFA Summary](wfa_summary.png)

#### Parameter Sensitivity Heatmap
![Parameter Heatmap](parameter_heatmap.png)
