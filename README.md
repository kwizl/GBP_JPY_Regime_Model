# GBP_JPY_Regime_Model

### EXPANSION vs RETRACEMENT vs CONSOLIDATION on 15M, 1H and 4H.

Three independent engines vote on every timeframe:
  1. Gaussian HMM (3 hidden states, labelled by their trend-aligned return)
  2. Market structure (ATR zig-zag swings + retracement depth of the impulse leg)
  3. Rule engine (momentum vs trend, Kaufman efficiency ratio, ADX, volatility)

- Per-timeframe probabilities are blended, then the three timeframes are blended
with higher-timeframe weighting and turned into a verdict + narrative.

### Usage
---------------------------------------------------------------------
  - pip install numpy pandas scikit-learn hmmlearn yfinance matplotlib
  - python gbpjpy_regime.py                    # live data from Yahoo (GBPJPY=X)
  - python gbpjpy_regime.py --csv gbpjpy_15m.csv   # your own 15M OHLC export
  - python gbpjpy_regime.py --demo             # synthetic data smoke test
  - python gbpjpy_regime.py --plot             # also draw HMM states per timeframe

CSV format: columns time,open,high,low,close (any case). 1H and 4H arer esampled from
it so all three timeframes are perfectly consistent. Not financial advice - a decision-support tool, validate before trading it.
