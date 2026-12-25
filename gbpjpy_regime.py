#!/usr/bin/env python3
"""
GBPJPY regime model: EXPANSION vs RETRACEMENT vs CONSOLIDATION
on 15M, 1H and 4H.

Three independent engines vote on every timeframe:
  1. Gaussian HMM (3 hidden states, labelled by their trend-aligned return)
  2. Market structure (ATR zig-zag swings + retracement depth of the impulse leg)
  3. Rule engine (momentum vs trend, Kaufman efficiency ratio, ADX, volatility)

Per-timeframe probabilities are blended, then the three timeframes are blended
with higher-timeframe weighting and turned into a verdict + narrative.

Usage
-----
  pip install numpy pandas scikit-learn hmmlearn yfinance matplotlib
  python gbpjpy_regime.py                    # live data from Yahoo (GBPJPY=X)
  python gbpjpy_regime.py --csv gbpjpy_15m.csv   # your own 15M OHLC export
  python gbpjpy_regime.py --demo             # synthetic data smoke test
  python gbpjpy_regime.py --plot             # also draw HMM states per timeframe

CSV format: columns time,open,high,low,close (any case). 1H and 4H are
resampled from it so all three timeframes are perfectly consistent.
Not financial advice - a decision-support tool, validate before trading it.
"""
from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
import logging
logging.getLogger("hmmlearn").setLevel(logging.ERROR)

STATES = ["EXPANSION", "RETRACEMENT", "CONSOLIDATION"]
TF_WEIGHTS = {"4H": 0.40, "1H": 0.35, "15M": 0.25}
ENGINE_WEIGHTS = {"hmm": 0.40, "structure": 0.35, "rules": 0.25}


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    ema_fast: int = 20
    ema_slow: int = 100
    atr_n: int = 14
    er_n: int = 10
    mom_n: int = 3
    zz_k: float = 3.0          # zig-zag reversal threshold in ATRs
    n_states: int = 3
    n_init: int = 6            # HMM random restarts
    min_bars: int = 250


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    df = df[["open", "high", "low", "close"]].dropna()
    df = df[~df.index.duplicated()].sort_index()
    return df


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = df.resample(rule).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    return out.dropna()


def load_yahoo() -> dict[str, pd.DataFrame]:
    import yfinance as yf

    def dl(interval, period):
        d = yf.download("GBPJPY=X", interval=interval, period=period,
                        auto_adjust=False, progress=False)
        return _clean(d)

    m15 = dl("15m", "60d")      # Yahoo limit: 60 days of 15m
    h1 = dl("1h", "730d")       # Yahoo limit: 730 days of 1h
    return {"15M": m15, "1H": h1, "4H": resample(h1, "4h")}


def load_csv(path: str) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(path)
    tcol = next(c for c in df.columns if c.lower() in ("time", "date", "datetime", "timestamp"))
    df[tcol] = pd.to_datetime(df[tcol])
    df = _clean(df.set_index(tcol))
    return {"15M": df, "1H": resample(df, "1h"), "4H": resample(df, "4h")}


def synthetic(days: int = 150, seed: int = 7) -> dict[str, pd.DataFrame]:
    """Regime-switching random walk: up-trend / pullback / range / down-trend."""
    rng = np.random.default_rng(seed)
    n = days * 96
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    drift = {0: 0.0004, 1: -0.0003, 2: 0.0, 3: -0.0004, 4: 0.0003}
    state, rets = 0, []
    while len(rets) < n:
        dur = int(rng.integers(150, 900))
        for _ in range(dur):
            rets.append(drift[state] + rng.normal(0, 0.0007 if state != 2 else 0.0004))
        state = int(rng.choice(5, p=[0.1, 0.35, 0.2, 0.1, 0.25] if state in (0, 3) else [0.35, 0.1, 0.15, 0.3, 0.1]))
    close = 190 * np.exp(np.cumsum(rets[:n]))
    open_ = np.r_[close[0], close[:-1]]
    span = np.abs(rng.normal(0, 0.0005, n)) * close
    df = pd.DataFrame({"open": open_, "close": close,
                       "high": np.maximum(open_, close) + span,
                       "low": np.minimum(open_, close) - span}, index=idx)
    return {"15M": df, "1H": resample(df, "1h"), "4H": resample(df, "4h")}


# --------------------------------------------------------------------------- #
# Indicators
# --------------------------------------------------------------------------- #
def true_range(df):
    pc = df.close.shift()
    return pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return true_range(df).ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    up, dn = df.high.diff(), -df.low.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def efficiency_ratio(c, n=10):
    return (c - c.shift(n)).abs() / c.diff().abs().rolling(n).sum().replace(0, np.nan)


def build_features(df: pd.DataFrame, p: Params) -> pd.DataFrame:
    a = atr(df, p.atr_n)
    ema_f = df.close.ewm(span=p.ema_fast, adjust=False).mean()
    ema_s = df.close.ewm(span=p.ema_slow, adjust=False).mean()
    trend = np.sign(ema_f - ema_s).replace(0, 1.0)

    f = pd.DataFrame(index=df.index)
    f["trend"] = trend
    f["atr"] = a
    # signed momentum in ATR units, positive = moving WITH the trend, negative = against it
    f["aligned"] = (df.close.diff(p.mom_n) / a) * trend
    f["dist"] = ((df.close - ema_f) / a) * trend
    f["er"] = efficiency_ratio(df.close, p.er_n)
    f["vol_ratio"] = np.log(true_range(df).rolling(5).mean() / true_range(df).rolling(50).mean())
    f["adx"] = adx(df, p.atr_n) / 100.0
    return f.replace([np.inf, -np.inf], np.nan).dropna()


# --------------------------------------------------------------------------- #
# Engine 1: HMM
# --------------------------------------------------------------------------- #
HMM_COLS = ["aligned", "dist", "er", "vol_ratio"]


def hmm_engine(feat: pd.DataFrame, p: Params):
    """Returns (probs of last bar as dict, Series of Viterbi labels, label map)."""
    X = StandardScaler().fit_transform(feat[HMM_COLS].values)
    best, best_ll = None, -np.inf
    for seed in range(p.n_init):
        try:
            m = GaussianHMM(p.n_states, covariance_type="diag", n_iter=200,
                            random_state=seed, min_covar=1e-3)
            m.fit(X)
            ll = m.score(X)
            if ll > best_ll:
                best, best_ll = m, ll
        except Exception:
            continue
    if best is None:
        raise RuntimeError("HMM failed to fit")

    # Label hidden states by their mean trend-aligned behaviour
    score = best.means_[:, 0] + best.means_[:, 1]      # aligned + dist (standardised)
    order = np.argsort(score)                          # low -> high
    label_of = {int(order[-1]): "EXPANSION",           # strongest with-trend movement
                int(order[0]): "RETRACEMENT"}          # strongest counter-trend movement
    for s in range(p.n_states):
        label_of.setdefault(s, "CONSOLIDATION")

    post = best.predict_proba(X)                       # last row == filtered probability
    last = {k: 0.0 for k in STATES}
    for s in range(p.n_states):
        last[label_of[s]] += float(post[-1, s])
    viterbi = pd.Series([label_of[int(s)] for s in best.predict(X)], index=feat.index)
    return last, viterbi, label_of


# --------------------------------------------------------------------------- #
# Engine 2: market structure (ATR zig-zag + retracement depth)
# --------------------------------------------------------------------------- #
def zigzag(df: pd.DataFrame, atr_s: pd.Series, k: float):
    hi, lo, a = df.high.values, df.low.values, atr_s.reindex(df.index).bfill().values
    piv, dirn, ext = [], 0, 0
    hi_i = lo_i = 0
    for i in range(1, len(df)):
        thr = k * a[i]
        if dirn == 0:
            hi_i = i if hi[i] > hi[hi_i] else hi_i
            lo_i = i if lo[i] < lo[lo_i] else lo_i
            if hi[hi_i] - lo[i] >= thr:
                piv.append((hi_i, hi[hi_i], 1)); dirn, ext = -1, i
            elif hi[i] - lo[lo_i] >= thr:
                piv.append((lo_i, lo[lo_i], -1)); dirn, ext = 1, i
        elif dirn == 1:
            if hi[i] > hi[ext]:
                ext = i
            elif hi[ext] - lo[i] >= thr:
                piv.append((ext, hi[ext], 1)); dirn, ext = -1, i
        else:
            if lo[i] < lo[ext]:
                ext = i
            elif hi[i] - lo[ext] >= thr:
                piv.append((ext, lo[ext], -1)); dirn, ext = 1, i
    return piv, dirn, ext


def structure_engine(df: pd.DataFrame, feat: pd.DataFrame, p: Params):
    piv, dirn, ext = zigzag(df, feat["atr"], p.zz_k)
    info = {"depth": np.nan, "impulse_dir": 0, "n_pivots": len(piv)}
    if len(piv) < 4 or dirn == 0:
        return {"EXPANSION": 0.25, "RETRACEMENT": 0.25, "CONSOLIDATION": 0.5}, info

    legs = [(piv[i][1], piv[i + 1][1]) for i in range(len(piv) - 1)]      # completed legs
    recent = legs[-3:]
    sizes = [abs(b - a) for a, b in recent]
    j = int(np.argmax(sizes))
    imp_a, imp_b = recent[j]
    imp_dir = 1 if imp_b > imp_a else -1
    imp_size = sizes[j]

    close = df.close.iloc[-1]
    last_pivot = piv[-1][1]
    live_size = abs(close - last_pivot)
    live_dir = dirn
    info["impulse_dir"] = imp_dir

    if live_dir == imp_dir:
        # leg is running in the impulse direction: expansion once the old extreme is taken out
        broke = close > imp_b if imp_dir == 1 else close < imp_b
        p_retr = 0.10 if broke else 0.35
        info["depth"] = 0.0
        info["trend_dir"] = imp_dir
    else:
        depth = live_size / imp_size if imp_size > 0 else 1.0
        info["depth"] = depth
        if depth >= 1.0:                       # impulse fully retraced -> new expansion
            p_retr, info["trend_dir"] = 0.10, live_dir
        elif depth < 0.10:
            p_retr, info["trend_dir"] = 0.50, imp_dir
        else:                                   # healthy pullback fades out as depth -> 100 %
            p_retr = float(np.clip(0.9 - 0.8 * max(0.0, depth - 0.618) / 0.382, 0.1, 0.9))
            info["trend_dir"] = imp_dir
    probs = {"EXPANSION": 1 - p_retr, "RETRACEMENT": p_retr, "CONSOLIDATION": 0.0}
    # shrink toward consolidation when the live leg is tiny relative to volatility
    if live_size < 1.0 * feat["atr"].iloc[-1]:
        probs = {"EXPANSION": probs["EXPANSION"] * 0.6, "RETRACEMENT": probs["RETRACEMENT"] * 0.6,
                 "CONSOLIDATION": 0.4}
    return probs, info


# --------------------------------------------------------------------------- #
# Engine 3: rule engine (momentum, ER, ADX, volatility)
# --------------------------------------------------------------------------- #
def rules_engine(feat: pd.DataFrame):
    r = feat.iloc[-3:].mean()                      # light smoothing
    mom = np.tanh(r["aligned"] / 1.5)              # + with trend, - against trend
    strength = np.clip(0.5 * r["er"] + 0.5 * np.clip(r["adx"] / 0.30, 0, 1), 0, 1)
    vol_boost = 1.0 + 0.2 * np.tanh(r["vol_ratio"] * 3)
    p_exp = max(mom, 0) * strength * vol_boost
    p_ret = max(-mom, 0) * (0.5 + 0.5 * strength)
    p_con = max(0.0, 1 - strength) * (1 - abs(mom)) + 1e-6
    v = np.array([p_exp, p_ret, p_con]); v = v / v.sum()
    return dict(zip(STATES, v.astype(float)))


# --------------------------------------------------------------------------- #
# Per-timeframe + multi-timeframe
# --------------------------------------------------------------------------- #
@dataclass
class TFResult:
    tf: str
    probs: dict
    label: str
    confidence: float
    trend_dir: int                      # +1 bullish, -1 bearish (direction of the dominant leg)
    depth: float
    engines: dict = field(default_factory=dict)
    history: pd.Series | None = None


def blend(engines: dict) -> dict:
    out = {k: 0.0 for k in STATES}
    for name, pr in engines.items():
        for k in STATES:
            out[k] += ENGINE_WEIGHTS[name] * pr[k]
    s = sum(out.values())
    return {k: v / s for k, v in out.items()}


def analyse_tf(tf: str, df: pd.DataFrame, p: Params) -> TFResult:
    if len(df) < p.min_bars:
        raise ValueError(f"{tf}: only {len(df)} bars, need >= {p.min_bars}")
    feat = build_features(df, p)
    df = df.loc[feat.index]
    h_probs, hist, _ = hmm_engine(feat, p)
    s_probs, info = structure_engine(df, feat, p)
    r_probs = rules_engine(feat)
    engines = {"hmm": h_probs, "structure": s_probs, "rules": r_probs}
    probs = blend(engines)
    label = max(probs, key=probs.get)
    trend_dir = int(info.get("trend_dir", feat["trend"].iloc[-1]))
    return TFResult(tf, probs, label, probs[label], trend_dir, info["depth"], engines, hist)


def analyse(data: dict[str, pd.DataFrame], p: Params | None = None) -> dict:
    p = p or Params()
    res = {tf: analyse_tf(tf, data[tf], p) for tf in TF_WEIGHTS}
    comp = {k: sum(TF_WEIGHTS[tf] * res[tf].probs[k] for tf in res) for k in STATES}
    verdict = max(comp, key=comp.get)
    return {"timeframes": res, "composite": comp, "verdict": verdict,
            "narrative": narrative(res, verdict)}


def d(x): return "bullish" if x > 0 else "bearish"


def narrative(res: dict, verdict: str) -> str:
    h4, h1, m15 = res["4H"], res["1H"], res["15M"]
    if h4.label == "EXPANSION" and m15.label == "RETRACEMENT":
        return (f"Pullback inside a {d(h4.trend_dir)} 4H expansion. Lower-timeframe retracement "
                f"- look for the 15M/1H to turn back with the 4H trend.")
    if h4.label == "RETRACEMENT" and m15.label == "EXPANSION":
        return (f"4H is retracing; the 15M expansion is the counter-trend leg of that pullback "
                f"({d(m15.trend_dir)}). Be careful chasing it against the 4H {d(h4.trend_dir)} trend.")
    if all(r.label == "EXPANSION" for r in (h4, h1, m15)):
        same = len({h4.trend_dir, h1.trend_dir, m15.trend_dir}) == 1
        return (f"Full multi-timeframe expansion ({d(h4.trend_dir)})." if same else
                "Expansion on all frames but directions disagree - transition / reversal zone.")
    if all(r.label == "RETRACEMENT" for r in (h4, h1, m15)):
        return f"Deep retracement on all frames against the {d(h4.trend_dir)} trend - watch for reversal vs. resumption."
    if h4.label == "CONSOLIDATION":
        return "4H is consolidating - lower-timeframe signals are lower quality until 4H expands."
    return f"Mixed picture; weighted verdict is {verdict}."


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def report(out: dict):
    print("\n" + "=" * 78)
    print(" GBPJPY REGIME  -  EXPANSION vs RETRACEMENT")
    print("=" * 78)
    print(f"{'TF':<5}{'Regime':<15}{'Conf':>6}  {'Trend':<9}{'Depth':>7}   "
          f"{'EXP':>6}{'RETR':>7}{'CONS':>7}   HMM / Struct / Rules")
    for tf in ("4H", "1H", "15M"):
        r = out["timeframes"][tf]
        eng = " / ".join(max(e, key=e.get)[:4] for e in (r.engines["hmm"], r.engines["structure"], r.engines["rules"]))
        depth = "-" if np.isnan(r.depth) else f"{r.depth * 100:.0f}%"
        print(f"{tf:<5}{r.label:<15}{r.confidence * 100:5.0f}%  {d(r.trend_dir):<9}{depth:>7}   "
              f"{r.probs['EXPANSION']:6.2f}{r.probs['RETRACEMENT']:7.2f}{r.probs['CONSOLIDATION']:7.2f}   {eng}")
    c = out["composite"]
    print("-" * 78)
    print(f"COMPOSITE  EXP {c['EXPANSION']:.2f} | RETR {c['RETRACEMENT']:.2f} | CONS {c['CONSOLIDATION']:.2f}"
          f"   ->  {out['verdict']}")
    print(f"READ: {out['narrative']}")
    print("=" * 78 + "\n")


def plot(data: dict, out: dict, bars: int = 400):
    import matplotlib.pyplot as plt
    colors = {"EXPANSION": "#1b9e77", "RETRACEMENT": "#d95f02", "CONSOLIDATION": "#9e9e9e"}
    fig, axes = plt.subplots(3, 1, figsize=(13, 9))
    for ax, tf in zip(axes, ("4H", "1H", "15M")):
        r, df = out["timeframes"][tf], data[tf]
        h = r.history.iloc[-bars:]
        px = df.close.reindex(h.index)
        ax.plot(range(len(px)), px.values, color="k", lw=0.6)
        for lab, col in colors.items():
            m = (h.values == lab)
            ax.scatter(np.where(m)[0], px.values[m], s=6, c=col, label=lab)
        ax.set_title(f"{tf}: {r.label} ({r.confidence:.0%})")
        ax.legend(loc="upper left", fontsize=7)
    plt.tight_layout(); plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="15M OHLC csv (time,open,high,low,close)")
    ap.add_argument("--demo", action="store_true", help="synthetic data")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    data = synthetic() if a.demo else load_csv(a.csv) if a.csv else load_yahoo()
    out = analyse(data)
    report(out)
    if a.plot:
        plot(data, out)


if __name__ == "__main__":
    main()