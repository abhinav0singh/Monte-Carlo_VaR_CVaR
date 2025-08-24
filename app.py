# app.py
import os
import io
import json
import base64
import uuid
import datetime as dt
from typing import List, Dict, Optional, Any

from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd

# Matplotlib headless
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# yfinance
import yfinance as yf

app = Flask(__name__, static_folder="static", template_folder="templates")

# --------- Configuration ---------
class Config:
    START_TRAIN = "2017-01-01"
    END_TRAIN = "2025-03-31"
    START_TEST = "2025-04-01"
    END_TEST = None  # None -> today
    N_PATHS = 5000      # moderate default; increase for more accuracy (memory/time tradeoff)
    FREQ_PER_YEAR = 252
    ALPHAS = [0.01, 0.025, 0.05]  # VaR/CVaR levels
    OUT_DIR = "outputs"
    SEED = 42

cfg = Config()

# Ensure output dir exists
os.makedirs(cfg.OUT_DIR, exist_ok=True)

# --------- Helper functions (adapted from your notebook) ---------
def today_str() -> str:
    return dt.date.today().strftime("%Y-%m-%d")

def fetch_prices(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """Download price series and return DataFrame with columns in tickers order."""
    if isinstance(tickers, str):
        tickers = [tickers]
    yfdf = yf.download(
        tickers,
        start=start,
        end=(pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        progress=False,
        auto_adjust=False,
    )
    # Try 'Adj Close' then 'Close'
    if isinstance(yfdf, pd.DataFrame) and "Adj Close" in yfdf.columns:
        prices = yfdf["Adj Close"]
    elif isinstance(yfdf, pd.DataFrame) and "Close" in yfdf.columns:
        prices = yfdf["Close"]
    else:
        prices = yfdf
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])
    prices = prices.reindex(columns=tickers)
    prices = prices.dropna(how="any")
    if prices.empty:
        raise RuntimeError("No price data returned — check tickers/date range/network or ticker symbols.")
    return prices

def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    rets = np.log(prices / prices.shift(1)).dropna(how="any")
    if rets.empty:
        raise RuntimeError("Computed empty returns — insufficient clean price history.")
    return rets

def split_train_test(returns: pd.DataFrame, start_train: str, end_train: str, start_test: str, end_test: str):
    train = returns.loc[(returns.index >= pd.to_datetime(start_train)) & (returns.index <= pd.to_datetime(end_train))]
    test = returns.loc[(returns.index >= pd.to_datetime(start_test)) & (returns.index <= pd.to_datetime(end_test))]
    if train.empty:
        raise RuntimeError("Training window has no data. Adjust dates or check tickers.")
    if test.empty:
        raise RuntimeError("Test window has no data. Adjust dates or check tickers.")
    return train, test

def simulate_paths(mu: np.ndarray, cov: np.ndarray, n_days: int, n_paths: int, seed: Optional[int]=None) -> np.ndarray:
    rng = np.random.RandomState(seed) if seed is not None else np.random
    n_assets = mu.shape[0]
    eps = 1e-10
    cov_reg = cov + np.eye(n_assets) * eps
    try:
        L = np.linalg.cholesky(cov_reg)
    except np.linalg.LinAlgError:
        cov_reg += np.eye(n_assets) * 1e-8
        L = np.linalg.cholesky(cov_reg)
    Z = rng.normal(size=(n_days, n_assets, n_paths))
    R = np.empty_like(Z)
    for t in range(n_days):
        R[t] = L @ Z[t]
    R += mu[None, :, None]

    return R

def portfolio_val_paths_from_log_returns(log_rets: np.ndarray, weights: np.ndarray) -> np.ndarray:
    simple = np.exp(log_rets) - 1.0  # (n_days, n_assets, n_paths)
    rp = np.tensordot(simple, weights, axes=([1],[0]))  # (n_days, n_paths)
    n_days = rp.shape[0]
    V = np.empty((n_days + 1, rp.shape[1]), dtype=float)
    V[0,:] = 1.0
    for t in range(n_days):
        V[t+1,:] = V[t,:] * (1.0 + rp[t,:])
    return V

def realized_portfolio_path(test_log_returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    simple = np.exp(test_log_returns) - 1.0
    rp = simple.dot(weights)
    V = (1.0 + rp).cumprod()
    prior_bd = test_log_returns.index[0] - pd.tseries.offsets.BDay()
    return pd.concat([pd.Series([1.0], index=[prior_bd]), V])

def max_drawdown(series: pd.Series) -> float:
    cummax = series.cummax()
    dd = series / cummax - 1.0
    return float(dd.min())

def risk_metrics(port_val_paths: np.ndarray, alphas: List[float], realized_path: Optional[pd.Series] = None) -> Dict[str, Any]:
    terminal = port_val_paths[-1,:]
    out = {
        "terminal_mean": float(np.mean(terminal)),
        "terminal_std": float(np.std(terminal, ddof=1)),
    }
    for a in alphas:
        q = float(np.quantile(terminal, a))
        cvar = float(terminal[terminal <= q].mean()) if (terminal <= q).any() else q
        out[f"VaR_{int(a*100)}%"] = q
        out[f"CVaR_{int(a*100)}%"] = cvar
    for p in [5,25,50,75,95]:
        out[f"p{p}"] = float(np.quantile(terminal, p/100.0))
    if realized_path is not None:
        out["realized_terminal"] = float(realized_path.iloc[-1])
        out["realized_max_drawdown"] = max_drawdown(realized_path)
    return out

# --------- Plot helpers ---------
def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode()

def plot_histogram(terminal: np.ndarray, realized_terminal: Optional[float]=None) -> str:
    fig, ax = plt.subplots(figsize=(8,4))
    ax.hist(terminal, bins=80, density=True, alpha=0.7, color="navy")
    if realized_terminal is not None:
        ax.axvline(realized_terminal, color="black", linestyle="--", linewidth=2, label=f"realized: {realized_terminal:.3f}")
    ax.set_title("MC Terminal Portfolio Value Distribution")
    ax.set_xlabel("Terminal value (start=1.0)")
    ax.set_ylabel("Density")
    ax.legend()
    return fig_to_base64(fig)

def plot_bands_vs_realized(band_df: pd.DataFrame, realized: pd.Series) -> str:
    fig, ax = plt.subplots(figsize=(10,5))
    for col in ["p5","p25","p50","p75","p95"]:
        if col in band_df.columns:
            ax.plot(band_df.index, band_df[col], label=col)
    ax.plot(realized.index, realized.values, linestyle="--", color="black", linewidth=2, label="Realized")
    ax.set_title("Realized Path vs MC Percentile Bands")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio value")
    ax.legend()
    return fig_to_base64(fig)

def plot_drawdown(realized: pd.Series) -> str:
    cummax = realized.cummax()
    dd = realized / cummax - 1.0
    fig, ax = plt.subplots(figsize=(10,3))
    ax.plot(dd.index, dd.values, color="navy")
    ax.set_title("Realized Drawdown")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    return fig_to_base64(fig)

def plot_correlation_heatmap(train_returns: pd.DataFrame) -> str:
    corr = train_returns.corr()
    fig, ax = plt.subplots(figsize=(6,6))
    im = ax.imshow(corr, cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns))); ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticks(range(len(corr.columns))); ax.set_yticklabels(corr.columns)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Asset Return Correlation (train)")
    return fig_to_base64(fig)

# --------- Core analyze function used by Flask endpoint ---------
def analyze_portfolio(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    payload: {"portfolio": [{"ticker":"HDFCBANK.NS","weight":0.2}, ...], "n_paths": optional}
    """
    portfolio = payload.get("portfolio", [])
    n_paths = int(payload.get("n_paths", cfg.N_PATHS))
    end_test = cfg.END_TEST or today_str()

    # sanitize & build weight dict
    weights_dict = {}
    for item in portfolio:
        t = item.get("ticker", "").strip().upper()
        w = float(item.get("weight", 0))
        if t and w > 0:
            weights_dict[t] = w
    if not weights_dict:
        raise RuntimeError("No valid tickers/weights provided.")

    # normalize weights if they don't sum to 1
    total_w = sum(weights_dict.values())
    if not np.isclose(total_w, 1.0):
        weights_dict = {k: v / total_w for k, v in weights_dict.items()}

    tickers = list(weights_dict.keys())
    weights_arr = np.array([weights_dict[t] for t in tickers])

    # fetch once
    prices = fetch_prices(tickers, cfg.START_TRAIN, end_test)
    rets = compute_log_returns(prices)

    # train/test split for this portfolio's tickers
    train, test = split_train_test(rets[tickers], cfg.START_TRAIN, cfg.END_TRAIN, cfg.START_TEST, end_test)

    # estimate parameters
    mu_hat = train.mean().values
    cov_hat = train.cov().values

    # simulate
    n_days = len(test)
    sim_log = simulate_paths(mu_hat, cov_hat, n_days=n_days, n_paths=n_paths, seed=cfg.SEED)
    sim_port_vals = portfolio_val_paths_from_log_returns(sim_log, weights_arr)

    # realized path
    realized = realized_portfolio_path(test, weights_arr)

    # metrics
    metrics = risk_metrics(sim_port_vals, cfg.ALPHAS, realized_path=realized)

    # percentiles (bands)
    percentiles = {p: np.quantile(sim_port_vals, p/100.0, axis=1) for p in [5,25,50,75,95]}
    band_df = pd.DataFrame({f"p{p}": percentiles[p] for p in [5,25,50,75,95]}, index=realized.index)
    band_df["realized"] = realized.values

    # Save outputs (unique run id)
    run_id = uuid.uuid4().hex[:8]
    out_dir = os.path.join(cfg.OUT_DIR, run_id)
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"terminal_value": sim_port_vals[-1,:]}).to_csv(os.path.join(out_dir,"mc_terminal_distribution.csv"), index=False)
    band_df.to_csv(os.path.join(out_dir,"mc_bands_vs_realized.csv"))
    with open(os.path.join(out_dir,"summary.json"), "w") as f:
        json.dump({
            "tickers": tickers,
            "weights": weights_dict,
            "train_window": [cfg.START_TRAIN, cfg.END_TRAIN],
            "test_window": [cfg.START_TEST, end_test],
            "n_paths": n_paths,
            "terminal_metrics": metrics
        }, f, indent=2, default=float)

    # plots -> base64
    plots = {
        "histogram": plot_histogram(sim_port_vals[-1,:], realized_terminal=float(realized.iloc[-1])),
        "bands": plot_bands_vs_realized(band_df, realized),
        "drawdown": plot_drawdown(realized),
        "correlation": plot_correlation_heatmap(train)
    }

    return {
        "run_id": run_id,
        "metrics": metrics,
        "plots": plots,
        "tickers": tickers,
        "weights": weights_dict,
    }

# --------- Flask endpoints ---------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        payload = request.json or {}
        result = analyze_portfolio(payload)
        return jsonify({"success": True, "result": result})
    except Exception as e:
        # For debugging return error message (in production hide internals)
        return jsonify({"success": False, "error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
