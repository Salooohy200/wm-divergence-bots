import os
import json
import requests
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

TOKEN = os.environ["TELEGRAM_TOKEN_PDF"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
STATE_FILE = "state_pdf.json"

SYMBOLS = {
    "EURUSD": {"ticker": "EURUSD=X", "pip": 0.0001},
    "GBPUSD": {"ticker": "GBPUSD=X", "pip": 0.0001},
    "XAUUSD": {"ticker": "GC=F",     "pip": 0.1},
}

TIMEFRAMES = ["1m", "3m", "5m"]

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)

def compute_rsi(close, period=14):
    n = len(close)
    rsi = np.full(n, np.nan)
    delta = np.diff(close)
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = np.mean(gain[:period])
    avg_loss = np.mean(loss[:period])
    rsi[period] = 100.0 if avg_loss == 0 else 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
    for i in range(period, len(delta)):
        avg_gain = (avg_gain * (period - 1) + gain[i]) / period
        avg_loss = (avg_loss * (period - 1) + loss[i]) / period
        rsi[i + 1] = 100.0 if avg_loss == 0 else 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
    return rsi

def get_ohlc(ticker, tf):
    if tf in ("1m", "3m"):
        df = yf.download(ticker, period="1d", interval="1m", progress=False)
        if df is None or len(df) < 60:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        if tf == "3m":
            df = df.resample("3min").agg({
                "Open": "first", "High": "max", "Low": "min", "Close": "last"
            }).dropna()
        return df.reset_index()
    else:
        df = yf.download(ticker, period="2d", interval="5m", progress=False)
        if df is None or len(df) < 60:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df.dropna().reset_index()

def is_choppy_pdf(o, h, l, c, start_idx, end_idx):
    if end_idx <= start_idx:
        return False
    body = np.abs(c[start_idx:end_idx+1] - o[start_idx:end_idx+1])
    rng = h[start_idx:end_idx+1] - l[start_idx:end_idx+1]
    ratio = np.where(rng > 1e-9, body / rng, 0.0)
    if np.sum(ratio < 0.25) >= 2:
        return True
    dirs = np.sign(c[start_idx:end_idx+1] - o[start_idx:end_idx+1])
    dirs = dirs[dirs != 0]
    if len(dirs) >= 3 and np.sum(dirs[1:] != dirs[:-1]) >= len(dirs) - 1:
        return True
    return False

def send_photo(caption, img_path):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    with open(img_path, "rb") as photo:
        requests.post(url, data={"chat_id": CHAT_ID, "caption": caption}, files={"photo": photo}, timeout=20)

def render_chart(df, sig, title_txt, out_path):
    o, h, l, c = df["Open"].to_numpy(), df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    start = max(0, sig["i1"] - 18)
    end = len(c) - 1

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=130)
    fig.patch.set_facecolor("#131722")
    ax.set_facecolor("#1e222d")

    for x in range(start, end + 1):
        color = "#26a69a" if c[x] >= o[x] else "#ef5350"
        ax.plot([x, x], [l[x], h[x]], color=color, linewidth=1.1, zorder=2)
        b_low = min(o[x], c[x])
        b_h = max(abs(c[x] - o[x]), 1e-6)
        ax.add_patch(patches.Rectangle((x - 0.32, b_low), 0.64, b_h, facecolor=color, edgecolor=color, zorder=3))

    zx = [sig["i1"], sig["im"], sig["i2"], sig["ib"]]
    zy = [sig["y1"], sig["p0"], sig["y2"], sig["entry"]]
    ax.plot(zx, zy, color="#2962ff", linestyle="--", linewidth=2.0, marker="o", markersize=5, zorder
