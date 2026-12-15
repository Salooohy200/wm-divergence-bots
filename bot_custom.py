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

TOKEN = os.environ["TELEGRAM_TOKEN_CUSTOM"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
STATE_FILE = "state_custom.json"

SYMBOLS = {
    "EURUSD": {"ticker": "EURUSD=X", "pip": 0.0001, "min_pips": {"1m": 3.0, "3m": 4.0, "5m": 5.0}},
    "GBPUSD": {"ticker": "GBPUSD=X", "pip": 0.0001, "min_pips": {"1m": 3.5, "3m": 5.0, "5m": 6.0}},
    "XAUUSD": {"ticker": "GC=F",     "pip": 0.1,    "min_pips": {"1m": 8.0, "3m": 12.0, "5m": 15.0}},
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

def is_choppy_strict(o, h, l, c, start_idx, end_idx):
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
    ax.plot(zx, zy, color="#00bcd4", linestyle="--", linewidth=2.0, marker="o", markersize=5, zorder=5)

    x0, x1 = sig["i1"], end + 2
    ax.hlines(sig["entry"], x0, x1, colors="#ffeb3b", linestyles="-", linewidth=1.3, label="Entry (Neckline)")
    ax.hlines(sig["sl"], x0, x1, colors="#ff1744", linestyles=":", linewidth=1.4, label="SL (1.8)")
    ax.hlines(sig["tp1"], x0, x1, colors="#00e676", linestyles="--", linewidth=1.4, label="Target TP1 (2.25)")

    ax.set_title(title_txt, color="white", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", facecolor="#131722", labelcolor="white", fontsize=8)
    ax.tick_params(colors="#b2b5be", labelsize=8)
    ax.grid(True, color="#2a2e39", linewidth=0.5, alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)

def scan_custom_rules(name, cfg, tf, state):
    df = get_ohlc(cfg["ticker"], tf)
    if df is None or len(df) < 55:
        return

    o = df["Open"].to_numpy(dtype=float)
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    times = df.iloc[:, 0].astype(str).to_numpy()
    n = len(c)
    rsi = compute_rsi(c, 14)

    body_top = np.maximum(o, c)
    body_bot = np.minimum(o, c)
    candle_body = np.abs(c - o)
    avg_body_10 = pd.Series(candle_body).shift(1).rolling(10).mean().to_numpy()
    pip = cfg["pip"]
    min_pips = cfg["min_pips"][tf]

    ib = n - 2
    if ib < 45 or np.isnan(avg_body_10[ib]) or np.isnan(rsi[ib]):
        return

    raw_troughs = np.flatnonzero(
        (body_bot[2:-2] <= body_bot[1:-3]) & (body_bot[2:-2] <= body_bot[:-4]) &
        (body_bot[2:-2] <= body_bot[3:-1]) & (body_bot[2:-2] <= body_bot[4:])
    ) + 2
    raw_peaks = np.flatnonzero(
        (body_top[2:-2] >= body_top[1:-3]) & (body_top[2:-2] >= body_top[:-4]) &
        (body_top[2:-2] >= body_top[3:-1]) & (body_top[2:-2] >= body_top[4:])
    ) + 2

    key_state = f"{name}_{tf}"

    # 1) نموذج W (شراء) المفلتر
    t_cand = raw_troughs[(raw_troughs >= ib - 14) & (raw_troughs <= ib - 2)]
    if len(t_cand) >= 2:
        i1, i2 = t_cand[-2], t_cand[-1]
        val1, val2 = body_bot[i1], body_bot[i2]
        if (i2 - i1) >= 2 and val2 <= val1 + 0.2 * pip and rsi[i2] > rsi[i1]:
            win_t = raw_troughs[(raw_troughs >= i1 - 25) & (raw_troughs <= i2)]
            two_low = sorted([body_bot[x] for x in win_t])[:2]
            prior_t = raw_troughs[(raw_troughs >= i1 - 25) & (raw_troughs < i1)]
            if len(two_low) == 2 and val1 <= two_low[1] and val2 <= two_low[1] and np.sum(body_bot[prior_t] < max(val1, val2)) < 2:
                mids = [im for im in range(i1 + 1, i2) if body_top[im] > max(val1, val2)]
                if mids:
                    im = max(mids, key=lambda x: body_top[x])
                    p0_top, mid_wick_h = body_top[im], h[im]
                    p1_bot = min(val1, val2)
                    fib_rng = p1_bot - p0_top
                    rng_pips = abs(fib_rng) / pip

                    main_low = np.min(body_bot[max(0, i1-40):i1+1])
                    main_high = np.max(body_top[max(0, i1-40):i1])
                    mid_50 = main_low + 0.5 * (main_high - main_low)

                    if (rng_pips >= min_pips and p0_top <= mid_50 and
                        not is_choppy_strict(o, h, l, c, i1, ib) and
                        c[ib] > mid_wick_h and c[ib] > o[ib] and
                        candle_body[ib] >= 1.15 * avg_body_10[ib] and
                        (c[ib] - mid_wick_h) >= 0.5 * pip):
                        sig_id = f"{key_state}_BUY_{times[ib]}"
                        if state.get(key_state) != sig_id:
                            sig = {
                                "i1": i1, "im": im, "i2": i2, "ib": ib,
                                "y1": val1, "p0": p0_top, "y2": val2,
                                "entry": mid_wick_h,
                                "sl": p0_top + 1.8 * fib_rng,
                                "tp1": p0_top + (-2.25) * fib_rng,
                            }
                            render_chart(df, sig, f"[PRO FILTER] {name} {tf} | W (BUY) | Fib={rng_pips:.1f}p", "custom_alert.png")
                            msg = (
                                f"🎯 **تنبيه الاستراتيجية المفلترة — شراء W ({name} | {tf})**\n"
                                f"• وقت الكسر: `{times[ib]}`\n"
                                f"• مدى الفيبو (يتجاوز السبريد): `{rng_pips:.1f}` نقطة\n"
                                f"• الدايفرجنس RSI: `{rsi[i1]:.1f} -> {rsi[i2]:.1f}`\n"
                                f"• منطقة الدخول (إعادة اختبار): `{sig['entry']:.5f}`\n"
                                f"• وقف الخسارة (1.8): `{sig['sl']:.5f}`\n"
                                f"• الهدف المعتمد TP1: `{sig['tp1']:.5f}`"
                            )
                            send_photo(msg, "custom_alert.png")
                            state[key_state] = sig_id
                            save_state(state)
                            return

    # 2) نموذج M (بيع) المفلتر
    p_cand = raw_peaks[(raw_peaks >= ib - 14) & (raw_peaks <= ib - 2)]
    if len(p_cand) >= 2:
        i1, i2 = p_cand[-2], p_cand[-1]
        val1, val2 = body_top[i1], body_top[i2]
        if (i2 - i1) >= 2 and val2 >= val1 - 0.2 * pip and rsi[i2] < rsi[i1]:
            win_p = raw_peaks[(raw_peaks >= i1 - 25) & (raw_peaks <= i2)]
            two_high = sorted([body_top[x] for x in win_p], reverse=True)[:2]
            prior_p = raw_peaks[(raw_peaks >= i1 - 25) & (raw_peaks < i1)]
            if len(two_high) == 2 and val1 >= two_high[1] and val2 >= two_high[1] and np.sum(body_top[prior_p] > min(val1, val2)) < 2:
                mids = [im for im in range(i1 + 1, i2) if body_bot[im] < min(val1, val2)]
                if mids:
                    im = min(mids, key=lambda x: body_bot[x])
                    p0_bot, mid_wick_l = body_bot[im], l[im]
                    p1_top = max(val1, val2)
                    fib_rng = p1_top - p0_bot
                    rng_pips = abs(fib_rng) / pip

                    main_high = np.max(body_top[max(0, i1-40):i1+1])
                    main_low = np.min(body_bot[max(0, i1-40):i1])
                    mid_50 = main_low + 0.5 * (main_high - main_low)

                    if (rng_pips >= min_pips and p0_bot >= mid_50 and
                        not is_choppy_strict(o, h, l, c, i1, ib) and
                        c[ib] < mid_wick_l and c[ib] < o[ib] and
                        candle_body[ib] >= 1.15 * avg_body_10[ib] and
                        (mid_wick_l - c[ib]) >= 0.5 * pip):
                        sig_id = f"{key_state}_SELL_{times[ib]}"
                        if state.get(key_state) != sig_id:
                            sig = {
                                "i1": i1, "im": im, "i2": i2, "ib": ib,
                                "y1": val1, "p0": p0_bot, "y2": val2,
                                "entry": mid_wick_l,
                                "sl": p0_bot + 1.8 * fib_rng,
                                "tp1": p0_bot + (-2.25) * fib_rng,
                            }
                            render_chart(df, sig, f"[PRO FILTER] {name} {tf} | M (SELL) | Fib={rng_pips:.1f}p", "custom_alert.png")
                            msg = (
                                f"🎯 **تنبيه الاستراتيجية المفلترة — بيع M ({name} | {tf})**\n"
                                f"• وقت الكسر: `{times[ib]}`\n"
                                f"• مدى الفيبو (يتجاوز السبريد): `{rng_pips:.1f}` نقطة\n"
                                f"• الدايفرجنس RSI: `{rsi[i1]:.1f} -> {rsi[i2]:.1f}`\n"
                                f"• منطقة الدخول (إعادة اختبار): `{sig['entry']:.5f}`\n"
                                f"• وقف الخسارة (1.8): `{sig['sl']:.5f}`\n"
                                f"• الهدف المعتمد TP1: `{sig['tp1']:.5f}`"
                            )
                            send_photo(msg, "custom_alert.png")
                            state[key_state] = sig_id
                            save_state(state)

if __name__ == "__main__":
    st = load_state()
    for sym, cfg in SYMBOLS.items():
        for tf in TIMEFRAMES:
            try:
                scan_custom_rules(sym, cfg, tf, st)
            except Exception as e:
                print(f"Custom Bot Error {sym} {tf}: {e}")
