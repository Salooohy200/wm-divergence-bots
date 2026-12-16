import os
import json
import requests
import yfinance as yf
import pandas as pd
import numpy as np

TOKEN = os.environ["TELEGRAM_TOKEN"].strip()
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"].strip()
STATE_FILE = "state.json"

SYMBOLS = {
    "EURUSD": {"ticker": "EURUSD=X", "digits": 5},
    "GBPUSD": {"ticker": "GBPUSD=X", "digits": 5},
    "XAUUSD": {"ticker": "GC=F",     "digits": 2},
}

TIMEFRAMES = ["1m", "3m", "5m"]


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def send_msg(text):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    resp = requests.post(
        url,
        data={"chat_id": CHAT_ID, "text": text},
        timeout=20,
    )
    resp.raise_for_status()


def get_ohlc(ticker, tf):
    if tf in ("1m", "3m"):
        df = yf.download(ticker, period="1d", interval="1m", progress=False, auto_adjust=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close"]].dropna()
        if tf == "3m":
            df = df.resample("3min").agg({
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
            }).dropna()
        return df.reset_index()

    df = yf.download(ticker, period="2d", interval="5m", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close"]].dropna().reset_index()


def scan_latest_swing(name, cfg, tf, state):
    df = get_ohlc(cfg["ticker"], tf)
    if df is None or len(df) < 8:
        print(f"[BOT] {name} {tf}: لا توجد بيانات كافية")
        return

    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    times = df.iloc[:, 0].astype(str).to_numpy()
    digits = cfg["digits"]

    last_closed = len(df) - 2
    for idx in range(last_closed - 1, 1, -1):
        is_high = highs[idx] > highs[idx - 1] and highs[idx] >= highs[idx + 1]
        is_low = lows[idx] < lows[idx - 1] and lows[idx] <= lows[idx + 1]

        if is_high or is_low:
            kind = "قمة (HIGH)" if is_high else "قاع (LOW)"
            price = highs[idx] if is_high else lows[idx]
            key = f"{name}_{tf}"
            sig_id = f"{key}_{kind}_{times[idx]}"

            if state.get(key) != sig_id:
                msg = (
                    f"📌 تنبيه قمة/قاع — {name} ({tf})\n"
                    f"• النوع: {kind}\n"
                    f"• السعر: {price:.{digits}f}\n"
                    f"• الوقت: {times[idx]}"
                )
                send_msg(msg)
                state[key] = sig_id
                save_state(state)
                print(f"[BOT] أُرسلت رسالة: {sig_id}")
            else:
                print(f"[BOT] {name} {tf}: نفس الإشارة السابقة ({times[idx]})")
            return

    print(f"[BOT] {name} {tf}: لا توجد قمة أو قاع واضحة")


def main():
    state = load_state()

    if not state.get("boot_verified"):
        send_msg("✅ تم تشغيل البوت بنجاح واتصاله بتيليجرام شغال.")
        state["boot_verified"] = True
        save_state(state)

    for sym, cfg in SYMBOLS.items():
        for tf in TIMEFRAMES:
            try:
                scan_latest_swing(sym, cfg, tf, state)
            except Exception as err:
                print(f"[BOT] خطأ في {sym} {tf}: {err}")


if __name__ == "__main__":
    main()
