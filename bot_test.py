import os
import json
import requests
import yfinance as yf
import pandas as pd
import numpy as np

TOKEN = os.environ["TELEGRAM_TOKEN_TEST"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
STATE_FILE = "state_test.json"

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
    r = requests.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=20)
    r.raise_for_status()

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
                "Open": "first", "High": "max", "Low": "min", "Close": "last"
            }).dropna()
        return df.reset_index()
    else:
        df = yf.download(ticker, period="2d", interval="5m", progress=False, auto_adjust=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df[["Open", "High", "Low", "Close"]].dropna().reset_index()

def scan_high_low(name, cfg, tf, state):
    df = get_ohlc(cfg["ticker"], tf)
    if df is None or len(df) < 10:
        print(f"[TEST] {name} {tf}: لا توجد بيانات كافية")
        return

    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    times = df.iloc[:, 0].astype(str).to_numpy()
    digits = cfg["digits"]

    # فحص أحدث قمة أو قاع محلية بين الشموع المغلقة (باستثناء آخر شمعة قيد التشكل)
    last_closed = len(df) - 2
    for idx in range(last_closed - 1, 1, -1):
        is_high = h[idx] > h[idx - 1] and h[idx] >= h[idx + 1]
        is_low = l[idx] < l[idx - 1] and l[idx] <= l[idx + 1]

        if is_high or is_low:
            kind = "قمة (HIGH)" if is_high else "قاع (LOW)"
            price = h[idx] if is_high else l[idx]
            sig_id = f"{name}_{tf}_{kind}_{times[idx]}"
            key = f"{name}_{tf}"

            if state.get(key) != sig_id:
                msg = (
                    f"🧪 اختبار بوت القمم والقيعان (@test_high_low_bot)\n"
                    f"• الأصل: {name} | الفريم: {tf}\n"
                    f"• النوع: {kind}\n"
                    f"• السعر: {price:.{digits}f}\n"
                    f"• الوقت: {times[idx]}"
                )
                send_msg(msg)
                state[key] = sig_id
                save_state(state)
                print(f"[TEST] أُرسلت رسالة: {sig_id}")
            else:
                print(f"[TEST] {name} {tf}: تم إرسال أحدث {kind} مسبقاً ({times[idx]})")
            return

    print(f"[TEST] {name} {tf}: لم تُرصد قمة أو قاع واضحة")

if __name__ == "__main__":
    st = load_state()
    if not st.get("_STARTED_"):
        send_msg("✅ بوت الاختبار (@test_high_low_bot) متصل ويعمل الآن.")
        st["_STARTED_"] = True
        save_state(st)

    for sym, cfg in SYMBOLS.items():
        for tf in TIMEFRAMES:
            try:
                scan_high_low(sym, cfg, tf, st)
            except Exception as e:
                print(f"[TEST] خطأ في {sym} {tf}: {e}")
