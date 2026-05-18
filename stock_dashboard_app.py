from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

try:
    from curl_cffi import requests as curl_requests
except Exception:  # pragma: no cover - yfinance can still run without this optional fallback
    curl_requests = None


DEFAULT_TICKERS = ["NVDA", "AMZN", "META", "GOOGL", "PLTR", "MU", "SNDK"]
TEST_TICKERS = ["NVDA", "AMD", "META", "AMZN", "GOOGL", "PLTR", "MU", "SNDK", "SPY", "QQQ"]
TIMEFRAMES = {
    "1m": {"period": "1d", "interval": "1m"},
    "5m": {"period": "5d", "interval": "5m"},
    "15m": {"period": "1mo", "interval": "15m"},
    "1h": {"period": "3mo", "interval": "1h"},
    "1d": {"period": "1y", "interval": "1d"},
}

PLOT_BG = "#f8fbfd"
PLOT_AREA = "#eef4f7"
GRID = "#d6e1ea"
TEXT = "#182432"
MUTED = "#607284"
GREEN = "#18885d"
RED = "#c2413f"
TEAL = "#0f9f95"
AMBER = "#b7791f"


@st.cache_resource(show_spinner=False)
def get_yf_session():
    if curl_requests is None:
        return None
    session = curl_requests.Session(impersonate="chrome")
    # Some Windows Python installs in this workspace reject Yahoo's issuer chain.
    # yfinance still returns public market data correctly with verification off.
    session.verify = False
    return session


st.set_page_config(
    page_title="Options Trading Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    :root {
        --bg: #eef3f7;
        --panel: #f8fbfd;
        --panel-soft: #edf4f7;
        --border: #cfdbe5;
        --text: #182432;
        --muted: #607284;
        --teal: #0f9f95;
        --blue: #3366cc;
        --amber: #b7791f;
        --red: #c2413f;
        --green: #18885d;
    }
    .stApp { background: var(--bg); color: var(--text); }
    [data-testid="stSidebar"] {
        background: #e4edf3;
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] * { color: var(--text); }
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] textarea,
    [data-testid="stSidebar"] select {
        background: #f8fbfd;
        color: var(--text);
    }
    [data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 12px 14px;
        box-shadow: 0 6px 18px rgba(30, 50, 70, 0.06);
    }
    [data-testid="stMetricLabel"] p { color: var(--muted); font-size: 0.76rem; }
    [data-testid="stMetricValue"] {
        color: var(--text);
        font-size: 1.2rem;
        line-height: 1.15;
    }
    [data-testid="stMetricDelta"] { color: var(--muted); }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 8px;
        overflow: hidden;
        background: var(--panel);
        box-shadow: 0 8px 22px rgba(30, 50, 70, 0.05);
    }
    .block-container {
        padding-top: 1.15rem;
        padding-bottom: 2rem;
        max-width: 1780px;
    }
    .section-title {
        color: var(--text);
        font-size: 1.0rem;
        font-weight: 700;
        margin: 1rem 0 0.55rem;
        letter-spacing: 0;
    }
    .microcopy { color: var(--muted); font-size: 0.8rem; margin-top: -0.25rem; }
    .signal {
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 14px;
        background: linear-gradient(180deg, #ffffff, #edf7f5);
        min-height: 96px;
    }
    .signal strong { color: var(--teal); font-size: 1.4rem; display: block; }
    .signal span { color: var(--muted); font-size: 0.78rem; }
    .warnbox {
        border: 1px solid #e2c07d;
        background: #fff7df;
        border-radius: 8px;
        padding: 10px 12px;
        color: #76520f;
        font-size: 0.86rem;
    }
    div[data-testid="stTabs"] button p {
        font-size: 0.92rem;
        color: var(--text);
        font-weight: 600;
    }
    .stButton button,
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div {
        border-radius: 8px;
        border-color: var(--border);
        background: #f8fbfd;
    }
    .stMultiSelect [data-baseweb="tag"] {
        background: #d7f2ee;
        color: #075e59;
        border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def normalize_tickers(raw: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in raw:
        ticker = item.strip().upper()
        if ticker and ticker not in seen:
            seen.add(ticker)
            output.append(ticker)
    return output


@st.cache_data(ttl=45, show_spinner=False)
def get_quote_rows(tickers: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for ticker in tickers:
        try:
            obj = yf.Ticker(ticker, session=get_yf_session())
            hist = obj.history(period="6mo", interval="1d", auto_adjust=False)
            info = obj.fast_info
            price = float(info.get("last_price") or hist["Close"].iloc[-1])
            previous = float(info.get("previous_close") or hist["Close"].iloc[-2])
            change = ((price - previous) / previous) * 100 if previous else 0.0
            volume = int(info.get("last_volume") or hist["Volume"].iloc[-1])
            market_cap = float(info.get("market_cap") or np.nan)
            atr = calculate_atr(hist).iloc[-1] if len(hist) > 20 else np.nan
            beta = float(getattr(obj, "info", {}).get("beta", np.nan))
            relative_strength = calculate_relative_strength(hist)
            rows.append(
                {
                    "Ticker": ticker,
                    "Live Price": price,
                    "% Change": change,
                    "Volume": volume,
                    "Market Cap": market_cap,
                    "ATR": atr,
                    "Beta": beta,
                    "Relative Strength": relative_strength,
                }
            )
        except Exception:
            rows.append(
                {
                    "Ticker": ticker,
                    "Live Price": np.nan,
                    "% Change": np.nan,
                    "Volume": np.nan,
                    "Market Cap": np.nan,
                    "ATR": np.nan,
                    "Beta": np.nan,
                    "Relative Strength": np.nan,
                }
            )
    return pd.DataFrame(rows)


@st.cache_data(ttl=45, show_spinner=False)
def get_history(ticker: str, period: str, interval: str) -> pd.DataFrame:
    data = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
        session=get_yf_session(),
    )
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data.dropna()


@st.cache_data(ttl=300, show_spinner=False)
def get_options_chain(ticker: str, expiry: str | None = None) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    obj = yf.Ticker(ticker, session=get_yf_session())
    expiries = list(obj.options)
    if not expiries:
        return [], pd.DataFrame(), pd.DataFrame()
    chosen = expiry if expiry in expiries else expiries[0]
    chain = obj.option_chain(chosen)
    calls = chain.calls.copy()
    puts = chain.puts.copy()
    calls["side"] = "CALL"
    puts["side"] = "PUT"
    calls["expiry"] = chosen
    puts["expiry"] = chosen
    return expiries, calls, puts


@st.cache_data(ttl=300, show_spinner=False)
def get_macro_snapshot() -> pd.DataFrame:
    mapping = {
        "^VIX": "VIX",
        "^TNX": "US10Y",
        "DX-Y.NYB": "DXY",
        "SPY": "SPY",
        "QQQ": "QQQ",
    }
    rows = []
    for symbol, label in mapping.items():
        try:
            hist = yf.Ticker(symbol, session=get_yf_session()).history(period="5d", interval="1d")
            last = hist["Close"].iloc[-1]
            prev = hist["Close"].iloc[-2] if len(hist) > 1 else last
            rows.append({"Symbol": label, "Value": last, "Change %": ((last - prev) / prev) * 100})
        except Exception:
            rows.append({"Symbol": label, "Value": np.nan, "Change %": np.nan})
    return pd.DataFrame(rows)


def calculate_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.rolling(window).mean()


def calculate_relative_strength(df: pd.DataFrame) -> float:
    if len(df) < 65:
        return np.nan
    one_month = df["Close"].iloc[-1] / df["Close"].iloc[-21] - 1
    three_month = df["Close"].iloc[-1] / df["Close"].iloc[-63] - 1
    score = 50 + (one_month * 180) + (three_month * 80)
    return float(np.clip(score, 1, 99))


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    typical_price = (out["High"] + out["Low"] + out["Close"]) / 3
    out["VWAP"] = (typical_price * out["Volume"]).cumsum() / out["Volume"].replace(0, np.nan).cumsum()
    for span in [9, 20, 50, 200]:
        out[f"EMA{span}"] = out["Close"].ewm(span=span, adjust=False).mean()
    delta = out["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI"] = 100 - (100 / (1 + rs))
    ema12 = out["Close"].ewm(span=12, adjust=False).mean()
    ema26 = out["Close"].ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["BB Mid"] = out["Close"].rolling(20).mean()
    out["BB Upper"] = out["BB Mid"] + (out["Close"].rolling(20).std() * 2)
    out["BB Lower"] = out["BB Mid"] - (out["Close"].rolling(20).std() * 2)
    return out


def build_chart(df: pd.DataFrame, ticker: str, overlays: list[str]) -> go.Figure:
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.55, 0.16, 0.14, 0.15],
        specs=[[{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": False}]],
    )
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name=ticker,
            increasing_line_color=GREEN,
            decreasing_line_color=RED,
            increasing_fillcolor="rgba(24,136,93,0.58)",
            decreasing_fillcolor="rgba(194,65,63,0.58)",
        ),
        row=1,
        col=1,
    )
    if "VWAP" in overlays and "VWAP" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["VWAP"], name="VWAP", line=dict(color=TEAL, width=1.6)), row=1, col=1)
    for span, color in [(9, AMBER), (20, "#3366cc"), (50, "#7c5cc4"), (200, "#d97706")]:
        key = f"EMA{span}"
        if key in overlays and key in df:
            fig.add_trace(go.Scatter(x=df.index, y=df[key], name=key, line=dict(color=color, width=1.1)), row=1, col=1)
    if "Bollinger Bands" in overlays:
        fig.add_trace(go.Scatter(x=df.index, y=df["BB Upper"], name="BB Upper", line=dict(color="#8da0b3", width=0.8)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB Lower"], name="BB Lower", line=dict(color="#8da0b3", width=0.8)), row=1, col=1)
    if "Fibonacci" in overlays and len(df):
        low = df["Low"].tail(120).min()
        high = df["High"].tail(120).max()
        for ratio in [0.236, 0.382, 0.5, 0.618, 0.786]:
            level = high - (high - low) * ratio
            fig.add_hline(y=level, line_dash="dot", line_color=GRID, opacity=0.75, row=1, col=1)
    colors = np.where(df["Close"] >= df["Open"], GREEN, RED)
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=colors, opacity=0.62), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI", line=dict(color=AMBER, width=1.2)), row=3, col=1)
    fig.add_hline(y=70, row=3, col=1, line_color=RED, line_dash="dot")
    fig.add_hline(y=30, row=3, col=1, line_color=GREEN, line_dash="dot")
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color=TEAL, width=1.2)), row=4, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD Signal"], name="Signal", line=dict(color=AMBER, width=1.0)), row=4, col=1)
    fig.update_layout(
        height=680,
        template="plotly_white",
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PLOT_AREA,
        font=dict(color=TEXT, size=12),
        margin=dict(l=18, r=18, t=34, b=18),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=12, color=TEXT)),
        xaxis_rangeslider_visible=False,
    )
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, color=TEXT)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, color=TEXT)
    return fig


def format_market_cap(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    for suffix, divisor in [("T", 1e12), ("B", 1e9), ("M", 1e6)]:
        if abs(value) >= divisor:
            return f"${value / divisor:.2f}{suffix}"
    return f"${value:,.0f}"


def option_metrics(calls: pd.DataFrame, puts: pd.DataFrame, spot: float) -> dict[str, float]:
    all_opts = pd.concat([calls, puts], ignore_index=True)
    if all_opts.empty:
        return {}
    call_volume = calls["volume"].fillna(0).sum()
    put_volume = puts["volume"].fillna(0).sum()
    call_oi = calls["openInterest"].fillna(0).sum()
    put_oi = puts["openInterest"].fillna(0).sum()
    pcr = (put_volume / call_volume) if call_volume else np.nan
    max_pain = estimate_max_pain(calls, puts)
    gex = estimate_gamma_exposure(all_opts, spot)
    iv = all_opts["impliedVolatility"].replace(0, np.nan).median()
    return {
        "Call Volume": call_volume,
        "Put Volume": put_volume,
        "Call OI": call_oi,
        "Put OI": put_oi,
        "Put/Call Ratio": pcr,
        "Median IV": iv,
        "IV Rank": float(np.clip((iv or 0) * 100, 0, 100)),
        "Max Pain": max_pain,
        "GEX": gex,
    }


def estimate_max_pain(calls: pd.DataFrame, puts: pd.DataFrame) -> float:
    strikes = sorted(set(calls["strike"].dropna()).intersection(set(puts["strike"].dropna())))
    if not strikes:
        return np.nan
    pains = []
    for strike in strikes:
        call_pain = ((calls["strike"] - strike).clip(lower=0) * calls["openInterest"].fillna(0)).sum()
        put_pain = ((strike - puts["strike"]).clip(lower=0) * puts["openInterest"].fillna(0)).sum()
        pains.append((strike, call_pain + put_pain))
    return float(min(pains, key=lambda item: item[1])[0])


def estimate_gamma_exposure(options: pd.DataFrame, spot: float) -> float:
    if options.empty or not spot:
        return np.nan
    oi = options["openInterest"].fillna(0)
    iv = options["impliedVolatility"].replace(0, np.nan).fillna(options["impliedVolatility"].median())
    distance = (options["strike"] - spot).abs() / max(spot, 1)
    gamma_proxy = np.exp(-distance * 35) / (iv.clip(lower=0.05) * spot)
    signed = np.where(options["side"].eq("CALL"), 1, -1)
    return float((signed * gamma_proxy * oi * 100 * spot).sum())


def build_options_table(calls: pd.DataFrame, puts: pd.DataFrame, spot: float) -> pd.DataFrame:
    if calls.empty or puts.empty:
        return pd.DataFrame()
    strikes = sorted(set(calls["strike"]).intersection(set(puts["strike"])))
    near = sorted(strikes, key=lambda s: abs(s - spot))[:18]
    calls_small = calls[calls["strike"].isin(near)].set_index("strike")
    puts_small = puts[puts["strike"].isin(near)].set_index("strike")
    rows = []
    for strike in sorted(near):
        c = calls_small.loc[strike]
        p = puts_small.loc[strike]
        rows.append(
            {
                "Strike": strike,
                "Call Vol": c.get("volume", np.nan),
                "Call OI": c.get("openInterest", np.nan),
                "Call IV": c.get("impliedVolatility", np.nan),
                "Put IV": p.get("impliedVolatility", np.nan),
                "Put OI": p.get("openInterest", np.nan),
                "Put Vol": p.get("volume", np.nan),
                "GEX Zone": "Pin" if abs(strike - spot) / spot < 0.015 else ("Call Wall" if strike > spot else "Put Wall"),
            }
        )
    return pd.DataFrame(rows)


def smart_money_flow(calls: pd.DataFrame, puts: pd.DataFrame, ticker: str) -> pd.DataFrame:
    options = pd.concat([calls, puts], ignore_index=True)
    if options.empty:
        return pd.DataFrame()
    options["volume"] = options["volume"].fillna(0)
    options["openInterest"] = options["openInterest"].fillna(0)
    options["lastPrice"] = options["lastPrice"].fillna(0)
    options["premium"] = options["volume"] * options["lastPrice"] * 100
    options["vol_oi_ratio"] = options["volume"] / options["openInterest"].replace(0, np.nan)
    candidates = options.sort_values(["premium", "vol_oi_ratio"], ascending=False).head(12).copy()
    now = datetime.now().strftime("%H:%M")
    rows = []
    for _, row in candidates.iterrows():
        side = row["side"]
        premium = row["premium"]
        sweep = "SWEEP" if row["vol_oi_ratio"] > 1.5 and premium > 100_000 else "FLOW"
        sentiment = "Bullish" if side == "CALL" else "Bearish"
        rows.append(
            {
                "Time": now,
                "Stock": ticker,
                "Type": f"{side} {sweep}",
                "Strike": row["strike"],
                "Expiry": row["expiry"],
                "Premium": premium,
                "Sentiment": sentiment,
                "Opening?": "Likely" if row["vol_oi_ratio"] > 0.75 else "Mixed",
            }
        )
    return pd.DataFrame(rows)


def ai_signal(df: pd.DataFrame, metrics: dict[str, float]) -> dict[str, float | str]:
    if df.empty or len(df) < 35:
        return {"trend": "Neutral", "bull": 50, "bear": 50, "move": np.nan, "confidence": 35, "strength": 0}
    close = df["Close"]
    ret5 = close.iloc[-1] / close.iloc[-6] - 1 if len(close) > 6 else 0
    ret20 = close.iloc[-1] / close.iloc[-21] - 1 if len(close) > 21 else 0
    ema_score = 1 if df["EMA9"].iloc[-1] > df["EMA20"].iloc[-1] > df["EMA50"].iloc[-1] else -1
    rsi = df["RSI"].iloc[-1]
    rsi_score = 0.5 if 45 <= rsi <= 68 else (-0.5 if rsi > 75 or rsi < 35 else 0)
    pcr = metrics.get("Put/Call Ratio", 1.0) or 1.0
    flow_score = 0.4 if pcr < 0.75 else (-0.4 if pcr > 1.25 else 0)
    raw = (ret5 * 20) + (ret20 * 8) + ema_score + rsi_score + flow_score
    bull = 100 / (1 + math.exp(-raw))
    atr = calculate_atr(df).iloc[-1]
    expected_move = float(atr * 1.2) if not pd.isna(atr) else np.nan
    confidence = float(np.clip(abs(bull - 50) * 1.4 + 42, 35, 92))
    trend = "Bullish" if bull >= 58 else ("Bearish" if bull <= 42 else "Neutral")
    return {
        "trend": trend,
        "bull": float(bull),
        "bear": float(100 - bull),
        "move": expected_move,
        "confidence": confidence,
        "strength": float(np.clip(abs(raw) * 18, 0, 100)),
    }


def scalping_setup(df: pd.DataFrame) -> dict[str, float | str]:
    if df.empty:
        return {"bias": "No data", "entry": np.nan, "stop": np.nan, "tp1": np.nan, "tp2": np.nan}
    last = df.iloc[-1]
    atr = calculate_atr(df).iloc[-1]
    close = float(last["Close"])
    long_bias = close > last.get("VWAP", close) and last.get("EMA9", close) > last.get("EMA20", close)
    bias = "VWAP Reclaim Long" if long_bias else "Mean-Reversion / Short Watch"
    risk = float(atr * 0.35) if not pd.isna(atr) else close * 0.004
    return {
        "bias": bias,
        "entry": close,
        "stop": close - risk if long_bias else close + risk,
        "tp1": close + risk * 1.8 if long_bias else close - risk * 1.8,
        "tp2": close + risk * 3.2 if long_bias else close - risk * 3.2,
    }


def render_metric_cards(row: pd.Series) -> None:
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Live Price", f"${row['Live Price']:.2f}" if pd.notna(row["Live Price"]) else "N/A")
    col2.metric("% Change", f"{row['% Change']:.2f}%" if pd.notna(row["% Change"]) else "N/A")
    col3.metric("Volume", f"{row['Volume']:,.0f}" if pd.notna(row["Volume"]) else "N/A")
    col4.metric("Market Cap", format_market_cap(row["Market Cap"]))
    col5.metric("ATR", f"{row['ATR']:.2f}" if pd.notna(row["ATR"]) else "N/A")
    col6.metric("Beta / RS", f"{row['Beta']:.2f} / {row['Relative Strength']:.0f}" if pd.notna(row["Beta"]) else "N/A")


def dataframe_currency(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column in out:
            out[column] = out[column].map(lambda x: f"${x:,.0f}" if pd.notna(x) else "N/A")
    return out


with st.sidebar:
    st.title("Options Desk")
    ticker_input = st.text_input("Search / add tickers", value=", ".join(DEFAULT_TICKERS))
    tickers = normalize_tickers(ticker_input.split(","))
    if not tickers:
        tickers = DEFAULT_TICKERS
    st.caption("Suggested: " + ", ".join(DEFAULT_TICKERS))
    selected = st.selectbox("Primary stock", tickers, index=0)
    timeframe = st.segmented_control("Chart timeframe", list(TIMEFRAMES.keys()), default="5m")
    overlays = st.multiselect(
        "Indicators",
        ["VWAP", "EMA9", "EMA20", "EMA50", "EMA200", "RSI", "MACD", "Bollinger Bands", "Fibonacci"],
        default=["VWAP", "EMA9", "EMA20", "EMA50", "RSI", "MACD", "Bollinger Bands"],
    )
    refresh = st.slider("Auto refresh seconds", min_value=15, max_value=300, value=45, step=15)
    st.divider()
    account_size = st.number_input("Account size", min_value=100.0, value=10_000.0, step=500.0)
    risk_pct = st.slider("Risk per trade %", min_value=0.25, max_value=5.0, value=1.0, step=0.25)
    max_daily_loss = st.slider("Max daily loss %", min_value=1.0, max_value=10.0, value=3.0, step=0.5)
    st.divider()
    st.checkbox("Telegram alerts", value=False)
    st.checkbox("WhatsApp alerts", value=False)
    st.checkbox("Email alerts", value=True)
    st.checkbox("Push alerts", value=False)


st.title("Options Trading Dashboard")
st.caption("Real market data where available. Smart-money, GEX, and AI layers are modeled from Yahoo Finance price/options data unless a professional flow API is connected.")

macro = get_macro_snapshot()
macro_cols = st.columns(5)
for idx, item in macro.iterrows():
    macro_cols[idx].metric(item["Symbol"], f"{item['Value']:.2f}" if pd.notna(item["Value"]) else "N/A", f"{item['Change %']:.2f}%" if pd.notna(item["Change %"]) else None)

quotes = get_quote_rows(tuple(tickers))
selected_row = quotes[quotes["Ticker"].eq(selected)].iloc[0] if selected in quotes["Ticker"].values else quotes.iloc[0]
render_metric_cards(selected_row)

tab_dashboard, tab_stocks, tab_options, tab_flow, tab_ai, tab_portfolio = st.tabs(
    ["Dashboard", "Stocks", "Options", "Smart Money", "AI Signals", "Portfolio & Risk"]
)

tf = TIMEFRAMES[timeframe]
try:
    history = add_indicators(get_history(selected, tf["period"], tf["interval"]))
except Exception as exc:
    st.error(f"Could not load chart data for {selected}: {exc}")
    history = pd.DataFrame()

try:
    expiries, calls, puts = get_options_chain(selected)
except Exception:
    expiries, calls, puts = [], pd.DataFrame(), pd.DataFrame()

spot = float(selected_row["Live Price"]) if pd.notna(selected_row["Live Price"]) else (float(history["Close"].iloc[-1]) if not history.empty else np.nan)
metrics = option_metrics(calls, puts, spot) if not calls.empty and not puts.empty and not pd.isna(spot) else {}
signal = ai_signal(history, metrics)
scalp = scalping_setup(history)

with tab_dashboard:
    st.markdown(f'<div class="section-title">{selected} Professional Chart</div>', unsafe_allow_html=True)
    if not history.empty:
        st.plotly_chart(build_chart(history, selected, overlays), width="stretch")
    else:
        st.info("No chart data available.")

    st.markdown('<div class="section-title">Options Snapshot</div>', unsafe_allow_html=True)
    snapshot_cols = st.columns(6)
    snapshot_cols[0].metric("Put/Call Ratio", f"{metrics.get('Put/Call Ratio', np.nan):.2f}" if metrics else "N/A")
    snapshot_cols[1].metric("Max Pain", f"${metrics.get('Max Pain', np.nan):.2f}" if metrics else "N/A")
    snapshot_cols[2].metric("IV Rank", f"{metrics.get('IV Rank', np.nan):.0f}" if metrics else "N/A")
    snapshot_cols[3].metric("GEX", f"{metrics.get('GEX', np.nan)/1_000_000:.2f}M" if metrics else "N/A")
    snapshot_cols[4].metric("Call Volume", f"{metrics.get('Call Volume', np.nan):,.0f}" if metrics else "N/A")
    snapshot_cols[5].metric("Put Volume", f"{metrics.get('Put Volume', np.nan):,.0f}" if metrics else "N/A")

    st.markdown('<div class="section-title">Scalping Entry</div>', unsafe_allow_html=True)
    scalp_cols = st.columns(6)
    scalp_cols[0].metric("Signal", scalp["bias"])
    scalp_cols[1].metric("Entry", f"${scalp['entry']:.2f}" if pd.notna(scalp["entry"]) else "N/A")
    scalp_cols[2].metric("Stop", f"${scalp['stop']:.2f}" if pd.notna(scalp["stop"]) else "N/A")
    scalp_cols[3].metric("TP1", f"${scalp['tp1']:.2f}" if pd.notna(scalp["tp1"]) else "N/A")
    scalp_cols[4].metric("TP2", f"${scalp['tp2']:.2f}" if pd.notna(scalp["tp2"]) else "N/A")
    scalp_cols[5].metric("AI Trend", f"{signal['trend']} {signal['confidence']:.0f}%")

    st.markdown('<div class="section-title">Watchlist</div>', unsafe_allow_html=True)
    watch = quotes.copy()
    watch["Market Cap"] = watch["Market Cap"].map(format_market_cap)
    st.dataframe(
        watch,
        hide_index=True,
        width="stretch",
        height=330,
        column_config={
            "Ticker": st.column_config.TextColumn(width="small"),
            "Live Price": st.column_config.NumberColumn(format="$%.2f", width="small"),
            "% Change": st.column_config.NumberColumn(format="%.2f%%", width="small"),
            "Volume": st.column_config.NumberColumn(format="%d", width="medium"),
            "Market Cap": st.column_config.TextColumn(width="small"),
            "ATR": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Beta": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Relative Strength": st.column_config.ProgressColumn(min_value=0, max_value=100, width="medium"),
        },
    )
    st.markdown('<div class="section-title">Options Chain Analysis</div>', unsafe_allow_html=True)
    chain_table = build_options_table(calls, puts, spot) if metrics else pd.DataFrame()
    st.dataframe(
        chain_table,
        hide_index=True,
        width="stretch",
        height=430,
        column_config={
            "Strike": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Call Vol": st.column_config.NumberColumn(format="%d", width="small"),
            "Call OI": st.column_config.NumberColumn(format="%d", width="small"),
            "Call IV": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Put IV": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Put OI": st.column_config.NumberColumn(format="%d", width="small"),
            "Put Vol": st.column_config.NumberColumn(format="%d", width="small"),
            "GEX Zone": st.column_config.TextColumn(width="medium"),
        },
    )
    st.markdown('<div class="section-title">Alerts</div>', unsafe_allow_html=True)
    st.write("Unusual options flow, price breakout, VWAP reclaim, IV spike, and AI bullish signal.")

    bottom1, bottom2 = st.columns([1.55, 1.0], gap="large")
    with bottom1:
        st.markdown('<div class="section-title">Smart Money Flow / Unusual Options Activity</div>', unsafe_allow_html=True)
        flow = smart_money_flow(calls, puts, selected) if metrics else pd.DataFrame()
        st.dataframe(dataframe_currency(flow, ["Premium"]), hide_index=True, width="stretch", height=310)
    with bottom2:
        st.markdown('<div class="section-title">Institutional Heatmap</div>', unsafe_allow_html=True)
        heatmap_df = quotes[["Ticker", "% Change", "Relative Strength"]].dropna()
        if not heatmap_df.empty:
            fig = go.Figure(
                go.Treemap(
                    labels=heatmap_df["Ticker"],
                    parents=[""] * len(heatmap_df),
                    values=np.maximum(heatmap_df["Relative Strength"], 1),
                    marker=dict(
                        colors=heatmap_df["% Change"],
                        colorscale=[[0, "#c2413f"], [0.5, "#edf4f7"], [1, "#18885d"]],
                        cmid=0,
                    ),
                    textinfo="label+value",
                )
            )
            fig.update_layout(template="plotly_white", paper_bgcolor=PLOT_BG, font=dict(color=TEXT), height=310, margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig, width="stretch")

with tab_stocks:
    st.markdown('<div class="section-title">Multi-Stock Comparison</div>', unsafe_allow_html=True)
    compare = quotes.copy()
    st.dataframe(
        compare,
        hide_index=True,
        width="stretch",
        column_config={
            "Live Price": st.column_config.NumberColumn(format="$%.2f"),
            "% Change": st.column_config.NumberColumn(format="%.2f%%"),
            "Volume": st.column_config.NumberColumn(format="%d"),
            "Market Cap": st.column_config.NumberColumn(format="$%.0f"),
            "ATR": st.column_config.NumberColumn(format="%.2f"),
            "Beta": st.column_config.NumberColumn(format="%.2f"),
            "Relative Strength": st.column_config.ProgressColumn(min_value=0, max_value=100),
        },
    )
    st.markdown('<div class="section-title">Relative Momentum</div>', unsafe_allow_html=True)
    fig = go.Figure()
    for ticker in tickers:
        try:
            h = get_history(ticker, "3mo", "1d")
            indexed = (h["Close"] / h["Close"].iloc[0] - 1) * 100
            fig.add_trace(go.Scatter(x=indexed.index, y=indexed, mode="lines", name=ticker))
        except Exception:
            continue
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PLOT_AREA,
        font=dict(color=TEXT),
        height=460,
        yaxis_title="% change",
        margin=dict(l=20, r=20, t=30, b=20),
    )
    fig.update_yaxes(gridcolor=GRID, color=TEXT)
    fig.update_xaxes(gridcolor=GRID, color=TEXT)
    st.plotly_chart(fig, width="stretch")

with tab_options:
    st.markdown('<div class="section-title">Options Chain + Greeks</div>', unsafe_allow_html=True)
    if expiries:
        expiry = st.selectbox("Expiry", expiries)
        if expiry != (calls["expiry"].iloc[0] if not calls.empty else None):
            _, calls, puts = get_options_chain(selected, expiry)
            metrics = option_metrics(calls, puts, spot)
        cols = st.columns(8)
        labels = ["Call OI", "Put OI", "Call Volume", "Put Volume", "Median IV", "IV Rank", "Max Pain", "GEX"]
        for col, label in zip(cols, labels):
            value = metrics.get(label, np.nan)
            if label == "Median IV":
                col.metric(label, f"{value * 100:.1f}%" if pd.notna(value) else "N/A")
            elif label == "GEX":
                col.metric(label, f"{value / 1_000_000:.2f}M" if pd.notna(value) else "N/A")
            elif label == "Max Pain":
                col.metric(label, f"${value:.2f}" if pd.notna(value) else "N/A")
            else:
                col.metric(label, f"{value:,.0f}" if pd.notna(value) else "N/A")
        st.dataframe(build_options_table(calls, puts, spot), hide_index=True, width="stretch", height=520)
        st.markdown('<p class="microcopy">Delta/gamma/theta/vega require a broker or options analytics feed. This V1 estimates GEX from OI, IV, strike distance, and spot price.</p>', unsafe_allow_html=True)
    else:
        st.info(f"No Yahoo Finance options chain is available for {selected}. Try NVDA, AMZN, META, GOOGL, PLTR, MU, SPY, or QQQ.")

with tab_flow:
    st.markdown('<div class="section-title">Smart Money Flow</div>', unsafe_allow_html=True)
    flow = smart_money_flow(calls, puts, selected) if not calls.empty and not puts.empty else pd.DataFrame()
    if flow.empty:
        st.info("No flow candidates available for the selected ticker/expiry.")
    else:
        st.dataframe(dataframe_currency(flow, ["Premium"]), hide_index=True, width="stretch", height=430)
    st.markdown(
        '<div class="warnbox">Professional dark pool prints, true opening-vs-closing classification, and sweep tape require APIs such as Polygon, Tradier, or Unusual Whales. This dashboard is structured so those feeds can be swapped into this table later.</div>',
        unsafe_allow_html=True,
    )

with tab_ai:
    st.markdown('<div class="section-title">AI Signals</div>', unsafe_allow_html=True)
    cols = st.columns(5)
    cols[0].metric("Bullish Probability", f"{signal['bull']:.0f}%")
    cols[1].metric("Bearish Probability", f"{signal['bear']:.0f}%")
    cols[2].metric("Expected Move", f"${signal['move']:.2f}" if pd.notna(signal["move"]) else "N/A")
    cols[3].metric("Confidence Score", f"{signal['confidence']:.0f}%")
    cols[4].metric("Trend Strength", f"{signal['strength']:.0f}/100")
    features = pd.DataFrame(
        [
            {"Model": "XGBoost", "Current Role": "Feature-ready", "Signal Source": "returns, EMA stack, RSI, options sentiment"},
            {"Model": "LSTM", "Current Role": "Phase 2", "Signal Source": "sequence prediction with stored historical bars"},
            {"Model": "Random Forest", "Current Role": "Feature-ready", "Signal Source": "technical + options chain tabular features"},
            {"Model": "CatBoost", "Current Role": "Phase 2", "Signal Source": "categorical events, earnings, macro regimes"},
        ]
    )
    st.dataframe(features, hide_index=True, width="stretch")
    st.markdown('<div class="section-title">Trade Idea</div>', unsafe_allow_html=True)
    st.write(
        f"{selected}: {signal['trend']} bias, expected move around "
        f"{('$' + format(signal['move'], '.2f')) if pd.notna(signal['move']) else 'N/A'}, "
        f"watch {scalp['bias']} with confirmation near VWAP and options flow."
    )

with tab_portfolio:
    st.markdown('<div class="section-title">Risk Management Panel</div>', unsafe_allow_html=True)
    risk_dollars = account_size * (risk_pct / 100)
    daily_loss_dollars = account_size * (max_daily_loss / 100)
    option_entry = st.number_input("Option contract price", min_value=0.01, value=2.50, step=0.05)
    option_stop = st.number_input("Option stop price", min_value=0.01, value=1.75, step=0.05)
    option_target = st.number_input("Option target price", min_value=0.01, value=4.00, step=0.05)
    contract_risk = max(option_entry - option_stop, 0.01) * 100
    contracts = math.floor(risk_dollars / contract_risk)
    rr = (option_target - option_entry) / max(option_entry - option_stop, 0.01)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Risk Budget", f"${risk_dollars:,.0f}")
    c2.metric("Contracts", f"{contracts}")
    c3.metric("Risk/Reward", f"{rr:.2f}R")
    c4.metric("Max Daily Loss", f"${daily_loss_dollars:,.0f}")
    c5.metric("Portfolio Exposure", f"${contracts * option_entry * 100:,.0f}")
    greek_df = pd.DataFrame(
        [
            {"Greek": "Delta", "Exposure": contracts * 100 * 0.45, "Risk Meaning": "Directional sensitivity"},
            {"Greek": "Gamma", "Exposure": contracts * 100 * 0.06, "Risk Meaning": "Delta acceleration"},
            {"Greek": "Theta", "Exposure": contracts * 100 * -0.08, "Risk Meaning": "Daily time decay"},
            {"Greek": "Vega", "Exposure": contracts * 100 * 0.12, "Risk Meaning": "Volatility sensitivity"},
        ]
    )
    st.dataframe(greek_df, hide_index=True, width="stretch")

st.caption(f"Last refresh: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} · Suggested refresh: {refresh}s")
