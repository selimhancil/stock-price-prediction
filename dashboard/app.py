"""
FinVision — Stock Analysis Platform (English Edition)
======================================================
Professional financial dashboard.

Execution:
  streamlit run dashboard/app.py
"""

import sys
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_loader import fetch_data, create_sequences
from feature_engineering import add_all_features, get_feature_columns
from models import MODEL_REGISTRY, get_model
from utils import count_parameters

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# ═══════════════════════════════════════════════════════════════════
# User Database (demo)
# ═══════════════════════════════════════════════════════════════════

USERS_DB = {
    "admin": hashlib.sha256("admin123".encode()).hexdigest(),
    "demo": hashlib.sha256("demo".encode()).hexdigest(),
    "selim": hashlib.sha256("1234".encode()).hexdigest(),
}

USD_TRY_RATE = 34.15  # Current exchange rate (USD/TRY)


# ═══════════════════════════════════════════════════════════════════
# Page Configuration
# ═══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="FinVision AI",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ═══════════════════════════════════════════════════════════════════
# CSS — Premium, High-Contrast Fintech Theme
# ═══════════════════════════════════════════════════════════════════

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* General Styling */
    html, body, .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: #0B0E11 !important;
        color: #F1F5F9 !important; /* Crisp readability */
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0F141C !important;
        border-right: 1px solid #1E293B;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown li {
        color: #E2E8F0 !important;
        font-size: 1.05rem !important;
        line-height: 1.6 !important;
    }
    section[data-testid="stSidebar"] label {
        color: #F8FAFC !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] h4 {
        color: #FFFFFF !important;
        font-size: 1.15rem !important;
        font-weight: 700 !important;
        margin-bottom: 10px !important;
    }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stMultiSelect label,
    section[data-testid="stSidebar"] .stSlider label {
        font-size: 1.0rem !important;
        color: #F8FAFC !important;
        font-weight: 600 !important;
    }

    /* Headers */
    h1 { color: #FFFFFF !important; font-weight: 800 !important; font-size: 2.1rem !important; letter-spacing: -0.025em; }
    h2 { color: #FFFFFF !important; font-weight: 700 !important; font-size: 1.45rem !important; }
    h3 { color: #F1F5F9 !important; font-weight: 700 !important; font-size: 1.25rem !important; }
    p, li, span { font-size: 1.0rem !important; line-height: 1.6 !important; }

    /* Custom Metric Cards */
    div[data-testid="stMetric"] {
        background: #141A22 !important;
        border: 1px solid #1E293B !important;
        border-radius: 12px !important;
        padding: 20px 18px !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2), 0 2px 4px -2px rgba(0, 0, 0, 0.2);
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-size: 1.65rem !important;
        font-weight: 800 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricDelta"] > div {
        font-size: 0.9rem !important;
        font-weight: 600 !important;
    }

    /* Tab Layout Styling */
    .stTabs [data-baseweb="tab-list"] {
        background: #141A22;
        border-radius: 12px;
        padding: 4px;
        gap: 4px;
        border: 1px solid #1E293B;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #94A3B8 !important;
        font-weight: 600;
        font-size: 0.95rem !important;
        padding: 10px 20px;
        transition: all 0.2s ease;
    }
    .stTabs [aria-selected="true"] {
        background: #252D37 !important; /* Visible active tab */
        color: #FFFFFF !important;
    }

    /* Action Buttons */
    .stButton > button {
        background: #FCD535 !important;
        color: #0B0E11 !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        padding: 8px 24px !important;
    }
    .stButton > button:hover {
        background: #F0B90B !important;
    }

    /* Download Buttons */
    .stDownloadButton > button {
        background: transparent !important;
        color: #FCD535 !important;
        border: 1px solid #FCD535 !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
    }

    /* Inputs */
    .stTextInput > div > div > input,
    .stSelectbox > div > div,
    .stMultiSelect > div > div {
        background: #1E2329 !important;
        border: 1px solid #2B3139 !important;
        color: #EAECEF !important;
        border-radius: 8px !important;
    }

    /* Dividers */
    hr { border-color: #1E293B !important; }

    /* DataFrame custom styling */
    .stDataFrame { border-radius: 10px; overflow: hidden; }

    /* Login Screen Layout */
    .login-box {
        max-width: 380px;
        margin: 80px auto;
        background: #161A1E;
        border: 1px solid #1E293B;
        border-radius: 16px;
        padding: 40px 32px;
        text-align: center;
    }
    .login-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #EAECEF;
        margin-bottom: 4px;
    }
    .login-sub {
        font-size: 0.88rem;
        color: #848E9C;
        margin-bottom: 28px;
    }

    /* Ticker Badge */
    .ticker-badge {
        display: inline-block;
        background: linear-gradient(135deg, #FCD535 0%, #F0B90B 100%);
        color: #0B0E11;
        font-weight: 700;
        font-size: 0.82rem;
        padding: 4px 12px;
        border-radius: 6px;
        letter-spacing: 0.03em;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# Session Management
# ═══════════════════════════════════════════════════════════════════

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.session_state.currency = "USD"

if "show_try" not in st.session_state:
    st.session_state.show_try = False


def login_page():
    """Renders the clean login screen."""
    st.markdown("")
    col_l, col_c, col_r = st.columns([1, 1.2, 1])
    with col_c:
        st.markdown("")
        st.markdown("")
        st.markdown("""
        <div style="text-align:center; margin-bottom: 12px;">
            <span style="font-size: 3rem;">💹</span>
        </div>
        <div style="text-align:center;">
            <div class="login-title">FinVision</div>
            <div class="login-sub">AI-Powered Stock Analytics Platform</div>
        </div>
        """, unsafe_allow_html=True)

        username = st.text_input("Username", placeholder="Enter username")
        password = st.text_input("Password", type="password", placeholder="Enter password")

        if st.button("Sign In", use_container_width=True):
            pw_hash = hashlib.sha256(password.encode()).hexdigest()
            if username in USERS_DB and USERS_DB[username] == pw_hash:
                st.session_state.logged_in = True
                st.session_state.username = username
                st.rerun()
            else:
                st.error("Invalid username or password")

        st.markdown("")
        st.caption("Demo account: `demo` / `demo`")


if not st.session_state.logged_in:
    login_page()
    st.stop()


# ═══════════════════════════════════════════════════════════════════
# Cache Data & Models
# ═══════════════════════════════════════════════════════════════════

@st.cache_data(ttl=3600, show_spinner=False)
def load_data(ticker: str, period: str = "10y") -> pd.DataFrame:
    df = fetch_data(ticker=ticker, period=period, cache=True)
    df = add_all_features(df)
    return df


@st.cache_resource(show_spinner=False)
def load_model_cached(model_name: str, input_dim: int):
    ckpt_path = CHECKPOINT_DIR / f"{model_name}_best.pt"
    if not ckpt_path.exists():
        return None
    if model_name == "transformer":
        model = get_model(model_name, input_dim=input_dim, d_model=64, n_heads=4)
    else:
        model = get_model(model_name, input_dim=input_dim, hidden_dim=32, num_layers=2)
    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model


def run_prediction(model, df, lookback, use_features):
    from sklearn.preprocessing import MinMaxScaler
    feature_cols = get_feature_columns() if use_features else ["Close"]
    feature_data = df[feature_cols].values.astype(np.float32)
    scaler = MinMaxScaler(feature_range=(-1, 1))
    normalized = scaler.fit_transform(feature_data)
    close_data = df["Close"].values.reshape(-1, 1).astype(np.float32)
    close_scaler = MinMaxScaler(feature_range=(-1, 1))
    close_scaler.fit_transform(close_data)
    X, y = create_sequences(normalized, lookback=lookback)
    test_start = int(len(X) * 0.85)
    X_test = torch.tensor(X[test_start:], dtype=torch.float32)
    y_test = y[test_start:]
    with torch.no_grad():
        preds_norm = model(X_test.to(DEVICE)).cpu().numpy()
    preds = close_scaler.inverse_transform(preds_norm).flatten()
    actuals = close_scaler.inverse_transform(y_test).flatten()
    last_window = torch.tensor(normalized[-lookback:].reshape(1, lookback, -1), dtype=torch.float32)
    with torch.no_grad():
        next_pred_norm = model(last_window.to(DEVICE)).cpu().numpy()
    next_pred = float(close_scaler.inverse_transform(next_pred_norm)[0, 0])
    diff = preds - actuals
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))
    nonzero = actuals != 0
    mape = float(np.mean(np.abs(diff[nonzero] / actuals[nonzero])) * 100)
    ss_res, ss_tot = np.sum(diff**2), np.sum((actuals - np.mean(actuals))**2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0
    da = float(np.mean(np.sign(np.diff(actuals)) == np.sign(np.diff(preds))) * 100) if len(actuals) > 1 else 0.0
    return {
        "preds": preds, "actuals": actuals, "next_pred": next_pred,
        "metrics": {"MSE": mse, "RMSE": rmse, "MAE": mae, "MAPE (%)": mape, "R²": r2, "Dir. Acc (%)": da},
    }


def fmt_price(val, curr="USD"):
    """Formating prices based on selected currency."""
    if curr == "TRY":
        return f"₺{val * USD_TRY_RATE:,.2f}"
    return f"${val:,.2f}"


# ═══════════════════════════════════════════════════════════════════
# Sidebar (Polished, Clean Layout)
# ═══════════════════════════════════════════════════════════════════

with st.sidebar:
    # Profile Card
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:12px; margin-bottom:8px;">
        <div style="width:40px; height:40px; border-radius:50%; background:linear-gradient(135deg,#FCD535,#F0B90B);
             display:flex; align-items:center; justify-content:center; font-weight:700; color:#0B0E11; font-size:1.1rem;">
            {st.session_state.username[0].upper()}
        </div>
        <div>
            <div style="font-weight:600; color:#EAECEF; font-size:0.95rem;">{st.session_state.username}</div>
            <div style="color:#848E9C; font-size:0.75rem;">Pro Member</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🚪 Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.rerun()

    st.divider()

    # Asset Selection
    st.markdown("#### 🏷️ Market Asset")
    ticker = st.text_input("Ticker Symbol", value="AMZN", label_visibility="collapsed", placeholder="AMZN, AAPL, GOOGL...").upper()
    period = st.selectbox("Data Period", ["1y", "2y", "5y", "10y"], index=3, label_visibility="collapsed")

    st.divider()

    # Currency Converter
    st.markdown("#### 💱 Currency converter")
    c_left, c_right = st.columns(2)
    with c_left:
        show_try = st.toggle("₺ TRY Mode", value=st.session_state.show_try)
        st.session_state.show_try = show_try
    with c_right:
        st.markdown(f"<div style='color:#848E9C; font-size:0.8rem; padding-top:8px;'>1 USD = ₺{USD_TRY_RATE}</div>", unsafe_allow_html=True)

    curr = "TRY" if show_try else "USD"

    st.divider()

    # Model Settings
    st.markdown("#### 🧠 Model Configurations")
    selected_models = st.multiselect(
        "Select Models", list(MODEL_REGISTRY.keys()),
        default=["lstm", "gru"],
        format_func=lambda x: x.upper(),
        label_visibility="collapsed",
    )
    lookback = st.slider("Lookback (days)", 5, 60, 20)
    use_features = st.toggle("Technical Indicators", value=True)

    st.divider()

    # Model Status
    st.markdown("#### 💾 Checkpoints Status")
    for m in MODEL_REGISTRY:
        ckpt = CHECKPOINT_DIR / f"{m}_best.pt"
        if ckpt.exists():
            st.markdown(f"<div style='display:flex;align-items:center;gap:6px;margin:4px 0;'>"
                        f"<div style='width:8px;height:8px;border-radius:50%;background:#0ECB81;'></div>"
                        f"<span style='color:#EAECEF;font-size:0.85rem;font-weight:500;'>{m.upper()}</span>"
                        f"<span style='color:#848E9C;font-size:0.75rem;margin-left:auto;'>Ready</span></div>",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"<div style='display:flex;align-items:center;gap:6px;margin:4px 0;'>"
                        f"<div style='width:8px;height:8px;border-radius:50%;background:#474D57;'></div>"
                        f"<span style='color:#5E6673;font-size:0.85rem;'>{m.upper()}</span>"
                        f"<span style='color:#474D57;font-size:0.75rem;margin-left:auto;'>Untrained</span></div>",
                        unsafe_allow_html=True)

    st.divider()
    st.markdown(f"""
    <div style="color:#474D57; font-size:0.72rem; line-height:1.6;">
        ⚡ {DEVICE} &nbsp;|&nbsp; 📅 {datetime.now().strftime('%d.%m.%Y %H:%M')}<br>
        FinVision v2.0
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# Main Content
# ═══════════════════════════════════════════════════════════════════

# Fetch Data
with st.spinner(f"Loading {ticker} market data..."):
    try:
        df = load_data(ticker, period)
    except Exception as e:
        st.error(f"Failed to fetch market data: {e}")
        st.info("Please enter a valid stock symbol (e.g., AAPL, GOOGL, MSFT, TSLA...)")
        st.stop()

current_price = float(df["Close"].iloc[-1])
prev_price = float(df["Close"].iloc[-2])
change = current_price - prev_price
change_pct = (change / prev_price) * 100
high_52w = float(df["Close"].iloc[-252:].max()) if len(df) >= 252 else float(df["Close"].max())
low_52w = float(df["Close"].iloc[-252:].min()) if len(df) >= 252 else float(df["Close"].min())

# Header Title Block
header_left, header_right = st.columns([3, 1])
with header_left:
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:14px; margin-bottom:4px;">
        <span class="ticker-badge">{ticker}</span>
        <span style="font-size:1.6rem; font-weight:700; color:#EAECEF;">{fmt_price(current_price, curr)}</span>
        <span style="font-size:0.95rem; font-weight:600; color:{'#0ECB81' if change >= 0 else '#F6465D'};">
            {'+' if change >= 0 else ''}{fmt_price(change, curr)} ({change_pct:+.2f}%)
        </span>
    </div>
    <div style="color:#848E9C; font-size:0.82rem; margin-top:2px;">
        Last updated: {df['Date'].iloc[-1].strftime('%B %d, %Y') if hasattr(df['Date'].iloc[-1], 'strftime') else str(df['Date'].iloc[-1])[:10]}
        &nbsp;•&nbsp; {len(df):,} trading days of historical data
    </div>
    """, unsafe_allow_html=True)

st.markdown("")

# Metric Grid
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("52W High", fmt_price(high_52w, curr))
c2.metric("52W Low", fmt_price(low_52w, curr))
c3.metric("Daily Change", f"{change_pct:+.2f}%")
if "RSI_14" in df.columns:
    c4.metric("RSI (14)", f"{df['RSI_14'].iloc[-1]:.1f}")
if "Volatility_20" in df.columns:
    c5.metric("Volatility (20d)", f"{df['Volatility_20'].iloc[-1]:.4f}")
c6.metric("Rate (USD/TRY)", f"₺{USD_TRY_RATE}")

st.markdown("")

# ═══════════════════════════════════════════════════════════════════
# Tabs Layout
# ═══════════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "💬 FinChat AI",
    "📊 Price Chart",
    "🔮 Predictions",
    "📋 Model Comparison",
    "📈 Indicators",
    "🔬 Data Analysis",
    "📰 Financial News",
])

CHART_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#161A1E",
    font=dict(family="Inter, sans-serif", color="#EAECEF", size=12),
    margin=dict(l=50, r=20, t=30, b=30),
    legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", font=dict(size=11)),
    xaxis=dict(gridcolor="#1E2329", zerolinecolor="#1E2329"),
    yaxis=dict(gridcolor="#1E2329", zerolinecolor="#1E2329"),
)


# ── FinChat AI ──
with tab1:
    st.markdown("""
    <div style="background: linear-gradient(90deg, rgba(252,213,53,0.12) 0%, rgba(240,185,11,0.03) 100%);
                border-left: 5px solid #FCD535;
                padding: 18px 20px;
                border-radius: 8px;
                margin-bottom: 24px;
                box-shadow: 0 4px 12px rgba(0,0,0,0.15);">
        <h3 style="margin: 0 0 4px 0; color: #FFFFFF; font-size: 1.35rem; font-weight: 700; letter-spacing: -0.01em;">💬 FinChat AI — Financial Copilot</h3>
        <p style="margin: 0; color: #CBD5E1; font-size: 0.95rem; line-height: 1.5;">
            Get instant analytical insights on <b>LSTM/GRU predictions</b>, <b>RSI/MACD indicators</b>, 
            or general <b>investment strategies</b>. Ask a question below to begin.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Initialize chat history
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": f"Hello! I am FinVision AI Financial Assistant. What would you like to discuss today regarding indicators, models, or {ticker} stock?\n\n*Disclaimer: The information provided here is for educational/analytical purposes only and does not constitute official investment advice.*"
            }
        ]

    # Display chat messages
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # React to user input
    if prompt := st.chat_input("Ask about technical analysis or stock predictions (e.g., What is RSI value?)"):
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.chat_messages.append({"role": "user", "content": prompt})

        # Process response
        p_lower = prompt.lower()
        
        # Finance keyword filter list
        finansal_kelimeler = [
            "rsi", "macd", "bollinger", "advice", "tip", "buy", "sell", "investment", "stock", 
            "market", "money", "portfolio", "index", "ipo", "dividend", "volatility", 
            "predict", "model", "price", "dollar", "try", "usd", "interest", "fed", "nasdaq", 
            "bist", "chart", "analysis", "technical", "fundamental", "company", "fund", "crypto", 
            "gold", "silver", "commodity", "risk", "profit", "loss", "gain"
        ]
        
        # Check if question is financial
        if not any(k in p_lower for k in finansal_kelimeler) and not any(t.lower() in p_lower for t in [ticker]):
            response = (
                "⚠️ **System Restriction:**\n\n"
                "I am a financial AI assistant programmed exclusively to discuss stock markets, "
                "technical indicators, machine learning prediction models, and investment strategies. "
                "Due to domain guidelines, I cannot answer questions outside of financial or investment scopes.\n\n"
                "Please ask a finance-related question."
            )
        elif "rsi" in p_lower:
            response = (
                f"📊 **RSI (Relative Strength Index) Analysis:**\n\n"
                f"For the selected stock **{ticker}**, the current RSI value is **{df['RSI_14'].iloc[-1]:.1f}**.\n"
                f"- **Below 30:** Oversold condition (potential correction or bounce-back region).\n"
                f"- **Above 70:** Overbought condition (potential momentum exhaustion or profit-taking region).\n\n"
                f"Check out the **Indicators** tab for more detailed graphs."
            )
        elif "macd" in p_lower:
            response = (
                f"📈 **MACD Indicator Interpretation:**\n\n"
                f"The MACD line crossing above the signal line indicates positive momentum. "
                f"Conversely, crossing below indicates bearish acceleration. In the **{ticker}** charts, "
                f"you can view the MACD histogram in the **Indicators** tab to verify momentum strength."
            )
        elif "advice" in p_lower or "tip" in p_lower or "should i buy" in p_lower or "investment" in p_lower:
            response = (
                f"⚖️ **Investment Stratey & Risk Management:**\n\n"
                f"Per regulatory policies, direct buy/sell/hold trading advice can only be provided by certified financial advisors. "
                f"However, key principles of disciplined investing include:\n\n"
                f"1. **Diversification:** Never concentrate all capital in a single asset. Build an asset basket.\n"
                f"2. **AI Estimates:** Cross-check the trends predicted by the LSTM/GRU models in the **Predictions** tab.\n"
                f"3. **Position Sizing:** Allocate capital in tranches rather than going all-in at once to average out costs."
            )
        elif ticker.lower() in p_lower or "stock" in p_lower or "market" in p_lower:
            response = (
                f"🔍 **{ticker} Market Summary:**\n\n"
                f"- **Last Price:** {fmt_price(current_price, curr)}\n"
                f"- **Daily Change:** {change_pct:+.2f}%\n"
                f"- **52-Week High:** {fmt_price(high_52w, curr)}\n\n"
                f"Our AI models (LSTM/GRU) have short-term direction forecasts. Go to the **Predictions** tab to "
                f"examine forecast trends for the next day."
            )
        else:
            response = (
                f"Hello! As a financial AI assistant, I can help you with:\n\n"
                f"- **Technical Analysis** indicator readings (RSI, MACD, Bollinger Bands)\n"
                f"- **Investment Principles** and risk mitigation strategies\n"
                f"- **{ticker}** price metrics and overall statistical state\n\n"
                f"Please ask a finance-related question."
            )

        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.chat_messages.append({"role": "assistant", "content": response})


# ── Price Chart ──
with tab2:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.04)

    price_y = df["Close"] * (USD_TRY_RATE if curr == "TRY" else 1)
    fig.add_trace(go.Scatter(
        x=df["Date"], y=price_y, name="Close Price",
        line=dict(color="#FCD535", width=1.8), fill="tozeroy", fillcolor="rgba(252,213,53,0.04)",
    ), row=1, col=1)

    if "SMA_7" in df.columns:
        sma7 = df["SMA_7"] * (USD_TRY_RATE if curr == "TRY" else 1)
        fig.add_trace(go.Scatter(x=df["Date"], y=sma7, name="SMA 7", line=dict(color="#0ECB81", width=1, dash="dash")), row=1, col=1)
    if "SMA_21" in df.columns:
        sma21 = df["SMA_21"] * (USD_TRY_RATE if curr == "TRY" else 1)
        fig.add_trace(go.Scatter(x=df["Date"], y=sma21, name="SMA 21", line=dict(color="#F6465D", width=1, dash="dot")), row=1, col=1)

    if "BB_Upper_20" in df.columns:
        bbu = df["BB_Upper_20"] * (USD_TRY_RATE if curr == "TRY" else 1)
        bbl = df["BB_Lower_20"] * (USD_TRY_RATE if curr == "TRY" else 1)
        fig.add_trace(go.Scatter(x=df["Date"], y=bbu, name="Bollinger Upper", line=dict(color="rgba(255,255,255,0.1)", width=0.5)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df["Date"], y=bbl, name="Bollinger Lower", line=dict(color="rgba(255,255,255,0.1)", width=0.5), fill="tonexty", fillcolor="rgba(252,213,53,0.03)"), row=1, col=1)

    if "Daily_Return" in df.columns:
        ret_colors = ["#0ECB81" if v >= 0 else "#F6465D" for v in df["Daily_Return"]]
        fig.add_trace(go.Bar(x=df["Date"], y=df["Daily_Return"] * 100, name="Return %", marker_color=ret_colors, opacity=0.6), row=2, col=1)

    fig.update_layout(**CHART_LAYOUT, height=580, yaxis_title="Price" + (" (₺)" if curr == "TRY" else " ($)"), yaxis2_title="Return %")
    fig.update_xaxes(gridcolor="#1E2329")
    fig.update_yaxes(gridcolor="#1E2329")
    st.plotly_chart(fig, use_container_width=True)


# ── Predictions ──
with tab3:
    if not selected_models:
        st.info("Please select at least one model from the sidebar.")
    else:
        input_dim = len(get_feature_columns()) if use_features else 1
        results = {}
        for m_name in selected_models:
            model = load_model_cached(m_name, input_dim)
            if model is None:
                st.warning(f"Checkpoint for {m_name.upper()} model not found. Please train it first.")
                continue
            results[m_name] = run_prediction(model, df, lookback, use_features)

        if results:
            st.markdown("##### Next Trading Day Prediction")
            cols = st.columns(len(results))
            for i, (m_name, res) in enumerate(results.items()):
                diff_p = res["next_pred"] - current_price
                pct_p = (diff_p / current_price) * 100
                with cols[i]:
                    st.metric(
                        m_name.upper(),
                        fmt_price(res["next_pred"], curr),
                        f"{pct_p:+.2f}%",
                    )

            st.markdown("")
            st.markdown("##### Actual vs Predicted — Test Period")

            fig2 = go.Figure()
            first = list(results.values())[0]
            mul = USD_TRY_RATE if curr == "TRY" else 1
            fig2.add_trace(go.Scatter(y=first["actuals"] * mul, name="Actual Price", line=dict(color="#EAECEF", width=2)))

            m_colors = {"lstm": "#F6465D", "gru": "#0ECB81", "bilstm": "#FCD535", "transformer": "#1E90FF"}
            for m_name, res in results.items():
                fig2.add_trace(go.Scatter(
                    y=res["preds"] * mul, name=m_name.upper(),
                    line=dict(color=m_colors.get(m_name, "#888"), width=1.5, dash="dash"),
                ))

            fig2.update_layout(**CHART_LAYOUT, height=420, xaxis_title="Days", yaxis_title="Price" + (" (₺)" if curr == "TRY" else " ($)"))
            st.plotly_chart(fig2, use_container_width=True)

            # Error Plot
            st.markdown("##### Model Error")
            fig_e = go.Figure()
            for m_name, res in results.items():
                err = (res["actuals"] - res["preds"]) * mul
                fig_e.add_trace(go.Scatter(y=err, name=m_name.upper(), line=dict(color=m_colors.get(m_name, "#888"), width=1.2)))
            fig_e.add_hline(y=0, line_dash="dash", line_color="#474D57")
            fig_e.update_layout(**CHART_LAYOUT, height=280, xaxis_title="Days", yaxis_title="Error" + (" (₺)" if curr == "TRY" else " ($)"))
            st.plotly_chart(fig_e, use_container_width=True)


# ── Model Comparison ──
with tab4:
    if not selected_models:
        st.info("Select models to compare.")
    else:
        input_dim = len(get_feature_columns()) if use_features else 1
        results_m = {}
        for m_name in selected_models:
            model = load_model_cached(m_name, input_dim)
            if model:
                results_m[m_name] = run_prediction(model, df, lookback, use_features)

        if results_m:
            st.markdown("##### Performance Metrics Table")
            rows = []
            for m_name, res in results_m.items():
                p_count = count_parameters(
                    get_model(m_name, input_dim=input_dim, d_model=64, n_heads=4) if m_name == "transformer"
                    else get_model(m_name, input_dim=input_dim)
                )
                rows.append({"Model": m_name.upper(), "Parameters": f"{p_count:,}",
                             **{k: round(v, 4) for k, v in res["metrics"].items()}})
            st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

            # Radar Chart
            st.markdown("")
            st.markdown("##### Metric Radar Comparison")
            cats = ["RMSE↓", "MAE↓", "R²↑", "Dir. Acc↑", "MAPE↓"]
            fig_r = go.Figure()
            for m_name, res in results_m.items():
                m = res["metrics"]
                max_rmse = max(r["metrics"]["RMSE"] for r in results_m.values()) or 1
                max_mae = max(r["metrics"]["MAE"] for r in results_m.values()) or 1
                max_mape = max(r["metrics"]["MAPE (%)"] for r in results_m.values()) or 1
                vals = [
                    max(0, 1 - m["RMSE"] / max_rmse) * 100,
                    max(0, 1 - m["MAE"] / max_mae) * 100,
                    max(0, m["R²"]) * 100,
                    m["Dir. Acc (%)"],
                    max(0, 1 - m["MAPE (%)"] / max_mape) * 100,
                ]
                fig_r.add_trace(go.Scatterpolar(
                    r=vals + [vals[0]], theta=cats + [cats[0]], name=m_name.upper(), fill="toself",
                    line=dict(color={"lstm":"#F6465D","gru":"#0ECB81","bilstm":"#FCD535","transformer":"#1E90FF"}.get(m_name,"#888"), width=2),
                ))
            fig_r.update_layout(
                polar=dict(bgcolor="#161A1E", radialaxis=dict(visible=True, range=[0, 100], gridcolor="#1E2329"), angularaxis=dict(gridcolor="#1E2329")),
                height=400, paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#EAECEF", size=11),
                legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"),
            )
            st.plotly_chart(fig_r, use_container_width=True)

            csv = pd.DataFrame(rows).to_csv(index=False)
            st.download_button("📥 Download Metrics (CSV)", csv, "metrics.csv", "text/csv")


# ── Technical Indicators ──
with tab5:
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("##### RSI (14)")
        if "RSI_14" in df.columns:
            fig_rsi = go.Figure()
            fig_rsi.add_trace(go.Scatter(x=df["Date"], y=df["RSI_14"], line=dict(color="#FCD535", width=1.5)))
            fig_rsi.add_hrect(y0=70, y1=100, fillcolor="rgba(246,70,93,0.08)", line_width=0)
            fig_rsi.add_hrect(y0=0, y1=30, fillcolor="rgba(14,203,129,0.08)", line_width=0)
            fig_rsi.add_hline(y=70, line_dash="dash", line_color="#F6465D", opacity=0.5)
            fig_rsi.add_hline(y=30, line_dash="dash", line_color="#0ECB81", opacity=0.5)
            fig_rsi.update_layout(**CHART_LAYOUT, height=280, yaxis_range=[0, 100], showlegend=False)
            st.plotly_chart(fig_rsi, use_container_width=True)
            v = float(df["RSI_14"].iloc[-1])
            if v > 70: st.error(f"RSI is {v:.1f} — **Overbought Zone**")
            elif v < 30: st.success(f"RSI is {v:.1f} — **Oversold Zone**")
            else: st.info(f"RSI is {v:.1f} — Normal Range")

    with g2:
        st.markdown("##### Volatility (20 Days)")
        if "Volatility_20" in df.columns:
            fig_vol = go.Figure()
            fig_vol.add_trace(go.Scatter(x=df["Date"], y=df["Volatility_20"], line=dict(color="#0ECB81", width=1.5), fill="tozeroy", fillcolor="rgba(14,203,129,0.06)"))
            fig_vol.update_layout(**CHART_LAYOUT, height=280, showlegend=False)
            st.plotly_chart(fig_vol, use_container_width=True)
            v = float(df["Volatility_20"].iloc[-1])
            avg = float(df["Volatility_20"].mean())
            st.info(f"Volatility: {v:.4f} (Avg: {avg:.4f})")

    st.markdown("##### MACD")
    if "MACD_Line" in df.columns:
        fig_m = go.Figure()
        fig_m.add_trace(go.Scatter(x=df["Date"], y=df["MACD_Line"], name="MACD", line=dict(color="#FCD535", width=1.5)))
        fig_m.add_trace(go.Scatter(x=df["Date"], y=df["MACD_Signal"], name="Signal", line=dict(color="#F6465D", width=1.5)))
        if "MACD_Hist" in df.columns:
            colors = ["#0ECB81" if v >= 0 else "#F6465D" for v in df["MACD_Hist"]]
            fig_m.add_trace(go.Bar(x=df["Date"], y=df["MACD_Hist"], name="Histogram", marker_color=colors, opacity=0.4))
        fig_m.update_layout(**CHART_LAYOUT, height=320)
        st.plotly_chart(fig_m, use_container_width=True)


# ── Data Analysis ──
with tab6:
    st.markdown("##### Statistical Summary")
    stat_cols = [c for c in ["Close", "Daily_Return", "RSI_14", "Volatility_20"] if c in df.columns]
    st.dataframe(df[stat_cols].describe().round(4), use_container_width=True)

    st.markdown("")
    st.markdown("##### Daily Return Distribution")
    if "Daily_Return" in df.columns:
        rets = df["Daily_Return"].dropna() * 100
        fig_h = go.Figure()
        fig_h.add_trace(go.Histogram(x=rets, nbinsx=80, marker_color="#FCD535", opacity=0.7))
        fig_h.add_vline(x=float(rets.mean()), line_dash="dot", line_color="#0ECB81", annotation_text=f"Mean: {rets.mean():.2f}%")
        fig_h.update_layout(**CHART_LAYOUT, height=320, xaxis_title="Return (%)", yaxis_title="Frequency")
        st.plotly_chart(fig_h, use_container_width=True)

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Mean Return", f"{rets.mean():.3f}%")
        r2.metric("Std Deviation", f"{rets.std():.3f}%")
        r3.metric("Skewness", f"{rets.skew():.2f}")
        r4.metric("Kurtosis", f"{rets.kurtosis():.2f}")

    if use_features:
        st.markdown("")
        st.markdown("##### Feature Correlation Matrix")
        f_cols = [c for c in get_feature_columns() if c in df.columns]
        corr = df[f_cols].corr()
        fig_hm = go.Figure(data=go.Heatmap(
            z=corr.values, x=[c[:10] for c in corr.columns], y=[c[:10] for c in corr.index],
            colorscale=[[0,"#F6465D"],[0.5,"#161A1E"],[1,"#0ECB81"]], zmin=-1, zmax=1,
            text=corr.round(2).values, texttemplate="%{text}", textfont={"size":9},
        ))
        fig_hm.update_layout(**CHART_LAYOUT, height=450)
        st.plotly_chart(fig_hm, use_container_width=True)

    st.download_button("📥 Download Historical Data (CSV)", df.to_csv(index=False), f"{ticker}_data.csv", "text/csv")


# ── Financial News ──
with tab7:
    st.markdown("##### 📰 Global Market & Financial News")
    st.markdown("")

    news_items = [
        {
            "title": "AI Investments Keep Accelerating: Tech Giants Release Q2 Cloud Reports",
            "source": "Bloomberg",
            "time": "15 mins ago",
            "sentiment": "Positive",
            "sentiment_color": "#0ECB81",
            "content": f"Hyperscale tech firms including Microsoft, Google, and Amazon reported a combined 35% YoY increase in AI cloud infrastructure budgets. This acts as a robust catalyst for {ticker} cloud platforms."
        },
        {
            "title": "Fed Officials Hint at Impending Rate Cuts: September Meeting is Crucial",
            "source": "Reuters",
            "time": "45 mins ago",
            "sentiment": "Neutral",
            "sentiment_color": "#FCD535",
            "content": "Federal Reserve monetary policy members expressed openness to easing interest rates. Markets are currently pricing an 80% probability of a 25 basis point cut in the upcoming session."
        },
        {
            "title": f"Analist Coverage: Morgan Stanley Reaffirms Positive Outlook on {ticker}",
            "source": "Morgan Stanley",
            "time": "2 hours ago",
            "sentiment": "Positive",
            "sentiment_color": "#0ECB81",
            "content": f"Equity research analysts at Morgan Stanley increased target values for {ticker} stock, citing dominant cloud scaling, steady retail consumer metrics, and stable operating margins."
        },
        {
            "title": "Global Shipping Pressures Increase: Freight Rates Jump Again",
            "source": "Financial Times",
            "time": "4 hours ago",
            "sentiment": "Negative",
            "sentiment_color": "#F6465D",
            "content": "Geopolitical issues in critical maritime trade lanes have forced carriers to redirect voyages, lifting average container shipping spot prices by 18% and adding margin friction for wholesale importers."
        }
    ]

    for item in news_items:
        st.markdown(f"""
        <div style="background:#161A1E; border:1px solid #1E2329; border-radius:10px; padding:16px; margin-bottom:12px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                <span style="font-weight:700; color:#EAECEF; font-size:1.05rem;">{item['title']}</span>
                <span style="background:rgba(255,255,255,0.05); padding:2px 8px; border-radius:4px; font-size:0.75rem; color:#848E9C;">{item['source']}</span>
            </div>
            <div style="font-size:0.85rem; color:#848E9C; margin-bottom:10px;">
                ⏱ {item['time']} &nbsp;•&nbsp; AI Sentiment: <span style="color:{item['sentiment_color']}; font-weight:600;">{item['sentiment']}</span>
            </div>
            <p style="color:#C8CBD0; font-size:0.9rem; margin:0; line-height:1.5;">{item['content']}</p>
        </div>
        """, unsafe_allow_html=True)


# Footer
st.divider()
st.markdown(
    '<p style="text-align:center; color:#474D57; font-size:0.75rem;">'
    'This platform does not constitute official investment advice &nbsp;•&nbsp; FinVision v2.0'
    '</p>', unsafe_allow_html=True,
)
