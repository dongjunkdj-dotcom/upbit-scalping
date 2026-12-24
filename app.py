"""Streamlit dashboard for Upbit BTC & Altcoin Top 5 scalping chart recommendation."""

from __future__ import annotations

import ast
import io
import json
import operator
import os
import socket
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import qrcode
import streamlit as st

from analyzer import (
    CoinRecommendation,
    TimeframeAnalysis,
    analyze_flow_and_anomalies,
    analyze_single_coin,
    build_signal_briefing,
    calculate_recommended_buy,
    filter_recommendations,
    recommend_top_coins,
    simulate_trade_pnl,
)
from chat_assistant import (
    GEMINI_MODELS,
    answer_rule_based,
    ask_gemini_with_context,
    build_market_context,
    fetch_coin_news_digest,
    load_saved_gemini_key,
    save_gemini_key,
    test_gemini_connection,
)
from onchain_tracker import (
    CHAIN_CONFIGS,
    fetch_wallet_report,
    is_valid_evm_address,
    load_watchlist,
    save_watchlist,
)
from upbit_client import UpbitAPIError, UpbitClient

APP_DIR = Path(__file__).resolve().parent
ENV_PATH = APP_DIR / ".env"
WATCHLIST_PATH = APP_DIR / ".wallet_watchlist.json"
JOURNAL_PATH = APP_DIR / ".trade_journal.json"
MOBILE_INFO_PATH = APP_DIR / ".mobile_access.json"

st.set_page_config(
    page_title="업비트 코인 단타 Top 5 추천기",
    page_icon="📈",
    layout="wide",
)


def format_krw(value: float) -> str:
    if abs(value) < 100:
        return f"{value:,.2f} 원"
    if abs(value) < 1000:
        return f"{value:,.1f} 원"
    return f"{value:,.0f} 원"


_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("division by zero")
        return float(_ALLOWED_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return float(_ALLOWED_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand)))
    raise ValueError("Unsupported expression")


def evaluate_krw_expression(raw_text: str, default_value: int) -> tuple[int, bool]:
    """Safely evaluate arithmetic (+, -, *, /, ()) and comma-formatted KRW inputs."""
    cleaned = raw_text.replace(",", "").replace("원", "").strip()
    if not cleaned:
        return default_value, True
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval_ast_node(tree)
        return max(0, int(round(value))), True
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError):
        return default_value, False


def format_krw_input_state(state_key: str, default_value: int) -> None:
    """Auto-evaluate arithmetic and apply comma formatting in session_state."""
    raw = str(st.session_state.get(state_key, ""))
    parsed, ok = evaluate_krw_expression(raw, default_value)
    if ok:
        st.session_state[state_key] = f"{parsed:,}"


def parse_krw_input(raw_text: str, default_value: int) -> int:
    parsed, _ = evaluate_krw_expression(raw_text, default_value)
    return parsed


def build_chart(
    market_label: str,
    analysis: TimeframeAnalysis,
    show_bb: bool = True,
    show_vwap: bool = True,
    recent_low: float | None = None,
    recent_high: float | None = None,
) -> go.Figure:
    """Create interactive candlestick + EMA + BB + Volume + RSI Plotly figure."""
    df = analysis.df.tail(100).copy()

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.60, 0.18, 0.22],
        subplot_titles=(
            f"{market_label} · {analysis.label} ({analysis.strategy})",
            "거래량 (Volume)",
            "RSI (14)",
        ),
    )

    fig.add_trace(
        go.Candlestick(
            x=df["timestamp"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="캔들",
            increasing_line_color="#ef5350",
            decreasing_line_color="#26a69a",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["ema9"],
            name=f"EMA 9 ({format_krw(analysis.ema9)})",
            line=dict(color="#ffa726", width=1.4),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["ema21"],
            name=f"EMA 21 ({format_krw(analysis.ema21)})",
            line=dict(color="#42a5f5", width=1.4),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["ema50"],
            name=f"EMA 50 ({format_krw(analysis.ema50)})",
            line=dict(color="#ab47bc", width=1.4),
        ),
        row=1,
        col=1,
    )

    if show_vwap:
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["vwap"],
                name=f"VWAP ({format_krw(analysis.vwap)})",
                line=dict(color="#ffee58", width=1.3, dash="dot"),
            ),
            row=1,
            col=1,
        )

    if show_bb:
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["bb_upper"],
                name="BB 상단",
                line=dict(color="rgba(180, 180, 180, 0.55)", width=1, dash="dash"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["bb_lower"],
                name="BB 하단",
                line=dict(color="rgba(180, 180, 180, 0.55)", width=1, dash="dash"),
                fill="tonexty",
                fillcolor="rgba(180, 180, 180, 0.08)",
            ),
            row=1,
            col=1,
        )

    fig.add_hline(
        y=analysis.take_profit,
        line_dash="dot",
        line_color="#26a69a",
        annotation_text=f"목표가 {format_krw(analysis.take_profit)}",
        annotation_position="top left",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=analysis.stop_loss,
        line_dash="dot",
        line_color="#ef5350",
        annotation_text=f"손절가 {format_krw(analysis.stop_loss)}",
        annotation_position="bottom left",
        row=1,
        col=1,
    )
    if recent_high is not None and recent_high > 0:
        fig.add_hline(
            y=recent_high,
            line_dash="dash",
            line_color="rgba(255, 255, 255, 0.35)",
            annotation_text=f"20봉 고점 {format_krw(recent_high)}",
            annotation_position="top right",
            row=1,
            col=1,
        )
    if recent_low is not None and recent_low > 0:
        fig.add_hline(
            y=recent_low,
            line_dash="dash",
            line_color="rgba(255, 255, 255, 0.35)",
            annotation_text=f"20봉 저점 {format_krw(recent_low)}",
            annotation_position="bottom right",
            row=1,
            col=1,
        )

    vol_colors = [
        "#ef5350" if c >= o else "#26a69a"
        for c, o in zip(df["close"], df["open"])
    ]
    fig.add_trace(
        go.Bar(x=df["timestamp"], y=df["volume"], name="거래량", marker_color=vol_colors, showlegend=False),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=df["rsi14"], name="RSI(14)", line=dict(color="#29b6f6", width=1.6)),
        row=3,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(239, 83, 80, 0.6)", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(38, 166, 154, 0.6)", row=3, col=1)

    fig.update_layout(
        height=700,
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        margin=dict(l=16, r=16, t=42, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="가격(KRW)", row=1, col=1)
    fig.update_yaxes(title_text="수량", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)

    return fig


@st.cache_data(ttl=300, show_spinner=False)
def load_krw_catalog() -> list[dict[str, object]]:
    """Load and cache all Upbit KRW markets for instant ticker/name search."""
    return UpbitClient().get_krw_market_catalog()


@st.cache_data(ttl=120, show_spinner=False)
def load_kimchi_premium(symbol: str, upbit_krw_price: float) -> dict[str, float] | None:
    """Cached Kimchi premium lookup against Binance USDT & live USD/KRW."""
    return UpbitClient().get_kimchi_premium(symbol=symbol, upbit_krw_price=upbit_krw_price)


@st.cache_data(ttl=180, show_spinner=False)
def load_coin_news_digest(korean_name: str, symbol: str) -> dict:
    """Cached latest news, Upbit notice mentions, and risk/issue alerts."""
    return fetch_coin_news_digest(korean_name=korean_name, symbol=symbol, max_items=5)


def load_journal(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_journal(path: Path, entries: list[dict]) -> None:
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def load_saved_pin(env_path: Path) -> str:
    env_val = os.getenv("MOBILE_ACCESS_PIN", "").strip()
    if env_val:
        return env_val
    try:
        secret_val = str(st.secrets.get("MOBILE_ACCESS_PIN", "")).strip()
        if secret_val:
            return secret_val
    except Exception:
        pass
    if not env_path.exists():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("MOBILE_ACCESS_PIN="):
            return stripped.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def save_pin(env_path: Path, pin: str) -> None:
    lines: list[str] = []
    if env_path.exists():
        lines = [
            line
            for line in env_path.read_text(encoding="utf-8").splitlines()
            if not line.strip().startswith("MOBILE_ACCESS_PIN=")
        ]
    cleaned = pin.strip()
    if cleaned:
        lines.append(f"MOBILE_ACCESS_PIN={cleaned}")
    env_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def make_qr_png(url: str) -> bytes:
    img = qrcode.make(url)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def load_mobile_access_info() -> dict[str, str]:
    if MOBILE_INFO_PATH.exists():
        try:
            data = json.loads(MOBILE_INFO_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {
                    "local_url": str(data.get("local_url", "")),
                    "lan_url": str(data.get("lan_url", "")),
                    "tunnel_url": str(data.get("tunnel_url", "")),
                }
        except Exception:
            pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            lan_ip = sock.getsockname()[0]
    except Exception:
        lan_ip = "127.0.0.1"
    port = st.get_option("server.port") or 8501
    return {
        "local_url": f"http://localhost:{port}",
        "lan_url": f"http://{lan_ip}:{port}",
        "tunnel_url": "",
    }


def filter_market_catalog(catalog: list[dict[str, str]], query: str) -> list[dict[str, str]]:
    """Filter KRW markets by Korean name, English name, or ticker symbol."""
    q = query.strip().lower()
    if not q:
        return catalog

    exact: list[dict[str, str]] = []
    prefix: list[dict[str, str]] = []
    partial: list[dict[str, str]] = []

    for item in catalog:
        market = item["market"].lower()
        symbol = item["symbol"].lower()
        ko = item["korean_name"].lower()
        en = item["english_name"].lower()

        if q in (symbol, market, ko, en):
            exact.append(item)
        elif symbol.startswith(q) or ko.startswith(q) or en.startswith(q):
            prefix.append(item)
        elif q in symbol or q in market or q in ko or q in en:
            partial.append(item)

    return exact + prefix + partial


def run_scan(top_n: int, units: tuple[int, ...], candle_count: int) -> dict:
    client = UpbitClient()
    progress_bar = st.progress(0.0, text="업비트 원화 마켓 거래대금 상위 종목 조회 중...")

    def on_progress(step: int, total: int, label: str) -> None:
        progress_bar.progress(min(1.0, step / max(1, total)), text=f"분석 데이터 수집 중: {label} ({step}/{total})")

    bundle = client.fetch_multi_market_bundle(
        top_n=top_n,
        units=units,
        count=candle_count,
        progress_callback=on_progress,
    )
    progress_bar.empty()
    result = recommend_top_coins(bundle, top_k=5)
    result["updated_at"] = datetime.now().strftime("%H:%M:%S")
    result["scan_key"] = (top_n, units, candle_count)
    return result


def main() -> None:
    saved_pin = load_saved_pin(ENV_PATH)
    if saved_pin and not st.session_state.get("pin_unlocked", False):
        st.title("🔒 대시보드 접속 잠금")
        st.caption("설정된 모바일/외부 접속 PIN을 입력해 주세요.")
        entered_pin = st.text_input("접속 PIN", type="password", key="unlock_pin_input")
        if st.button("🔓 잠금 해제", type="primary"):
            if entered_pin == saved_pin:
                st.session_state["pin_unlocked"] = True
                st.rerun()
            else:
                st.error("PIN이 일치하지 않습니다.")
        st.stop()

    st.title("📈 업비트 비트코인 & 알트코인 단타 Top 5 추천기")
    st.caption("업비트 거래대금 상위 종목(BTC + 알트코인)을 스캔해 현재 단타에 가장 적합한 5종목과 분봉 차트를 추천합니다.")

    with st.sidebar:
        st.header("⚙️ 스캔 설정")
        top_n = st.slider("스캔 대상 (거래대금 상위 N개)", min_value=8, max_value=20, value=12, step=2)
        selected_units = st.multiselect(
            "분석할 분봉",
            options=[1, 3, 5, 15],
            default=[3, 5, 15],
            format_func=lambda u: f"{u}분봉",
        )
        if not selected_units:
            selected_units = [3, 5, 15]
        units = tuple(sorted(selected_units))

        candle_count = st.slider("조회 캔들 수", min_value=60, max_value=200, value=200, step=20)
        show_bb = st.checkbox("볼린저 밴드 표시", value=True)
        show_vwap = st.checkbox("VWAP 표시", value=True)

        with st.expander("🔍 스캔 조건 필터 (8종 체크)", expanded=False):
            exclude_caution = st.checkbox("⚠️ 투자유의(CAUTION) 종목 제외", value=True)
            rsi_mode = st.selectbox(
                "RSI(14) 구간",
                options=["전체", "과열 제외 (72↓)", "추세 적정 (45~68)", "과매도 반등 (35↓)"],
                index=0,
            )
            min_vol_ratio = st.slider("최소 거래량 배수 (20봉 평균 대비)", min_value=0.0, max_value=3.0, value=0.0, step=0.2)
            min_score = st.slider("최소 종합 점수", min_value=0, max_value=90, value=0, step=5)
            require_ema_bull = st.checkbox("EMA 단기 상승 (9 > 21)만", value=False)
            require_above_vwap = st.checkbox("VWAP 상단 종목만", value=False)
            only_squeeze = st.checkbox("볼린저 스퀴즈(폭 ≤ 0.45%)만", value=False)
            exclude_low_atr = st.checkbox("초저변동 제외 (ATR ≥ 0.08%)", value=False)
            limit_24h_spike = st.checkbox("24h 급등 추격 방지 (+15% 이하만)", value=False)
            only_positive_24h = st.checkbox("24h 상승 종목만 (0%↑)", value=False)
            only_actionable = st.checkbox("실제 진입 가능만 (관망·과열 제외)", value=False)

        st.divider()
        st.header("💰 자금 / 리스크 / 수수료")
        if "capital_input" not in st.session_state:
            st.session_state["capital_input"] = "1,000,000"
        capital_text = st.text_input(
            "총 운용 자금 (원)",
            key="capital_input",
            on_change=format_krw_input_state,
            args=("capital_input", 1_000_000),
            help="천단위 쉼표(,) 및 사칙연산(+,-,*,/) 입력 가능",
        )
        total_capital, capital_ok = evaluate_krw_expression(capital_text, 1_000_000)
        if not capital_ok:
            st.warning("운용 자금 수식이 올바르지 않아 기본값이 적용됩니다.")
        st.caption(f"적용 운용 자금: **{total_capital:,} 원**")

        risk_pct = st.slider("1회 최대 손실 허용률 (%)", min_value=0.2, max_value=5.0, value=1.0, step=0.2)
        max_alloc_pct = st.slider("종목당 최대 비중 (%)", min_value=10, max_value=100, value=30, step=5)
        trade_fee_pct = st.number_input("업비트 거래 수수료 (편도 %)", min_value=0.0, max_value=1.0, value=0.05, step=0.01, format="%.2f")
        include_withdraw_fee = st.checkbox("수익 계산에 원화 출금 수수료 포함", value=True)
        if "withdraw_fee_input" not in st.session_state:
            st.session_state["withdraw_fee_input"] = "1,000"
        withdraw_fee_text = st.text_input(
            "출금 수수료 (원)",
            key="withdraw_fee_input",
            on_change=format_krw_input_state,
            args=("withdraw_fee_input", 1000),
            disabled=not include_withdraw_fee,
        )
        withdraw_fee_krw = float(parse_krw_input(withdraw_fee_text, 1000)) if include_withdraw_fee else 0.0

        st.divider()
        st.header("🤖 AI 채팅 설정")
        if "gemini_api_key_input" not in st.session_state:
            st.session_state["gemini_api_key_input"] = load_saved_gemini_key(ENV_PATH)
        gemini_api_key = st.text_input(
            "Gemini API 키 (선택)",
            key="gemini_api_key_input",
            type="password",
            help="비워두면 내장 지표 분석 엔진이 즉시 답변하며, 키를 입력하면 Gemini AI가 자유 대화로 답변합니다.",
        )
        gemini_model = st.selectbox("Gemini 모델", options=list(GEMINI_MODELS), index=0)
        use_web_search = st.checkbox(
            "🌐 Gemini 실시간 웹 검색 연동",
            value=True,
            help="코인 프로젝트 정보·최신 뉴스·공시·이상거래 이슈 질문 시 Google 검색 결과를 함께 반영합니다.",
        )
        ai_btn_c1, ai_btn_c2 = st.columns(2)
        with ai_btn_c1:
            if st.button("💾 키 저장", use_container_width=True):
                save_gemini_key(ENV_PATH, gemini_api_key)
                st.success(".env에 저장됨" if gemini_api_key.strip() else "저장된 키 삭제됨")
        with ai_btn_c2:
            if st.button("🔌 연결 테스트", use_container_width=True):
                ok, msg = test_gemini_connection(gemini_api_key, model=gemini_model)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

        st.divider()
        with st.expander("📱 폰에서 접속하기 (QR / 외부 URL)", expanded=False):
            mobile_info = load_mobile_access_info()
            if mobile_info.get("lan_url"):
                st.markdown(f"**1. 같은 Wi-Fi 접속:** `{mobile_info['lan_url']}`")
                st.image(make_qr_png(mobile_info["lan_url"]), caption="같은 Wi-Fi용 QR코드", width=180)
            if mobile_info.get("tunnel_url"):
                st.markdown(f"**2. 외부(LTE/5G) 접속:** [{mobile_info['tunnel_url']}]({mobile_info['tunnel_url']})")
                st.image(make_qr_png(mobile_info["tunnel_url"]), caption="외부(LTE/5G)용 QR코드", width=180)
            else:
                st.caption("외부(LTE/5G) URL을 쓰려면 `start_dashboard.py` 또는 `run_dashboard.bat`로 실행하세요.")

            st.markdown("---")
            if "mobile_pin_input" not in st.session_state:
                st.session_state["mobile_pin_input"] = load_saved_pin(ENV_PATH)
            new_pin = st.text_input(
                "🔒 접속 PIN 설정 (선택)",
                key="mobile_pin_input",
                type="password",
                help="외부 URL 접속 시 API 키를 보호하려면 비밀번호를 설정하세요.",
            )
            if st.button("💾 PIN 저장", use_container_width=True):
                save_pin(ENV_PATH, new_pin)
                st.session_state["pin_unlocked"] = True
                st.success("접속 PIN이 저장되었습니다." if new_pin.strip() else "접속 PIN이 해제되었습니다.")

        st.divider()
        auto_refresh = st.checkbox("자동 새로고침", value=False)
        refresh_sec = st.slider("새로고침 주기(초)", min_value=15, max_value=120, value=30, step=15)
        manual_refresh = st.button("🔄 지금 전체 스캔", use_container_width=True)

        st.divider()
        st.info(
            "본 프로그램은 기술적 지표 기반의 참고용 분석 도구이며, "
            "실제 매매 주문 실행이나 투자 자문을 제공하지 않습니다."
        )

    scan_key = (top_n, units, candle_count)
    need_scan = (
        manual_refresh
        or "scan_result" not in st.session_state
        or st.session_state["scan_result"].get("scan_key") != scan_key
    )

    if need_scan:
        try:
            st.session_state["scan_result"] = run_scan(top_n=top_n, units=units, candle_count=candle_count)
            st.session_state.pop("single_coin_override", None)
        except UpbitAPIError as exc:
            st.error(f"업비트 데이터를 가져오지 못했습니다: {exc}")
            st.stop()

    result = st.session_state["scan_result"]
    all_ranked: list[CoinRecommendation] = result["all_ranked"]
    by_market: dict[str, CoinRecommendation] = result["by_market"]

    filtered_ranked = filter_recommendations(
        all_ranked,
        exclude_caution=exclude_caution,
        rsi_mode=rsi_mode,
        min_vol_ratio=float(min_vol_ratio),
        require_ema_bull=require_ema_bull,
        require_above_vwap=require_above_vwap,
        min_score=int(min_score),
        only_squeeze=only_squeeze,
        min_atr_pct=0.08 if exclude_low_atr else 0.0,
        max_change_24h=15.0 if limit_24h_spike else None,
        only_positive_24h=only_positive_24h,
        only_actionable=only_actionable,
    )
    if filtered_ranked:
        top5: list[CoinRecommendation] = filtered_ranked[:5]
    else:
        st.warning("설정한 스캔 조건에 일치하는 종목이 없어 전체 스캔 Top 5를 표시합니다. 사이드바 필터를 완화해 보세요.")
        top5 = result["top_k"]

    st.caption(
        f"마지막 스캔 시각: **{result['updated_at']}** · 스캔 종목 수: **{len(all_ranked)}개** · "
        f"필터 통과: **{len(filtered_ranked)}개** (KRW-BTC 포함)"
    )

    # Top 5 Metric Cards
    st.subheader("🏆 오늘의 단타 추천 Top 5 종목")
    cols = st.columns(len(top5))
    sizing_by_market: dict[str, dict] = {}
    for idx, rec in enumerate(top5):
        sizing = calculate_recommended_buy(
            rec.best,
            total_capital_krw=float(total_capital),
            risk_per_trade_pct=float(risk_pct),
            max_allocation_pct=float(max_alloc_pct),
            trade_fee_pct=float(trade_fee_pct),
            withdraw_fee_krw=withdraw_fee_krw,
        )
        sizing_by_market[rec.market] = sizing
        buy_text = (
            f"{sizing['amount_krw']:,} 원 ({sizing['weight_pct']:.1f}%)"
            if sizing["amount_krw"] > 0
            else "0 원 (진입 보류)"
        )
        net_tp_text = (
            f"{sizing['net_tp_krw']:+,.0f} 원 ({sizing['net_tp_pct']:+.2f}%)"
            if sizing["amount_krw"] > 0
            else "-"
        )
        with cols[idx]:
            caution_badge = " ⚠️유의" if rec.is_caution else ""
            st.metric(
                label=f"#{idx + 1} {rec.korean_name} ({rec.market.replace('KRW-', '')}){caution_badge}",
                value=format_krw(rec.trade_price),
                delta=f"{rec.change_rate_24h:+.2f}% (24h)",
            )
            st.markdown(
                f"**{rec.best.label}** · `{rec.best.score}점`  \n"
                f"{rec.best.signal}  \n"
                f"추천 매수: **`{buy_text}`**  \n"
                f"코인 매수단가: `{format_krw(rec.best.close)}`  \n"
                f"목표 순손익: `{net_tp_text}`  \n"
                f"RSI `{rec.best.rsi14:.1f}` · 거래량 `{rec.best.vol_ratio:.2f}x`"
            )

    # Top 5 Summary Table
    table_rows = [
        {
            "순위": idx + 1,
            "종목명": f"{'⚠️ ' if rec.is_caution else ''}{rec.korean_name} ({rec.market})",
            "현재가": format_krw(rec.trade_price),
            "24h 등락": f"{rec.change_rate_24h:+.2f}%",
            "24h 거래대금": f"{rec.trade_value_24h / 1e8:,.0f} 억",
            "추천 차트": rec.best.label,
            "점수": rec.best.score,
            "신호": rec.best.signal,
            "코인 매수단가": format_krw(rec.best.close),
            "추천 매수금액": f"{sizing_by_market[rec.market]['amount_krw']:,} 원",
            "비중": f"{sizing_by_market[rec.market]['weight_pct']:.1f}%",
            "목표 순수익(수수료후)": (
                f"{sizing_by_market[rec.market]['net_tp_krw']:+,.0f} 원"
                if sizing_by_market[rec.market]["amount_krw"] > 0
                else "-"
            ),
            "추천 전략": rec.best.strategy,
            "RSI(14)": round(rec.best.rsi14, 1),
            "거래량배수": round(rec.best.vol_ratio, 2),
        }
        for idx, rec in enumerate(top5)
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.divider()

    # Detailed Chart Inspector + Coin Search
    st.subheader("🔍 종목별 차트 & 추천 근거 상세 보기")
    search_col1, search_col2 = st.columns([2, 1])
    with search_col1:
        search_query = st.text_input(
            "🔎 종목 검색 (한글명 / 영문명 / 티커)",
            key="coin_search_query",
            placeholder="예: 리플, XRP, 도지코인, SOL, 이더리움 (비워두면 스캔된 Top N 목록 표시)",
        ).strip()

    selected_rec: CoinRecommendation | None = None
    selected_market = all_ranked[0].market

    if search_query:
        try:
            catalog = load_krw_catalog()
        except UpbitAPIError:
            catalog = [
                {
                    "market": rec.market,
                    "symbol": rec.market.removeprefix("KRW-"),
                    "korean_name": rec.korean_name,
                    "english_name": rec.market,
                }
                for rec in all_ranked
            ]
        matches = filter_market_catalog(catalog, search_query)
        catalog_map = {item["market"]: item for item in catalog}

        if not matches:
            st.warning(f"'{search_query}'와 일치하는 업비트 원화 마켓 종목이 없습니다. 스캔된 종목을 표시합니다.")
        else:
            match_markets = [item["market"] for item in matches]

            def format_search_option(m: str) -> str:
                if m in by_market:
                    rec = by_market[m]
                    star = "★ " if rec in top5 else ""
                    return f"{star}{rec.korean_name} ({m}) — {rec.best.label} {rec.best.score}점 ({rec.best.signal})"
                info = catalog_map[m]
                return f"{info['korean_name']} ({m}) — {info['english_name']} [실시간 조회]"

            with search_col2:
                refresh_searched = st.button("🔄 검색 종목 새로고침", use_container_width=True)

            selected_market = st.selectbox(
                f"검색 결과 ({len(matches)}개)",
                options=match_markets,
                index=0,
                format_func=format_search_option,
            )

            if selected_market in by_market and not refresh_searched:
                selected_rec = by_market[selected_market]
            else:
                searched_cache: dict[tuple[str, tuple[int, ...], int], CoinRecommendation] = st.session_state.setdefault(
                    "searched_coins", {}
                )
                cache_key = (selected_market, units, candle_count)
                if refresh_searched or cache_key not in searched_cache:
                    info = catalog_map[selected_market]
                    try:
                        with st.spinner(f"{info['korean_name']} ({selected_market}) 시세 및 분봉 데이터를 조회 중입니다..."):
                            single_data = UpbitClient().fetch_single_market_data(
                                market=selected_market,
                                korean_name=info["korean_name"],
                                units=units,
                                count=candle_count,
                                is_caution=bool(info.get("is_caution", False)),
                            )
                            analyzed = analyze_single_coin(selected_market, single_data)
                        if analyzed is not None:
                            searched_cache[cache_key] = analyzed
                    except UpbitAPIError as exc:
                        st.error(f"{selected_market} 데이터를 가져오지 못했습니다: {exc}")
                selected_rec = searched_cache.get(cache_key)
                if selected_rec is not None and selected_market not in by_market:
                    st.caption(f"🔎 검색 종목 실시간 조회 결과: **{selected_rec.korean_name} ({selected_market})**")

    if selected_rec is None:
        market_options = [rec.market for rec in all_ranked]
        selected_market = st.selectbox(
            "상세 분석할 종목을 선택하세요 (기본값: 1위 추천 종목)",
            options=market_options,
            index=0,
            format_func=lambda m: (
                f"{'★ ' if by_market[m] in top5 else ''}"
                f"{by_market[m].korean_name} ({m}) — "
                f"{by_market[m].best.label} {by_market[m].best.score}점 ({by_market[m].best.signal})"
            ),
        )
        selected_rec = by_market[selected_market]

    single_overrides: dict[tuple[str, tuple[int, ...], int], CoinRecommendation] = st.session_state.setdefault(
        "single_coin_override", {}
    )
    single_key = (selected_market, units, candle_count)
    if single_key in single_overrides:
        selected_rec = single_overrides[single_key]

    rf_c1, rf_c2, rf_c3 = st.columns([1.3, 1.4, 1.3])
    with rf_c1:
        refresh_this_coin = st.button(f"🔄 {selected_rec.korean_name} 즉시 새로고침", use_container_width=True)
    with rf_c2:
        single_auto_refresh = st.checkbox("⏱️ 이 종목 자동 새로고침", value=False)
    with rf_c3:
        single_refresh_sec = st.selectbox(
            "갱신 주기",
            options=[5, 10, 15],
            index=1,
            format_func=lambda s: f"{s}초마다 갱신",
            disabled=not single_auto_refresh,
            label_visibility="collapsed",
        )

    pending_single_market = st.session_state.pop("refresh_single_market", None)
    if refresh_this_coin or pending_single_market == selected_market:
        try:
            with st.spinner(f"{selected_rec.korean_name} ({selected_market}) 실시간 차트·수급 새로고침 중..."):
                fresh_data = UpbitClient().fetch_single_market_data(
                    market=selected_market,
                    korean_name=selected_rec.korean_name,
                    units=units,
                    count=candle_count,
                    is_caution=selected_rec.is_caution,
                )
                fresh_rec = analyze_single_coin(selected_market, fresh_data)
            if fresh_rec is not None:
                single_overrides[single_key] = fresh_rec
                selected_rec = fresh_rec
                st.session_state.setdefault("flow_cache", {}).pop(selected_market, None)
                load_kimchi_premium.clear()
                st.toast(f"🔄 {selected_rec.korean_name} 최신화 완료 ({format_krw(selected_rec.trade_price)})")
                if selected_rec.best.score >= 75:
                    st.toast(f"🔥 {selected_rec.korean_name} {selected_rec.best.label} {selected_rec.best.score}점 ({selected_rec.best.signal})!")
        except UpbitAPIError as exc:
            st.warning(f"종목 새로고침 실패: {exc}")

    avail_units = sorted(selected_rec.by_unit.keys())
    if selected_rec.is_caution:
        st.warning(f"⚠️ **{selected_rec.korean_name} ({selected_market})** 은(는) 업비트 **투자유의 지정 종목**입니다. 급등락·입출금 제한에 유의하세요.")
    selected_unit = st.radio(
        "분봉 선택",
        options=avail_units,
        index=avail_units.index(selected_rec.best.unit),
        format_func=lambda u: f"{u}분봉 ({selected_rec.by_unit[u].score}점 - {selected_rec.by_unit[u].signal})",
        horizontal=True,
    )
    analysis = selected_rec.by_unit[selected_unit]
    flow_cache: dict[str, dict] = st.session_state.setdefault("flow_cache", {})
    if selected_market not in flow_cache:
        try:
            flow_client = UpbitClient()
            ob = flow_client.get_orderbook_summary(market=selected_market)
            ticks = flow_client.get_recent_trades(market=selected_market, count=200)
            flow_cache[selected_market] = analyze_flow_and_anomalies(ob, ticks, analysis)
        except UpbitAPIError:
            pass
    flow_summary = flow_cache.get(selected_market)
    early_wallet_reports = [
        st.session_state.get("wallet_reports_cache", {}).get(f"{w['chain']}:{w['address'].lower()}")
        for w in st.session_state.get("wallet_watchlist", load_watchlist(WATCHLIST_PATH))
    ]
    early_wallet_reports = [w for w in early_wallet_reports if w is not None]
    briefing = build_signal_briefing(analysis, flow_summary=flow_summary, wallet_reports=early_wallet_reports)

    kst_now = datetime.now(timezone(timedelta(hours=9))).strftime("%m월 %d일 %H:%M KST")
    with st.container(border=True):
        st.caption(f"{kst_now} · 현재가 **{format_krw(selected_rec.trade_price)}**")
        st.markdown(f"{briefing['line1']}  \n{briefing['line2']}")

    detail_sizing = calculate_recommended_buy(
        analysis,
        total_capital_krw=float(total_capital),
        risk_per_trade_pct=float(risk_pct),
        max_allocation_pct=float(max_alloc_pct),
        trade_fee_pct=float(trade_fee_pct),
        withdraw_fee_krw=withdraw_fee_krw,
    )

    info_col1, info_col2 = st.columns([1.2, 1.8])
    with info_col1:
        st.markdown(f"**선택 차트:** `{selected_rec.korean_name} ({selected_market}) {analysis.label}`")
        st.markdown(f"**신호 / 전략:** `{analysis.signal}` · `{analysis.strategy}`")
        st.markdown(f"**종합 점수:** `{analysis.score}점 / 100점`")
        st.markdown(
            f"**추천 매수금액:** `{detail_sizing['amount_krw']:,} 원` "
            f"(`{detail_sizing['weight_pct']:.1f}%`, 예상 `{detail_sizing['est_qty']:.6f}`개)  \n"
            f"**코인 매수단가:** `{format_krw(analysis.close)}`  \n"
            f"*(산출 근거: {detail_sizing['note']})*"
        )
        if detail_sizing["amount_krw"] > 0:
            st.markdown(
                f"**수수료 반영 예상 손익:**  \n"
                f"- 목표가 도달 시: `{detail_sizing['net_tp_krw']:+,.0f} 원` (`{detail_sizing['net_tp_pct']:+.2f}%`)  \n"
                f"- 손절가 도달 시: `{detail_sizing['net_sl_krw']:+,.0f} 원` (`{detail_sizing['net_sl_pct']:+.2f}%`)  \n"
                f"- 예상 차감 수수료(거래+출금): `{detail_sizing['total_fee_krw']:,.0f} 원`"
            )
        st.markdown(
            f"**ATR 기반 참고 구간:**\n"
            f"- 목표가 참고: `{format_krw(analysis.take_profit)}`\n"
            f"- 손절가 참고: `{format_krw(analysis.stop_loss)}`"
        )
    with info_col2:
        st.markdown("**선정 근거:**")
        for reason in analysis.reasons:
            st.markdown(f"- {reason}")

    ema_c1, ema_c2, ema_c3, ema_c4 = st.columns(4)
    ema_c1.metric("EMA 9 (단기)", format_krw(analysis.ema9))
    ema_c2.metric("EMA 21 (중기)", format_krw(analysis.ema21))
    ema_c3.metric("EMA 50 (추세)", format_krw(analysis.ema50))
    ema_c4.metric("VWAP (거래량가중평균)", format_krw(analysis.vwap))

    # Custom Buy/Sell PnL Simulator
    st.subheader("🧮 내 매수 / 매도 예상 손익 계산기")
    st.caption("금액 입력칸에 `300,000 + 150,000`, `1000000 * 0.3` 등 사칙연산(`+`, `-`, `*`, `/`, `()`)을 입력하고 Enter를 누르면 자동 계산 및 천단위 쉼표가 적용됩니다.")
    default_buy = detail_sizing["amount_krw"] if detail_sizing["amount_krw"] > 0 else 300_000
    default_sell = int(round(default_buy * 1.015, -2))
    if "my_buy_input" not in st.session_state:
        st.session_state["my_buy_input"] = f"{default_buy:,}"
    if "my_sell_input" not in st.session_state:
        st.session_state["my_sell_input"] = f"{default_sell:,}"

    calc_c1, calc_c2, calc_c3, calc_c4 = st.columns(4)
    with calc_c1:
        my_buy_text = st.text_input(
            "내 매수 금액 (원)",
            key="my_buy_input",
            on_change=format_krw_input_state,
            args=("my_buy_input", default_buy),
        )
        my_buy_krw, buy_ok = evaluate_krw_expression(my_buy_text, default_buy)
        if not buy_ok:
            st.warning("매수 금액 수식을 확인해 주세요.")
        st.caption(f"적용: **{my_buy_krw:,} 원**")
    with calc_c2:
        my_sell_text = st.text_input(
            "예상 매도 금액 (원)",
            key="my_sell_input",
            on_change=format_krw_input_state,
            args=("my_sell_input", default_sell),
        )
        my_sell_krw, sell_ok = evaluate_krw_expression(my_sell_text, default_sell)
        if not sell_ok:
            st.warning("매도 금액 수식을 확인해 주세요.")
        st.caption(f"적용: **{my_sell_krw:,} 원**")

    my_pnl = simulate_trade_pnl(
        buy_amount_krw=float(my_buy_krw),
        sell_amount_krw=float(my_sell_krw),
        trade_fee_pct=float(trade_fee_pct),
        withdraw_fee_krw=withdraw_fee_krw,
    )
    with calc_c3:
        st.metric(
            "수수료 차감 후 순손익",
            f"{my_pnl['net_pnl_krw']:+,.0f} 원",
            f"{my_pnl['net_pnl_pct']:+.2f}%",
        )
    with calc_c4:
        st.metric(
            "총 차감 수수료 (거래+출금)",
            f"{my_pnl['total_fee_krw']:,.0f} 원",
            f"매수 {my_pnl['buy_fee_krw']:,.0f} + 매도 {my_pnl['sell_fee_krw']:,.0f} + 출금 {withdraw_fee_krw:,.0f}",
        )

    fig = build_chart(
        market_label=f"{selected_rec.korean_name} ({selected_market})",
        analysis=analysis,
        show_bb=show_bb,
        show_vwap=show_vwap,
        recent_low=briefing["recent_low"],
        recent_high=briefing["recent_high"],
    )
    st.plotly_chart(fig, use_container_width=True)

    # Real-time Whale Flow & Anomaly Inspector
    st.divider()
    flow_head_c1, flow_head_c2 = st.columns([4, 1])
    with flow_head_c1:
        st.subheader(f"🛡️ 실시간 수급 · 대량 체결(고래) · 이상거래 점검 ({selected_rec.korean_name})")
    with flow_head_c2:
        if st.button("🔄 수급/체결 새로고침", use_container_width=True):
            flow_cache.pop(selected_market, None)
            st.rerun()

    kimchi_info = load_kimchi_premium(selected_market.removeprefix("KRW-"), selected_rec.trade_price)
    if flow_summary:
        fc1, fc2, fc3, fc4, fc5 = st.columns(5)
        fc1.metric("매수 체결 비중 (최근 200건)", f"{flow_summary['buy_share_pct']:.1f}%")
        fc2.metric("순매수 대금 (매수-매도)", f"{flow_summary['net_flow_krw']:+,.0f} 원")
        fc3.metric(
            "대량(고래) 체결 건수",
            f"매수 {flow_summary['whale_buy_count']}건 / 매도 {flow_summary['whale_sell_count']}건",
            f"매도 {flow_summary['whale_sell_krw'] / 1e4:,.0f}만원",
        )
        fc4.metric(
            "호가 매수잔량 비중",
            f"{flow_summary['bid_ratio']:.1f}%",
            f"스프레드 {flow_summary['spread_pct']:.3f}%",
        )
        if kimchi_info:
            fc5.metric(
                "🌏 김치프리미엄",
                f"{kimchi_info['premium_pct']:+.2f}%",
                f"해외 {format_krw(kimchi_info['global_krw'])}",
            )
        else:
            fc5.metric("🌏 김치프리미엄", "조회 불가", "Binance 미상장/지연")

        for alert_msg in flow_summary["alerts"]:
            if "정상" in alert_msg:
                st.success(f"✅ {alert_msg}")
            else:
                st.warning(f"⚠️ {alert_msg}")

        with st.expander("📋 대량 체결 TOP 10 & 주요 호가벽 상세 보기", expanded=False):
            tbl_c1, tbl_c2 = st.columns([1.4, 1.0])
            with tbl_c1:
                st.markdown("**🐋 최근 대량 체결 TOP 10**")
                top_trade_rows = [
                    {
                        "시각(UTC)": t["time_utc"],
                        "구분": t["side"],
                        "체결가": format_krw(t["price"]),
                        "수량": round(t["volume"], 4),
                        "체결금액": f"{t['notional_krw']:,.0f} 원",
                    }
                    for t in flow_summary["top_trades"]
                ]
                st.dataframe(pd.DataFrame(top_trade_rows), use_container_width=True, hide_index=True)
            with tbl_c2:
                st.markdown("**🧱 주요 매도벽 / 매수벽**")
                wall_rows = [
                    {
                        "구분": w["구분"],
                        "가격": format_krw(w["가격"]),
                        "수량": round(w["수량"], 4),
                        "규모": f"{w['규모(원)'] / 1e4:,.0f} 만원",
                    }
                    for w in (flow_summary["ask_walls"] + flow_summary["bid_walls"])
                ]
                st.dataframe(pd.DataFrame(wall_rows), use_container_width=True, hide_index=True)

    # Real-time Coin News, Upbit Notices & Risk/Issue Alerts
    st.divider()
    coin_symbol = selected_market.removeprefix("KRW-")
    news_head_c1, news_head_c2 = st.columns([4, 1])
    with news_head_c1:
        st.subheader(f"📰 실시간 최신 뉴스 · 업비트 공지 · 호재/악재 경보 ({selected_rec.korean_name})")
    with news_head_c2:
        if st.button("🔄 뉴스 새로고침", use_container_width=True):
            load_coin_news_digest.clear()
            st.rerun()

    news_digest = load_coin_news_digest(selected_rec.korean_name, coin_symbol)
    if news_digest.get("risk_hits"):
        st.warning(f"🚨 **뉴스 리스크 키워드 감지:** `{', '.join(news_digest['risk_hits'])}` — 변동성 및 악재 여부를 반드시 확인하세요.")
    if news_digest.get("issue_hits"):
        st.info(f"📌 **주요 이슈 키워드 감지:** `{', '.join(news_digest['issue_hits'])}`")

    n_col1, n_col2 = st.columns([1.4, 1.0])
    with n_col1:
        st.markdown(f"**최신 뉴스 TOP 5** *(갱신 {news_digest.get('updated_at', '-')})*")
        if news_digest.get("news"):
            for it in news_digest["news"]:
                pub_short = it["pubDate"][:16] if it.get("pubDate") else ""
                st.markdown(f"- [{it['title']}]({it['link']}) `{pub_short}`")
        else:
            st.caption("조회된 최신 뉴스가 없습니다.")
    with n_col2:
        st.markdown("**📢 업비트 공지 · 입출금/유의 관련**")
        if news_digest.get("upbit_notices"):
            for it in news_digest["upbit_notices"]:
                pub_short = it["pubDate"][:16] if it.get("pubDate") else ""
                st.markdown(f"- [{it['title']}]({it['link']}) `{pub_short}`")
        else:
            st.caption("최근 특이 업비트 공지/입출금 이슈 보도 없음")

    # On-chain Wallet Tracker & Depletion ETA
    st.divider()
    with st.expander("🔗 온체인 전자지갑 추적 · 대량 출금 & 소진 예상 시간", expanded=False):
        st.caption("Base, BNB(BSC), Ethereum, Arbitrum, Optimism, Polygon 체인의 `0x...` 지갑 잔량과 최근 출금 속도를 추적합니다. (무료 공개 API)")
        watchlist: list[dict[str, str]] = st.session_state.setdefault(
            "wallet_watchlist", load_watchlist(WATCHLIST_PATH)
        )
        w_c1, w_c2, w_c3, w_c4 = st.columns([1.1, 2.2, 1.2, 0.9])
        with w_c1:
            new_chain = st.selectbox("네트워크", options=list(CHAIN_CONFIGS.keys()), key="new_wallet_chain")
        with w_c2:
            new_addr = st.text_input("지갑 주소 (0x...)", key="new_wallet_addr", placeholder="0x20e621...")
        with w_c3:
            new_label = st.text_input("별칭 (예: 재단 지갑 1)", key="new_wallet_label")
        with w_c4:
            st.write("")
            st.write("")
            add_wallet = st.button("➕ 지갑 추가", use_container_width=True)

        if add_wallet:
            if not is_valid_evm_address(new_addr):
                st.error("올바른 EVM 지갑 주소(`0x`로 시작하는 42자)를 입력해 주세요.")
            else:
                entry = {"chain": new_chain, "address": new_addr.strip(), "label": new_label.strip() or new_addr.strip()[:10]}
                if not any(w["address"].lower() == entry["address"].lower() and w["chain"] == entry["chain"] for w in watchlist):
                    watchlist.append(entry)
                    save_watchlist(WATCHLIST_PATH, watchlist)
                    st.success(f"{entry['label']} ({entry['chain']}) 추가됨")

        wallet_reports_cache: dict[str, dict] = st.session_state.setdefault("wallet_reports_cache", {})
        if watchlist:
            w_act1, w_act2 = st.columns([1, 4])
            with w_act1:
                refresh_wallets = st.button("🔄 전체 지갑 조회", use_container_width=True)
            for idx, w in enumerate(watchlist):
                w_key = f"{w['chain']}:{w['address'].lower()}"
                if refresh_wallets or w_key not in wallet_reports_cache:
                    try:
                        with st.spinner(f"[{w['chain']}] {w['label']} 온체인 조회 중..."):
                            wallet_reports_cache[w_key] = fetch_wallet_report(
                                address=w["address"], chain=w["chain"], label=w["label"]
                            )
                    except Exception as exc:
                        st.warning(f"{w['label']} 조회 실패: {exc}")

                rep = wallet_reports_cache.get(w_key)
                if rep:
                    h_c1, h_c2 = st.columns([5, 1])
                    with h_c1:
                        nat_txt = f"{rep['native_balance']:.4f} {rep['native_symbol']}" if rep["native_balance"] is not None else "-"
                        st.markdown(
                            f"**[{rep['chain']}] {rep['label']}** (`{rep['address']}`) · 네이티브 잔액: `{nat_txt}` · "
                            f"[탐색기]({rep['explorer_url']}) *(갱신 {rep['updated_at']})*"
                        )
                    with h_c2:
                        if st.button("🗑️ 삭제", key=f"del_w_{idx}", use_container_width=True):
                            watchlist.pop(idx)
                            save_watchlist(WATCHLIST_PATH, watchlist)
                            wallet_reports_cache.pop(w_key, None)
                            st.rerun()

                    for dn in rep.get("depletion_notes", []):
                        st.info(f"⏱️ {dn}")
                    for al in rep.get("alerts", []):
                        if "⚠️" in al:
                            st.warning(al)
                        else:
                            st.success(f"✅ {al}")

                    if rep.get("tokens"):
                        tok_df = pd.DataFrame(
                            [{"토큰": t["symbol"], "이름": t["name"], "보유 잔량": round(t["balance"], 4)} for t in rep["tokens"][:8]]
                        )
                        st.dataframe(tok_df, use_container_width=True, hide_index=True)
                    if rep.get("transfers"):
                        tx_df = pd.DataFrame(
                            [{k: v for k, v in row.items() if k != "tx_hash"} for row in rep["transfers"][:10]]
                        )
                        st.dataframe(tx_df, use_container_width=True, hide_index=True)
        else:
            st.info("등록된 지갑이 없습니다. 위에서 `0x...` 지갑 주소를 추가하면 잔량·출금 속도·소진 예상 시간을 실시간 추적합니다.")

    wallet_reports_list = [
        st.session_state.get("wallet_reports_cache", {}).get(f"{w['chain']}:{w['address'].lower()}")
        for w in st.session_state.get("wallet_watchlist", [])
    ]
    wallet_reports_list = [w for w in wallet_reports_list if w is not None]

    # Mock Trade Journal
    with st.expander("📒 단타 메모 / 모의 진입 기록장", expanded=False):
        journal: list[dict] = st.session_state.setdefault("trade_journal", load_journal(JOURNAL_PATH))
        j_c1, j_c2, j_c3 = st.columns([2.5, 1.2, 1.0])
        with j_c1:
            memo_note = st.text_input("진입 메모", key="journal_memo_input", placeholder="예: 5분봉 EMA 정배열 + 거래량 돌파")
        with j_c2:
            sim_outcome = st.selectbox("상태", options=["진행중", "익절", "손절", "보류"], key="journal_status_input")
        with j_c3:
            st.write("")
            st.write("")
            if st.button("📝 현재 종목 기록", use_container_width=True):
                entry_amt = detail_sizing["amount_krw"] if detail_sizing["amount_krw"] > 0 else 300_000
                journal.insert(
                    0,
                    {
                        "시각": datetime.now().strftime("%m-%d %H:%M"),
                        "종목": f"{selected_rec.korean_name} ({selected_market})",
                        "차트": analysis.label,
                        "점수": analysis.score,
                        "진입가": round(analysis.close, 2),
                        "목표가": round(analysis.take_profit, 2),
                        "손절가": round(analysis.stop_loss, 2),
                        "매수금액": entry_amt,
                        "상태": sim_outcome,
                        "메모": memo_note.strip() or analysis.strategy,
                    },
                )
                save_journal(JOURNAL_PATH, journal)
                st.success("모의 진입 기록이 저장되었습니다.")

        if journal:
            closed = [j for j in journal if j["상태"] in ("익절", "손절")]
            wins = sum(1 for j in closed if j["상태"] == "익절")
            win_rate = (wins / len(closed) * 100.0) if closed else 0.0
            st.caption(f"총 기록: **{len(journal)}건** · 종료 거래: **{len(closed)}건** · 승률: **{win_rate:.1f}%**")
            st.dataframe(pd.DataFrame(journal), use_container_width=True, hide_index=True)
            if st.button("🗑️ 기록장 전체 비우기"):
                journal.clear()
                save_journal(JOURNAL_PATH, journal)
                st.rerun()
        else:
            st.info("기록된 모의 단타 내역이 없습니다. 위 버튼으로 현재 종목을 기록해 보세요.")

    # Interactive Coin Chat Window
    st.divider()
    chat_head_c1, chat_head_c2 = st.columns([4, 1])
    with chat_head_c1:
        st.subheader(f"💬 종목 상담 AI 채팅 ({selected_rec.korean_name} · {analysis.label})")
        mode_label = "Gemini AI 연동" if gemini_api_key.strip() else "실시간 지표 기반 즉시 답변 (API 키 불필요)"
        st.caption(f"현재 보고 있는 종목과 Top 5 데이터를 기준으로 질문에 답변합니다. · 모드: **{mode_label}**")
    with chat_head_c2:
        if st.button("🗑️ 대화 초기화", use_container_width=True):
            st.session_state["coin_chat_messages"] = []
            st.rerun()

    if "coin_chat_messages" not in st.session_state:
        st.session_state["coin_chat_messages"] = [
            {
                "role": "assistant",
                "content": (
                    f"안녕하세요! 현재 선택된 **{selected_rec.korean_name} ({selected_market}, {analysis.label})** "
                    f"또는 **Top 5 종목**에 대해 궁금한 점을 물어보세요."
                ),
            }
        ]

    quick_questions = [
        "오늘 호재/악재 3줄 브리핑",
        "대량 매도/매수 세력 점검",
        "이상거래·주의 신호 확인",
        "RSI·MACD·매수전략 브리핑",
    ]
    q_cols = st.columns(len(quick_questions))
    queued_prompt: str | None = None
    for idx, q_text in enumerate(quick_questions):
        if q_cols[idx].button(q_text, key=f"quick_q_{idx}", use_container_width=True):
            queued_prompt = q_text

    chat_box = st.container(height=360)
    with chat_box:
        for msg in st.session_state["coin_chat_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    typed_prompt = st.chat_input(f"{selected_rec.korean_name} ({selected_market}) 또는 Top 5에 대해 물어보세요...")
    user_prompt = typed_prompt or queued_prompt

    if user_prompt:
        st.session_state["coin_chat_messages"].append({"role": "user", "content": user_prompt})
        with chat_box:
            with st.chat_message("user"):
                st.markdown(user_prompt)

            with st.chat_message("assistant"):
                reply_text = ""
                if gemini_api_key.strip():
                    try:
                        with st.spinner("AI가 실시간 차트·수급 데이터 및 웹 검색으로 분석 중입니다..."):
                            ctx = build_market_context(
                                selected_rec,
                                analysis,
                                detail_sizing,
                                top5,
                                flow_summary=flow_summary,
                                kimchi_info=kimchi_info,
                                wallet_reports=wallet_reports_list,
                                news_digest=news_digest,
                            )
                            reply_text = ask_gemini_with_context(
                                api_key=gemini_api_key,
                                question=user_prompt,
                                history=st.session_state["coin_chat_messages"][:-1],
                                context=ctx,
                                model=gemini_model,
                                use_web_search=use_web_search,
                            )
                    except Exception as exc:
                        st.warning(f"Gemini API 호출에 실패해 내장 지표 분석으로 답변합니다. ({exc})")

                if not reply_text:
                    reply_text = answer_rule_based(
                        question=user_prompt,
                        selected_rec=selected_rec,
                        analysis=analysis,
                        sizing=detail_sizing,
                        top5=top5,
                        flow_summary=flow_summary,
                        kimchi_info=kimchi_info,
                        wallet_reports=wallet_reports_list,
                        news_digest=news_digest,
                    )
                st.markdown(reply_text)

        st.session_state["coin_chat_messages"].append({"role": "assistant", "content": reply_text})

    if auto_refresh:
        time.sleep(refresh_sec)
        st.session_state.pop("scan_result", None)
        st.rerun()
    elif single_auto_refresh:
        time.sleep(single_refresh_sec)
        st.session_state["refresh_single_market"] = selected_market
        st.rerun()


if __name__ == "__main__":
    main()
