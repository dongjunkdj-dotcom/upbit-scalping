"""Technical indicator calculation and scalping chart recommendation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class TimeframeAnalysis:
    """Analysis result and recommendation score for a single candle timeframe."""

    unit: int
    label: str
    score: int
    signal: str
    strategy: str
    close: float
    rsi14: float
    ema9: float
    ema21: float
    ema50: float
    macd_hist: float
    bb_width_pct: float
    atr14: float
    atr_pct: float
    vol_ratio: float
    vwap: float
    stop_loss: float
    take_profit: float
    reasons: list[str] = field(default_factory=list)
    df: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute EMA, RSI, MACD, Bollinger Bands, ATR, VWAP, and volume ratio."""
    out = df.copy()

    close = out["close"]
    high = out["high"]
    low = out["low"]
    volume = out["volume"]

    # Exponential Moving Averages
    out["ema9"] = close.ewm(span=9, adjust=False).mean()
    out["ema21"] = close.ewm(span=21, adjust=False).mean()
    out["ema50"] = close.ewm(span=50, adjust=False).mean()

    # RSI (14) with Wilder's smoothing
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, pd.NA)
    out["rsi14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # Bollinger Bands (20, 2)
    out["bb_mid"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    out["bb_upper"] = out["bb_mid"] + (2.0 * bb_std)
    out["bb_lower"] = out["bb_mid"] - (2.0 * bb_std)
    out["bb_width_pct"] = ((out["bb_upper"] - out["bb_lower"]) / out["bb_mid"]) * 100.0

    # ATR (14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    out["atr_pct"] = (out["atr14"] / close) * 100.0

    # Volume ratio vs 20-candle average
    vol_ma20 = volume.rolling(20).mean()
    out["vol_ratio"] = (volume / vol_ma20.replace(0.0, pd.NA)).fillna(1.0)

    # Rolling intraday VWAP (reset at 09:00 KST, matching Upbit daily open)
    typical_price = (high + low + close) / 3.0
    tp_vol = typical_price * volume
    if "timestamp" in out.columns and pd.api.types.is_datetime64_any_dtype(out["timestamp"]):
        trading_day = (out["timestamp"] - pd.Timedelta(hours=9)).dt.date
        cum_tp_vol = tp_vol.groupby(trading_day).cumsum()
        cum_vol = volume.groupby(trading_day).cumsum().replace(0.0, pd.NA)
    else:
        cum_tp_vol = tp_vol.cumsum()
        cum_vol = volume.cumsum().replace(0.0, pd.NA)
    out["vwap"] = (cum_tp_vol / cum_vol).fillna(close)

    return out


def analyze_timeframe(unit: int, raw_df: pd.DataFrame) -> TimeframeAnalysis:
    """Score a timeframe for BTC scalping suitability and recommend a strategy."""
    df = add_indicators(raw_df)
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else latest

    close = float(latest["close"])
    ema9 = float(latest["ema9"])
    ema21 = float(latest["ema21"])
    ema50 = float(latest["ema50"])
    rsi14 = float(latest["rsi14"])
    macd_hist = float(latest["macd_hist"])
    prev_macd_hist = float(prev["macd_hist"])
    bb_upper = float(latest["bb_upper"]) if pd.notna(latest["bb_upper"]) else close
    bb_lower = float(latest["bb_lower"]) if pd.notna(latest["bb_lower"]) else close
    bb_width_pct = float(latest["bb_width_pct"]) if pd.notna(latest["bb_width_pct"]) else 0.0
    atr14 = float(latest["atr14"]) if pd.notna(latest["atr14"]) else close * 0.002
    atr_pct = float(latest["atr_pct"]) if pd.notna(latest["atr_pct"]) else 0.2
    vol_ratio = float(latest["vol_ratio"]) if pd.notna(latest["vol_ratio"]) else 1.0
    vwap = float(latest["vwap"])

    reasons: list[str] = []

    # 1. Trend Alignment (0 - 25)
    trend_score = 0
    bull_aligned = ema9 > ema21 > ema50
    bear_aligned = ema9 < ema21 < ema50
    above_vwap = close >= vwap

    if bull_aligned:
        trend_score += 18
        reasons.append("EMA 9/21/50 정배열로 단기 상승 추세가 뚜렷함")
    elif ema9 > ema21:
        trend_score += 12
        reasons.append("EMA 9 > 21 단기 골든 정렬 유지")
    elif bear_aligned:
        trend_score += 8
        reasons.append("EMA 9/21/50 역배열(하락 압력 구간)")
    else:
        trend_score += 5
        reasons.append("이동평균선 혼조세(박스권 가능성)")

    if above_vwap:
        trend_score += 7
        reasons.append("현재가가 VWAP 상단에 위치해 매수세 우위")
    else:
        reasons.append("현재가가 VWAP 하단에 위치")

    # 2. Momentum Timing (0 - 25)
    momentum_score = 0
    macd_rising = macd_hist > prev_macd_hist

    if 48 <= rsi14 <= 66:
        momentum_score += 15
        reasons.append(f"RSI({rsi14:.1f})가 추세 추종에 유리한 중립~강세 구간")
    elif rsi14 <= 32:
        momentum_score += 14
        reasons.append(f"RSI({rsi14:.1f}) 과매도 구간 — 단기 기술적 반등 주시")
    elif rsi14 >= 72:
        momentum_score += 6
        reasons.append(f"RSI({rsi14:.1f}) 과매수 구간 — 추격 매수 주의")
    else:
        momentum_score += 9

    if macd_hist > 0 and macd_rising:
        momentum_score += 10
        reasons.append("MACD 히스토그램 양수 전환/확대 중")
    elif macd_rising:
        momentum_score += 6
        reasons.append("MACD 히스토그램 반등 흐름")

    # 3. Volume Confirmation (0 - 25)
    if vol_ratio >= 1.8:
        vol_score = 25
        reasons.append(f"거래량이 최근 20봉 평균 대비 {vol_ratio:.2f}배 급증")
    elif vol_ratio >= 1.2:
        vol_score = 18
        reasons.append(f"거래량이 평균 대비 {vol_ratio:.2f}배로 활발함")
    elif vol_ratio >= 0.8:
        vol_score = 11
    else:
        vol_score = 5
        reasons.append(f"거래량이 평균 대비 {vol_ratio:.2f}배로 한산함")

    # 4. Volatility & Bollinger Squeeze (0 - 25)
    volat_score = 0
    if 0.08 <= atr_pct <= 0.65:
        volat_score += 15
    elif atr_pct > 0.65:
        volat_score += 10
        reasons.append(f"ATR 변동성({atr_pct:.2f}%)이 높아 슬리피지/손절폭 주의")
    else:
        volat_score += 6
        reasons.append(f"ATR 변동성({atr_pct:.2f}%)이 낮아 단타 수익폭 제한적")

    if bb_width_pct > 0:
        if close >= bb_upper * 0.999 and vol_ratio >= 1.2:
            volat_score += 10
            reasons.append("볼린저 밴드 상단 돌파 시도")
        elif bb_width_pct <= 0.45:
            volat_score += 9
            reasons.append(f"볼린저 밴드 폭({bb_width_pct:.2f}%) 수축 — 변동성 돌파 대기")
        elif close <= bb_lower * 1.001:
            volat_score += 8
            reasons.append("볼린저 밴드 하단 터치(반등 여부 확인 구간)")
        else:
            volat_score += 5

    total_score = max(0, min(100, trend_score + momentum_score + vol_score + volat_score))

    # Determine Signal & Strategy Label
    if rsi14 >= 72:
        signal = "과열 / 차익실현 주의"
        strategy = "단기 과열 구간 (눌림 대기)"
    elif bull_aligned and above_vwap and macd_hist > 0 and vol_ratio >= 1.2:
        signal = "매수 우위 (추세 추종)"
        strategy = "EMA 정배열 + 거래량 돌파"
    elif rsi14 <= 33 and macd_rising:
        signal = "단기 반등 노림"
        strategy = "RSI 과매도 + 볼린저 하단 반등"
    elif bb_width_pct <= 0.45 and vol_ratio >= 1.1:
        signal = "돌파 대기 (스퀴즈)"
        strategy = "볼린저 스퀴즈 변동성 돌파"
    elif total_score >= 65 and ema9 > ema21:
        signal = "매수 관심 (눌림목)"
        strategy = "EMA 단기 지지 눌림목"
    else:
        signal = "관망 권장"
        strategy = "방향성 탐색 / 저거래량 박스권"

    # Reference Risk Levels (ATR based, not financial advice)
    stop_loss = max(0.0, close - (1.5 * atr14))
    take_profit = close + (2.2 * atr14)

    return TimeframeAnalysis(
        unit=unit,
        label=f"{unit}분봉",
        score=total_score,
        signal=signal,
        strategy=strategy,
        close=close,
        rsi14=rsi14,
        ema9=ema9,
        ema21=ema21,
        ema50=ema50,
        macd_hist=macd_hist,
        bb_width_pct=bb_width_pct,
        atr14=atr14,
        atr_pct=atr_pct,
        vol_ratio=vol_ratio,
        vwap=vwap,
        stop_loss=stop_loss,
        take_profit=take_profit,
        reasons=reasons,
        df=df,
    )


def recommend_best_chart(bundle: dict[str, Any]) -> dict[str, Any]:
    """Analyze all fetched timeframes and pick the top recommended scalping chart."""
    candles_map: dict[int, pd.DataFrame] = bundle["candles"]
    analyses: list[TimeframeAnalysis] = [
        analyze_timeframe(unit=unit, raw_df=df)
        for unit, df in sorted(candles_map.items())
    ]
    ranked = sorted(analyses, key=lambda item: item.score, reverse=True)
    best = ranked[0]

    return {
        "best": best,
        "ranked": ranked,
        "by_unit": {item.unit: item for item in analyses},
        "ticker": bundle["ticker"],
        "orderbook": bundle["orderbook"],
    }


@dataclass
class CoinRecommendation:
    """Best scalping timeframe summary for a single coin."""

    market: str
    korean_name: str
    trade_price: float
    change_rate_24h: float
    trade_value_24h: float
    best: TimeframeAnalysis
    by_unit: dict[int, TimeframeAnalysis]
    is_caution: bool = False


def analyze_single_coin(market: str, data: dict[str, Any]) -> CoinRecommendation | None:
    """Analyze all timeframes for a single coin and build its CoinRecommendation."""
    ticker = data["ticker"]
    candles_map: dict[int, pd.DataFrame] = data["candles"]
    analyses = [
        analyze_timeframe(unit=unit, raw_df=df)
        for unit, df in sorted(candles_map.items())
    ]
    if not analyses:
        return None

    best = max(analyses, key=lambda item: item.score)
    return CoinRecommendation(
        market=market,
        korean_name=data.get("korean_name", market),
        trade_price=float(ticker.get("trade_price", best.close)),
        change_rate_24h=float(ticker.get("signed_change_rate", 0.0)) * 100.0,
        trade_value_24h=float(ticker.get("acc_trade_price_24h", 0.0)),
        best=best,
        by_unit={item.unit: item for item in analyses},
        is_caution=bool(data.get("is_caution", False)),
    )


def recommend_top_coins(multi_bundle: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
    """Analyze all scanned coins and return the top K scalping candidates."""
    markets_map: dict[str, dict[str, Any]] = multi_bundle["markets"]
    recommendations: list[CoinRecommendation] = []

    for market, data in markets_map.items():
        rec = analyze_single_coin(market=market, data=data)
        if rec is not None:
            recommendations.append(rec)

    ranked_all = sorted(
        recommendations,
        key=lambda rec: (rec.best.score, rec.best.vol_ratio, rec.trade_value_24h),
        reverse=True,
    )
    top_coins = ranked_all[:top_k]

    return {
        "top_k": top_coins,
        "all_ranked": ranked_all,
        "by_market": {rec.market: rec for rec in ranked_all},
    }


def simulate_trade_pnl(
    buy_amount_krw: float,
    sell_amount_krw: float,
    trade_fee_pct: float = 0.05,
    withdraw_fee_krw: float = 1000.0,
) -> dict[str, Any]:
    """Calculate net profit/loss in KRW and % after Upbit trading and withdrawal fees."""
    if buy_amount_krw <= 0 or sell_amount_krw < 0:
        return {
            "buy_fee_krw": 0.0,
            "sell_fee_krw": 0.0,
            "total_fee_krw": 0.0,
            "gross_pnl_krw": 0.0,
            "net_pnl_krw": 0.0,
            "net_pnl_pct": 0.0,
        }

    fee_rate = max(0.0, trade_fee_pct) / 100.0
    buy_fee_krw = buy_amount_krw * fee_rate
    sell_fee_krw = sell_amount_krw * fee_rate
    total_fee_krw = buy_fee_krw + sell_fee_krw + max(0.0, withdraw_fee_krw)
    gross_pnl_krw = sell_amount_krw - buy_amount_krw
    net_pnl_krw = gross_pnl_krw - total_fee_krw
    total_cost = buy_amount_krw + buy_fee_krw
    net_pnl_pct = (net_pnl_krw / total_cost * 100.0) if total_cost > 0 else 0.0

    return {
        "buy_fee_krw": buy_fee_krw,
        "sell_fee_krw": sell_fee_krw,
        "total_fee_krw": total_fee_krw,
        "gross_pnl_krw": gross_pnl_krw,
        "net_pnl_krw": net_pnl_krw,
        "net_pnl_pct": net_pnl_pct,
    }


def calculate_recommended_buy(
    analysis: TimeframeAnalysis,
    total_capital_krw: float,
    risk_per_trade_pct: float = 1.0,
    max_allocation_pct: float = 30.0,
    trade_fee_pct: float = 0.05,
    withdraw_fee_krw: float = 1000.0,
) -> dict[str, Any]:
    """Compute risk-based recommended buy amount (KRW), fees, and expected net PnL."""
    empty_result = {
        "amount_krw": 0,
        "weight_pct": 0.0,
        "est_qty": 0.0,
        "total_fee_krw": 0.0,
        "net_tp_krw": 0.0,
        "net_tp_pct": 0.0,
        "net_sl_krw": 0.0,
        "net_sl_pct": 0.0,
        "note": "투자금 미설정",
    }
    if total_capital_krw <= 0 or analysis.close <= 0:
        return empty_result

    if "관망" in analysis.signal or "과열" in analysis.signal:
        return {**empty_result, "note": "관망/과열 구간 (진입 보류)"}

    stop_dist_ratio = max((analysis.close - analysis.stop_loss) / analysis.close, 0.002)
    risk_budget_krw = total_capital_krw * (risk_per_trade_pct / 100.0)
    raw_position = risk_budget_krw / stop_dist_ratio
    max_cap_krw = total_capital_krw * (max_allocation_pct / 100.0)

    if analysis.score >= 80:
        score_mult = 1.0
    elif analysis.score >= 65:
        score_mult = 0.75
    else:
        score_mult = 0.50

    sized_amount = min(raw_position, max_cap_krw) * score_mult
    rounded_amount = int(sized_amount // 1000) * 1000

    if rounded_amount < 5000:
        return {**empty_result, "note": "최소 주문금액(5,000원) 미만"}

    weight_pct = (rounded_amount / total_capital_krw) * 100.0
    est_qty = rounded_amount / analysis.close

    tp_sell_amount = est_qty * analysis.take_profit
    sl_sell_amount = est_qty * analysis.stop_loss
    tp_pnl = simulate_trade_pnl(
        rounded_amount,
        tp_sell_amount,
        trade_fee_pct=trade_fee_pct,
        withdraw_fee_krw=withdraw_fee_krw,
    )
    sl_pnl = simulate_trade_pnl(
        rounded_amount,
        sl_sell_amount,
        trade_fee_pct=trade_fee_pct,
        withdraw_fee_krw=withdraw_fee_krw,
    )

    return {
        "amount_krw": rounded_amount,
        "weight_pct": weight_pct,
        "est_qty": est_qty,
        "total_fee_krw": tp_pnl["total_fee_krw"],
        "net_tp_krw": tp_pnl["net_pnl_krw"],
        "net_tp_pct": tp_pnl["net_pnl_pct"],
        "net_sl_krw": sl_pnl["net_pnl_krw"],
        "net_sl_pct": sl_pnl["net_pnl_pct"],
        "note": f"손절폭 {stop_dist_ratio * 100:.2f}% · 점수 가중 {int(score_mult * 100)}%",
    }


def analyze_flow_and_anomalies(
    orderbook: dict[str, Any],
    trades: list[dict[str, Any]],
    analysis: TimeframeAnalysis,
) -> dict[str, Any]:
    """Analyze recent tick trades, whale orders, orderbook walls, and anomaly signals."""
    parsed_trades: list[dict[str, Any]] = []
    buy_krw = 0.0
    sell_krw = 0.0

    for t in trades:
        price = float(t.get("trade_price", 0.0))
        vol = float(t.get("trade_volume", 0.0))
        notional = price * vol
        side = "매수" if t.get("ask_bid") == "BID" else "매도"
        if side == "매수":
            buy_krw += notional
        else:
            sell_krw += notional
        parsed_trades.append(
            {
                "time_utc": str(t.get("trade_time_utc", "")),
                "side": side,
                "price": price,
                "volume": vol,
                "notional_krw": notional,
            }
        )

    total_krw = buy_krw + sell_krw
    buy_share_pct = (buy_krw / total_krw * 100.0) if total_krw > 0 else 50.0
    net_flow_krw = buy_krw - sell_krw

    notionals = sorted(item["notional_krw"] for item in parsed_trades)
    median_krw = notionals[len(notionals) // 2] if notionals else 0.0
    whale_threshold = max(3_000_000.0, median_krw * 6.0)

    whale_list = [item for item in parsed_trades if item["notional_krw"] >= whale_threshold]
    whale_buy_count = sum(1 for w in whale_list if w["side"] == "매수")
    whale_sell_count = sum(1 for w in whale_list if w["side"] == "매도")
    whale_buy_krw = sum(w["notional_krw"] for w in whale_list if w["side"] == "매수")
    whale_sell_krw = sum(w["notional_krw"] for w in whale_list if w["side"] == "매도")

    top_trades = sorted(parsed_trades, key=lambda x: x["notional_krw"], reverse=True)[:10]

    units = orderbook.get("units", [])
    ask_walls = sorted(
        [
            {
                "구분": "매도벽",
                "가격": float(u["ask_price"]),
                "수량": float(u["ask_size"]),
                "규모(원)": float(u["ask_price"]) * float(u["ask_size"]),
            }
            for u in units
        ],
        key=lambda x: x["규모(원)"],
        reverse=True,
    )[:3]
    bid_walls = sorted(
        [
            {
                "구분": "매수벽",
                "가격": float(u["bid_price"]),
                "수량": float(u["bid_size"]),
                "규모(원)": float(u["bid_price"]) * float(u["bid_size"]),
            }
            for u in units
        ],
        key=lambda x: x["규모(원)"],
        reverse=True,
    )[:3]

    alerts: list[str] = []
    bid_ratio = float(orderbook.get("bid_ratio", 50.0))
    if whale_sell_count >= 3 and whale_sell_krw > whale_buy_krw * 1.8:
        alerts.append(
            f"대량 매도 체결 우위 감지 (고래 매도 {whale_sell_count}건 {whale_sell_krw / 1e4:,.0f}만원 vs 매수 {whale_buy_count}건)"
        )
    if total_krw > 0 and buy_share_pct <= 35.0:
        alerts.append(f"단기 매도 체결 쏠림 (매수 체결 비중 {buy_share_pct:.1f}%)")
    if bid_ratio <= 35.0:
        alerts.append(f"호가창 매도 잔량 압박 (매수 잔량 비중 {bid_ratio:.1f}%)")
    if analysis.vol_ratio >= 2.5:
        alerts.append(f"거래량 급증 경보 (최근 20봉 평균 대비 {analysis.vol_ratio:.2f}배)")
    if analysis.atr_pct >= 1.2:
        alerts.append(f"고변동성 주의 (ATR {analysis.atr_pct:.2f}% — 급등락·슬리피지 유의)")
    if not alerts:
        alerts.append("특이 이상거래·대량 매도 쏠림 없음 (정상 수급 범위)")

    return {
        "trade_count": len(parsed_trades),
        "buy_krw": buy_krw,
        "sell_krw": sell_krw,
        "net_flow_krw": net_flow_krw,
        "buy_share_pct": buy_share_pct,
        "whale_threshold_krw": whale_threshold,
        "whale_buy_count": whale_buy_count,
        "whale_sell_count": whale_sell_count,
        "whale_buy_krw": whale_buy_krw,
        "whale_sell_krw": whale_sell_krw,
        "top_trades": top_trades,
        "ask_walls": ask_walls,
        "bid_walls": bid_walls,
        "bid_ratio": bid_ratio,
        "spread_pct": float(orderbook.get("spread_pct", 0.0)),
        "alerts": alerts,
    }


def _fmt_price_brief(value: float) -> str:
    if abs(value) < 100:
        return f"{value:,.2f}원"
    if abs(value) < 1000:
        return f"{value:,.1f}원"
    return f"{value:,.0f}원"


def build_signal_briefing(
    analysis: TimeframeAnalysis,
    flow_summary: dict[str, Any] | None = None,
    wallet_reports: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a 2-line traffic-light briefing (flow/breakout + whale/wallet activity)."""
    df = analysis.df
    prev_win = df.iloc[-21:-1] if len(df) >= 21 else (df.iloc[:-1] if len(df) >= 2 else df)
    recent_low = float(prev_win["low"].min()) if not prev_win.empty else analysis.close
    recent_high = float(prev_win["high"].max()) if not prev_win.empty else analysis.close
    close = analysis.close

    if close < recent_low:
        price_status = f"{_fmt_price_brief(recent_low)} 저점 이탈"
    elif close > recent_high:
        price_status = f"{_fmt_price_brief(recent_high)} 고점 돌파"
    elif close <= recent_low * 1.003:
        price_status = f"{_fmt_price_brief(recent_low)} 저점 지지 테스트"
    elif close >= recent_high * 0.997:
        price_status = f"{_fmt_price_brief(recent_high)} 고점 저항 테스트"
    else:
        price_status = f"박스권 ({_fmt_price_brief(recent_low)}~{_fmt_price_brief(recent_high)})"

    buy_share = float(flow_summary.get("buy_share_pct", 50.0)) if flow_summary else 50.0
    if buy_share <= 40.0 or close < recent_low:
        line1_icon = "🔴"
        flow_label = "매도세 증가" if buy_share <= 48.0 else "단기 약세"
    elif buy_share >= 58.0 and close >= recent_high * 0.997:
        line1_icon = "🟢"
        flow_label = "매수세 유입"
    elif buy_share >= 55.0:
        line1_icon = "🟢"
        flow_label = "매수세 소폭 우위"
    else:
        line1_icon = "🟡"
        flow_label = "수급 혼조"

    whale_buy = int(flow_summary.get("whale_buy_count", 0)) if flow_summary else 0
    whale_sell = int(flow_summary.get("whale_sell_count", 0)) if flow_summary else 0
    whale_buy_krw = float(flow_summary.get("whale_buy_krw", 0.0)) if flow_summary else 0.0
    whale_sell_krw = float(flow_summary.get("whale_sell_krw", 0.0)) if flow_summary else 0.0

    active_out_wallets = 0
    if wallet_reports:
        active_out_wallets = sum(1 for w in wallet_reports if any(v > 0 for v in (w.get("out_1h") or {}).values()))

    if active_out_wallets > 0:
        line2_icon = "🔴" if active_out_wallets >= 2 else "🟡"
        line2_text = (
            f"추적 지갑 {active_out_wallets}개 최근 1시간 출금 감지 "
            f"(업비트 고래 매도 {whale_sell}건 · 매수 {whale_buy}건)"
        )
    elif whale_sell >= 3 and whale_sell_krw > whale_buy_krw * 1.5:
        line2_icon = "🔴"
        line2_text = f"업비트 대량 매도 체결 {whale_sell}건 우위 (매수 {whale_buy}건)"
    elif whale_buy >= 3 and whale_buy_krw > whale_sell_krw * 1.5:
        line2_icon = "🟢"
        line2_text = f"업비트 대량 매수 체결 {whale_buy}건 우위 (매도 {whale_sell}건)"
    elif whale_sell > 0 or whale_buy > 0:
        line2_icon = "🟡"
        line2_text = f"신규 대량 매도 지갑은 없으나 고래 체결 감지 (매수 {whale_buy}건 · 매도 {whale_sell}건)"
    else:
        line2_icon = "🟢"
        line2_text = "신규 대량 매도 지갑·고래 매도 쏠림 없음 (안정 수급)"

    return {
        "recent_low": recent_low,
        "recent_high": recent_high,
        "line1": f"{line1_icon} **{flow_label} · {price_status}**",
        "line2": f"{line2_icon} {line2_text}",
    }


def filter_recommendations(
    recommendations: list[CoinRecommendation],
    exclude_caution: bool = True,
    rsi_mode: str = "전체",
    min_vol_ratio: float = 0.0,
    require_ema_bull: bool = False,
    require_above_vwap: bool = False,
    min_score: int = 0,
    only_squeeze: bool = False,
    min_atr_pct: float = 0.0,
    max_change_24h: float | None = None,
    only_positive_24h: bool = False,
    only_actionable: bool = False,
) -> list[CoinRecommendation]:
    """Filter scanned CoinRecommendations by scalping technical and risk criteria."""
    filtered: list[CoinRecommendation] = []
    for rec in recommendations:
        b = rec.best
        if exclude_caution and rec.is_caution:
            continue
        if rsi_mode == "과열 제외 (72↓)" and b.rsi14 >= 72.0:
            continue
        if rsi_mode == "추세 적정 (45~68)" and not (45.0 <= b.rsi14 <= 68.0):
            continue
        if rsi_mode == "과매도 반등 (35↓)" and b.rsi14 > 35.0:
            continue
        if b.vol_ratio < min_vol_ratio:
            continue
        if require_ema_bull and not (b.ema9 > b.ema21):
            continue
        if require_above_vwap and not (b.close >= b.vwap):
            continue
        if b.score < min_score:
            continue
        if only_squeeze and not (0.0 < b.bb_width_pct <= 0.45):
            continue
        if b.atr_pct < min_atr_pct:
            continue
        if max_change_24h is not None and rec.change_rate_24h > max_change_24h:
            continue
        if only_positive_24h and rec.change_rate_24h <= 0.0:
            continue
        if only_actionable and ("관망" in b.signal or "과열" in b.signal):
            continue
        filtered.append(rec)
    return filtered
