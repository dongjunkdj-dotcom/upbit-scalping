"""Built-in per-indicator coin Q&A and Gemini API chat integration."""

from __future__ import annotations

import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from analyzer import CoinRecommendation, TimeframeAnalysis

GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-flash-latest",
)


def _fmt_krw(value: float) -> str:
    if abs(value) < 100:
        return f"{value:,.2f}원"
    if abs(value) < 1000:
        return f"{value:,.1f}원"
    return f"{value:,.0f}원"


def load_saved_gemini_key(env_path: Path) -> str:
    """Load GEMINI_API_KEY from environment, Streamlit secrets, or local .env file."""
    env_val = os.getenv("GEMINI_API_KEY", "").strip()
    if env_val:
        return env_val
    try:
        import streamlit as st

        secret_val = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret_val:
            return secret_val
    except Exception:
        pass
    if not env_path.exists():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        if k.strip() == "GEMINI_API_KEY":
            return v.strip().strip('"').strip("'")
    return ""


def save_gemini_key(env_path: Path, api_key: str) -> None:
    """Persist GEMINI_API_KEY in local .env file while preserving other entries."""
    lines: list[str] = []
    if env_path.exists():
        lines = [
            line
            for line in env_path.read_text(encoding="utf-8").splitlines()
            if not line.strip().startswith("GEMINI_API_KEY=")
        ]
    cleaned = api_key.strip()
    if cleaned:
        lines.append(f"GEMINI_API_KEY={cleaned}")
    env_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def build_market_context(
    selected_rec: CoinRecommendation,
    analysis: TimeframeAnalysis,
    sizing: dict[str, Any],
    top5: list[CoinRecommendation],
    flow_summary: dict[str, Any] | None = None,
    kimchi_info: dict[str, float] | None = None,
    wallet_reports: list[dict[str, Any]] | None = None,
    news_digest: dict[str, Any] | None = None,
) -> str:
    """Summarize live coin metrics, flow/whale stats, Kimchi premium, wallets, news, and Top 5 rankings."""
    tf_lines = [
        f"- {u}분봉: {tf.score}점 | {tf.signal} | {tf.strategy} | RSI {tf.rsi14:.1f} | 거래량 {tf.vol_ratio:.2f}x"
        for u, tf in sorted(selected_rec.by_unit.items())
    ]
    top5_lines = [
        f"{idx + 1}. {rec.korean_name}({rec.market}){' [투자유의]' if rec.is_caution else ''}: "
        f"현재가 {_fmt_krw(rec.trade_price)}, 24h {rec.change_rate_24h:+.2f}%, "
        f"{rec.best.label} {rec.best.score}점({rec.best.signal})"
        for idx, rec in enumerate(top5)
    ]
    reasons_text = "\n".join(f"- {r}" for r in analysis.reasons)

    kimchi_line = ""
    if kimchi_info:
        kimchi_line = (
            f"\n- 김치프리미엄: {kimchi_info['premium_pct']:+.2f}% "
            f"(글로벌 {kimchi_info['global_usdt']:,.4f} USDT / 환산 {_fmt_krw(kimchi_info['global_krw'])}, 환율 {kimchi_info['usd_krw']:,.1f}원)"
        )

    flow_block = ""
    if flow_summary:
        alerts_text = " / ".join(flow_summary.get("alerts", []))
        top_ask = flow_summary.get("ask_walls", [])
        top_bid = flow_summary.get("bid_walls", [])
        ask_txt = f"{_fmt_krw(top_ask[0]['가격'])} ({top_ask[0]['규모(원)']/1e4:,.0f}만원)" if top_ask else "-"
        bid_txt = f"{_fmt_krw(top_bid[0]['가격'])} ({top_bid[0]['규모(원)']/1e4:,.0f}만원)" if top_bid else "-"
        flow_block = (
            f"\n[실시간 수급 · 고래 체결 · 이상거래 점검 (최근 {flow_summary['trade_count']}건)]\n"
            f"- 매수 체결 비중: {flow_summary['buy_share_pct']:.1f}% | "
            f"순매수(매수-매도): {flow_summary['net_flow_krw']:+,.0f}원\n"
            f"- 고래(대량) 체결: 매수 {flow_summary['whale_buy_count']}건({flow_summary['whale_buy_krw']/1e4:,.0f}만원) vs "
            f"매도 {flow_summary['whale_sell_count']}건({flow_summary['whale_sell_krw']/1e4:,.0f}만원)\n"
            f"- 호가 매수잔량 비중: {flow_summary['bid_ratio']:.1f}% | 스프레드: {flow_summary['spread_pct']:.3f}%\n"
            f"- 최대 매도벽: {ask_txt} | 최대 매수벽: {bid_txt}\n"
            f"- 이상거래 점검 결과: {alerts_text}\n"
        )

    wallet_block = ""
    if wallet_reports:
        w_lines = []
        for w in wallet_reports:
            dep = " / ".join(w.get("depletion_notes") or w.get("alerts") or [])
            top_toks = ", ".join(f"{t['symbol']} {t['balance']:,.2f}" for t in w.get("tokens", [])[:3])
            w_lines.append(
                f"- [{w['chain']}] {w['label']} ({w['address'][:8]}...): "
                f"보유 [{top_toks or '토큰없음'}] | 상태: {dep}"
            )
        wallet_block = "\n[온체인 전자지갑 추적 현황]\n" + "\n".join(w_lines) + "\n"

    news_block = ""
    if news_digest and news_digest.get("news"):
        n_lines = [f"- {it['title']} ({it['pubDate']})" for it in news_digest["news"]]
        risk_str = ", ".join(news_digest.get("risk_hits") or []) or "없음"
        issue_str = ", ".join(news_digest.get("issue_hits") or []) or "없음"
        news_block = (
            f"\n[선택 종목 최신 뉴스 요약 (리스크 키워드: {risk_str} | 이슈 키워드: {issue_str})]\n"
            + "\n".join(n_lines)
            + "\n"
        )

    caution_tag = " [⚠️ 업비트 투자유의 지정 종목]" if selected_rec.is_caution else ""
    return (
        f"[현재 선택 종목] {selected_rec.korean_name} ({selected_rec.market}){caution_tag}\n"
        f"- 현재가: {_fmt_krw(selected_rec.trade_price)} (24h {selected_rec.change_rate_24h:+.2f}%, 거래대금 {selected_rec.trade_value_24h / 1e8:,.0f}억)"
        f"{kimchi_line}\n"
        f"- 선택 차트: {analysis.label} | 종합점수: {analysis.score}점/100점\n"
        f"- 신호/전략: {analysis.signal} / {analysis.strategy}\n"
        f"- 지표: RSI(14)={analysis.rsi14:.1f}, EMA9={_fmt_krw(analysis.ema9)}, EMA21={_fmt_krw(analysis.ema21)}, "
        f"EMA50={_fmt_krw(analysis.ema50)}, VWAP={_fmt_krw(analysis.vwap)}, MACD_hist={analysis.macd_hist:.4f}, "
        f"거래량배수={analysis.vol_ratio:.2f}x, ATR={analysis.atr_pct:.2f}% ({_fmt_krw(analysis.atr14)}), BB폭={analysis.bb_width_pct:.2f}%\n"
        f"- ATR 참고 목표가: {_fmt_krw(analysis.take_profit)} / 손절가: {_fmt_krw(analysis.stop_loss)}\n"
        f"- 추천 매수금액: {sizing['amount_krw']:,}원 (비중 {sizing['weight_pct']:.1f}%, 예상수량 {sizing['est_qty']:.6f}, {sizing['note']})\n"
        f"- 예상 손익(수수료후): 목표가 {sizing['net_tp_krw']:+,.0f}원({sizing['net_tp_pct']:+.2f}%), "
        f"손절가 {sizing['net_sl_krw']:+,.0f}원({sizing['net_sl_pct']:+.2f}%)\n"
        f"{flow_block}{wallet_block}{news_block}"
        f"[선정 근거]\n{reasons_text}\n"
        f"[분봉별 점수]\n" + "\n".join(tf_lines) + "\n"
        f"[현재 Top 5]\n" + "\n".join(top5_lines)
    )


def _explain_indicators(question_lower: str, analysis: TimeframeAnalysis, name: str) -> list[str]:
    """Build per-indicator explanations matched from the user's question."""
    sections: list[str] = []
    latest = analysis.df.iloc[-1] if not analysis.df.empty else None
    prev = analysis.df.iloc[-2] if len(analysis.df) >= 2 else latest

    if "rsi" in question_lower:
        if analysis.rsi14 >= 72:
            state = "과매수 구간(72 이상)으로 단기 추격 매수보다 눌림 대기가 안전합니다."
        elif analysis.rsi14 <= 32:
            state = "과매도 구간(32 이하)으로 단기 기술적 반등 가능성을 주시할 자리입니다."
        elif 48 <= analysis.rsi14 <= 66:
            state = "추세 추종 단타에 가장 유리한 중립~강세 구간(48~66)입니다."
        else:
            state = "중립/전환 구간으로 다른 추세·거래량 지표와 함께 확인하는 것이 좋습니다."
        sections.append(
            f"**📊 RSI(14) — 상대강도지수**\n"
            f"- **의미:** 최근 14개 캔들의 상승/하락 압력 비율(0~100)로, 보통 70↑ 과매수·30↓ 과매도로 해석합니다.\n"
            f"- **{name} ({analysis.label}) 현재값:** `{analysis.rsi14:.1f}` → {state}"
        )

    if any(k in question_lower for k in ("macd", "히스토그램")):
        prev_hist = float(prev["macd_hist"]) if prev is not None and "macd_hist" in prev else analysis.macd_hist
        rising = analysis.macd_hist > prev_hist
        if analysis.macd_hist > 0 and rising:
            state = "양수(+) 상태에서 확대 중이라 단기 상승 모멘텀이 살아 있습니다."
        elif rising:
            state = "직전 봉 대비 상승(반등) 흐름으로 모멘텀 개선 신호입니다."
        else:
            state = "직전 봉 대비 둔화/하락 중이라 추세 약화에 유의해야 합니다."
        sections.append(
            f"**📈 MACD (12, 26, 9) 히스토그램**\n"
            f"- **의미:** 단기·장기 지수이동평균의 차이(MACD)와 시그널선의 격차로 추세 전환과 힘의 가속도를 봅니다.\n"
            f"- **{name} ({analysis.label}) 현재값:** `{analysis.macd_hist:+.4f}` (직전 `{prev_hist:+.4f}`) → {state}"
        )

    if any(k in question_lower for k in ("ema", "이평", "이동평균", "정배열", "역배열")):
        if analysis.ema9 > analysis.ema21 > analysis.ema50:
            state = "EMA 9 > 21 > 50 **정배열**로 단기 상승 추세가 뚜렷합니다."
        elif analysis.ema9 > analysis.ema21:
            state = "EMA 9 > 21 단기 골든 정렬을 유지 중입니다."
        elif analysis.ema9 < analysis.ema21 < analysis.ema50:
            state = "EMA 9 < 21 < 50 **역배열**로 하락 압력이 우세한 구간입니다."
        else:
            state = "이동평균선이 혼조세를 보여 박스권 횡보 가능성이 있습니다."
        sections.append(
            f"**〰️ EMA (9 / 21 / 50) — 지수이동평균선**\n"
            f"- **의미:** 최근 가격에 가중치를 둔 단기(9)·중기(21)·추세(50) 이동평균선입니다.\n"
            f"- **현재값:** EMA9 `{_fmt_krw(analysis.ema9)}` / EMA21 `{_fmt_krw(analysis.ema21)}` / EMA50 `{_fmt_krw(analysis.ema50)}`\n"
            f"- **해석:** {state}"
        )

    if any(k in question_lower for k in ("vwap", "거래량가중")):
        pos = "상단에 위치해 당일 평균 매수가 대비 매수세가 우위입니다." if analysis.close >= analysis.vwap else "하단에 위치해 평균 매수가 저항을 받을 수 있습니다."
        sections.append(
            f"**⚖️ VWAP — 거래량 가중 평균가격**\n"
            f"- **의미:** 거래량을 반영한 평균 체결 단가로, 단타에서 지지·저항 기준선으로 많이 쓰입니다.\n"
            f"- **현재값:** `{_fmt_krw(analysis.vwap)}` (현재가 `{_fmt_krw(analysis.close)}`) → {pos}"
        )

    if any(k in question_lower for k in ("볼린저", "bb", "밴드", "스퀴즈")):
        bb_upper = float(latest["bb_upper"]) if latest is not None and "bb_upper" in latest else analysis.close
        bb_lower = float(latest["bb_lower"]) if latest is not None and "bb_lower" in latest else analysis.close
        if analysis.bb_width_pct <= 0.45:
            state = "밴드 폭이 좁아진 **스퀴즈(수축) 구간**으로 곧 변동성 돌파가 나올 수 있습니다."
        elif analysis.close >= bb_upper * 0.999:
            state = "상단 밴드 돌파 시도 중입니다(거래량 동반 여부를 함께 보세요)."
        elif analysis.close <= bb_lower * 1.001:
            state = "하단 밴드에 닿아 단기 과매도 반등 여부를 확인할 자리입니다."
        else:
            state = "밴드 중단 범위 내에서 정상 등락 중입니다."
        sections.append(
            f"**🎯 볼린저 밴드 (20, 2)**\n"
            f"- **의미:** 20봉 이동평균 ± 2표준편차로 가격의 변동 범위와 수축(스퀴즈) 여부를 파악합니다.\n"
            f"- **현재값:** 상단 `{_fmt_krw(bb_upper)}` / 하단 `{_fmt_krw(bb_lower)}` / 밴드폭 `{analysis.bb_width_pct:.2f}%`\n"
            f"- **해석:** {state}"
        )

    if any(k in question_lower for k in ("atr", "변동성", "손절폭")):
        if 0.08 <= analysis.atr_pct <= 0.65:
            state = "단타 수익을 노리기 적당한 변동성(0.08%~0.65%)입니다."
        elif analysis.atr_pct > 0.65:
            state = "변동성이 큰 편이라 슬리피지와 손절폭 관리에 주의해야 합니다."
        else:
            state = "변동성이 낮아 단타 기대 수익폭이 제한적일 수 있습니다."
        sections.append(
            f"**⚡ ATR(14) — 평균 진폭(변동성)**\n"
            f"- **의미:** 최근 14개 캔들의 평균 변동폭으로, 본 앱은 `손절가 = 현재가 - 1.5×ATR`, `목표가 = 현재가 + 2.2×ATR`로 참고 구간을 계산합니다.\n"
            f"- **현재값:** `{_fmt_krw(analysis.atr14)}` (`{analysis.atr_pct:.2f}%`) → {state}"
        )

    if any(k in question_lower for k in ("거래량", "vol")):
        if analysis.vol_ratio >= 1.8:
            state = "최근 20봉 평균 대비 **급증(1.8배↑)**해 수급이 강하게 유입 중입니다."
        elif analysis.vol_ratio >= 1.2:
            state = "평균 대비 **활발(1.2배↑)**해 단타 체결이 원활한 상태입니다."
        elif analysis.vol_ratio >= 0.8:
            state = "평균과 비슷한 보통 수준입니다."
        else:
            state = "평균보다 **한산(0.8배↓)**해 추세 지속력이 약할 수 있습니다."
        sections.append(
            f"**📦 거래량 배수 (20봉 평균 대비)**\n"
            f"- **의미:** 직전 20개 캔들의 평균 거래량 대비 현재 캔들 거래량의 비율입니다.\n"
            f"- **현재값:** `{analysis.vol_ratio:.2f}x` → {state}"
        )

    if any(k in question_lower for k in ("점수", "산출", "계산", "기준", "배점")):
        sections.append(
            f"**🧮 단타 적합도 점수 (0~100점) 산출 기준**\n"
            f"- **추세 정합성 (25점):** EMA 9/21/50 정배열·골든정렬 + VWAP 상단 여부\n"
            f"- **모멘텀 타이밍 (25점):** RSI(14) 구간 + MACD 히스토그램 방향\n"
            f"- **거래량 동반 (25점):** 최근 20봉 평균 대비 거래량 배수\n"
            f"- **변동성 적합도 (25점):** ATR(%) 적정성 + 볼린저 밴드 수축/돌파 위치\n"
            f"- **현재 {name} ({analysis.label}) 점수:** **`{analysis.score}점`** ({analysis.signal})"
        )

    return sections


def answer_rule_based(
    question: str,
    selected_rec: CoinRecommendation,
    analysis: TimeframeAnalysis,
    sizing: dict[str, Any],
    top5: list[CoinRecommendation],
    flow_summary: dict[str, Any] | None = None,
    kimchi_info: dict[str, float] | None = None,
    wallet_reports: list[dict[str, Any]] | None = None,
    news_digest: dict[str, Any] | None = None,
) -> str:
    """Answer user questions directly from live technical indicators, flow, Kimchi premium, wallets, and news."""
    q = question.strip().lower()
    name = f"{selected_rec.korean_name}({selected_rec.market})"

    if any(k in q for k in ("호재", "악재", "뉴스", "브리핑", "공지")):
        flow_txt = (
            f"매수 체결 비중 `{flow_summary['buy_share_pct']:.1f}%` · 순매수 `{flow_summary['net_flow_krw']:+,.0f}원`"
            if flow_summary
            else "수급 데이터 없음"
        )
        risk_txt = ", ".join(news_digest.get("risk_hits") or []) if news_digest else ""
        issue_txt = ", ".join(news_digest.get("issue_hits") or []) if news_digest else ""
        headlines = "\n".join(
            f"- [{it['title']}]({it['link']})" for it in (news_digest or {}).get("news", [])[:4]
        )
        return (
            f"**⚡ {name} 오늘 3줄 브리핑:**\n"
            f"1. **차트/점수:** `{analysis.label}` **{analysis.score}점** · `{analysis.signal}` ({analysis.strategy})\n"
            f"2. **실시간 수급:** {flow_txt}\n"
            f"3. **뉴스 키워드:** 리스크 `{risk_txt or '없음'}` / 이슈 `{issue_txt or '없음'}`\n\n"
            + (f"**최신 뉴스:**\n{headlines}" if headlines else "")
        )

    if any(k in q for k in ("지갑", "온체인", "소진", "잔량", "출금")):
        if not wallet_reports:
            return "현재 추적 중인 전자지갑이 없습니다. **🔗 온체인 전자지갑 추적** 섹션에서 `0x...` 주소를 등록하고 조회해 주세요."
        lines = ["**🔗 온체인 전자지갑 추적 요약:**"]
        for w in wallet_reports:
            lines.append(f"- **[{w['chain']}] {w['label']}** (`{w['address'][:10]}...`)")
            if w.get("depletion_notes"):
                for dn in w["depletion_notes"]:
                    lines.append(f"  - ⏱️ {dn}")
            for al in w.get("alerts", []):
                lines.append(f"  - {al}")
        return "\n".join(lines)

    if any(k in q for k in ("김프", "김치", "프리미엄", "해외")):
        if not kimchi_info:
            return f"**{name}**의 바이낸스 USDT 기준 시세를 찾지 못해 김치프리미엄을 계산할 수 없습니다."
        return (
            f"**🌏 {name} 김치프리미엄 현황:**\n"
            f"- **업비트 현재가:** `{_fmt_krw(selected_rec.trade_price)}`\n"
            f"- **해외 시세 (Binance):** `{kimchi_info['global_usdt']:,.4f} USDT` (환산 `{_fmt_krw(kimchi_info['global_krw'])}`, 환율 `{kimchi_info['usd_krw']:,.1f}원`)\n"
            f"- **김치프리미엄:** **`{kimchi_info['premium_pct']:+.2f}%`**"
        )

    if any(k in q for k in ("대량", "고래", "매도세", "매수세", "체결", "수급", "호가", "이상거래", "덤핑", "세력", "주의")):
        if not flow_summary:
            return f"**{name}**의 실시간 체결/호가창 수급 데이터를 아직 불러오지 못했습니다. 상단의 `🔄 수급/체결 새로고침`을 눌러 주세요."
        alerts_md = "\n".join(f"- {a}" for a in flow_summary["alerts"])
        ask_lines = "\n".join(
            f"  - 매도벽 `{_fmt_krw(w['가격'])}` (`{w['규모(원)']/1e4:,.0f}만원`)"
            for w in flow_summary.get("ask_walls", [])
        )
        bid_lines = "\n".join(
            f"  - 매수벽 `{_fmt_krw(w['가격'])}` (`{w['규모(원)']/1e4:,.0f}만원`)"
            for w in flow_summary.get("bid_walls", [])
        )
        return (
            f"**🛡️ {name} 실시간 수급 · 대량 체결 · 이상거래 점검 (최근 {flow_summary['trade_count']}건)**\n"
            f"- **매수 체결 비중:** `{flow_summary['buy_share_pct']:.1f}%` (순매수 `{flow_summary['net_flow_krw']:+,.0f}원`)\n"
            f"- **대량(고래) 체결:** 매수 `{flow_summary['whale_buy_count']}건` (`{flow_summary['whale_buy_krw']/1e4:,.0f}만원`) vs "
            f"매도 `{flow_summary['whale_sell_count']}건` (`{flow_summary['whale_sell_krw']/1e4:,.0f}만원`)\n"
            f"- **호가 매수잔량 비중:** `{flow_summary['bid_ratio']:.1f}%` (스프레드 `{flow_summary['spread_pct']:.3f}%`)\n"
            f"**주요 호가벽:**\n{ask_lines}\n{bid_lines}\n"
            f"**이상거래 점검:**\n{alerts_md}"
        )

    indicator_sections = _explain_indicators(q, analysis, name)
    if indicator_sections:
        return "\n\n".join(indicator_sections)

    if any(k in q for k in ("top", "비교", "순위", "다른 종목", "추천 종목", "뭐가 좋")):
        lines = ["**현재 단타 적합도 Top 5 비교입니다:**"]
        for idx, rec in enumerate(top5):
            lines.append(
                f"{idx + 1}. **{rec.korean_name}** (`{rec.market}`) — "
                f"`{rec.best.label}` **{rec.best.score}점** · {rec.best.signal} "
                f"(현재가 {_fmt_krw(rec.trade_price)}, 24h `{rec.change_rate_24h:+.2f}%`)"
            )
        lines.append(f"\n현재 1위는 **{top5[0].korean_name}**({top5[0].best.score}점)입니다.")
        return "\n".join(lines)

    if any(k in q for k in ("분봉", "타임프레임", "몇분", "차트")):
        lines = [f"**{name} 분봉별 단타 점수 비교:**"]
        for unit, tf in sorted(selected_rec.by_unit.items()):
            mark = " ⭐ (최고 점수)" if unit == selected_rec.best.unit else ""
            lines.append(f"- **{unit}분봉**: `{tf.score}점` · {tf.signal} ({tf.strategy}){mark}")
        lines.append(f"\n가장 유리한 차트는 **{selected_rec.best.label} ({selected_rec.best.score}점)**입니다.")
        return "\n".join(lines)

    if any(k in q for k in ("목표", "손절", "매수금", "비중", "수수료", "익절", "얼마")):
        if sizing["amount_krw"] > 0:
            return (
                f"**{name} ({analysis.label}) 매수·목표·손절 가이드:**\n"
                f"- **현재 매수단가:** `{_fmt_krw(analysis.close)}`\n"
                f"- **추천 매수금액:** `{sizing['amount_krw']:,}원` (비중 `{sizing['weight_pct']:.1f}%`, {sizing['note']})\n"
                f"- **ATR 참고 목표가:** `{_fmt_krw(analysis.take_profit)}` → 수수료 후 예상 순수익 `{sizing['net_tp_krw']:+,.0f}원` (`{sizing['net_tp_pct']:+.2f}%`)\n"
                f"- **ATR 참고 손절가:** `{_fmt_krw(analysis.stop_loss)}` → 수수료 후 예상 손실 `{sizing['net_sl_krw']:+,.0f}원` (`{sizing['net_sl_pct']:+.2f}%`)"
            )
        return (
            f"**{name} ({analysis.label})**은 현재 `{analysis.signal}` 구간이어서 "
            f"자동 비중 계산상 **진입 보류 (`0원`)** 상태입니다. ({sizing['note']})\n"
            f"- 참고 목표가: `{_fmt_krw(analysis.take_profit)}` / 참고 손절가: `{_fmt_krw(analysis.stop_loss)}`"
        )

    if any(k in q for k in ("지표", "전체", "모든")):
        all_q = "rsi macd ema vwap 볼린저 atr 거래량"
        return "\n\n".join(_explain_indicators(all_q, analysis, name))

    if any(k in q for k in ("사도", "진입", "매수", "어때", "괜찮", "추천", "근거", "왜", "요약", "분석")):
        reasons = "\n".join(f"- {r}" for r in analysis.reasons)
        action_line = (
            f"추천 매수금액은 `{sizing['amount_krw']:,}원` (`{sizing['weight_pct']:.1f}%`)입니다."
            if sizing["amount_krw"] > 0
            else f"현재는 리스크 관리상 **진입 보류({sizing['note']})** 구간입니다."
        )
        return (
            f"**{name} ({analysis.label}) 종합 진단: `{analysis.score}점` · {analysis.signal}**\n"
            f"- **전략:** {analysis.strategy}\n"
            f"- **포지션:** {action_line}\n"
            f"- **목표가 / 손절가 참고:** `{_fmt_krw(analysis.take_profit)}` / `{_fmt_krw(analysis.stop_loss)}`\n\n"
            f"**판단 근거:**\n{reasons}"
        )

    return (
        f"현재 보고 계신 종목은 **{name} ({analysis.label}, {analysis.score}점 · {analysis.signal})**입니다.\n"
        f"- 지표별 질문 예시: `RSI 어때?`, `MACD 설명해줘`, `EMA 정배열이야?`, `VWAP이 뭐야?`, `볼린저 밴드 분석`, `ATR 변동성`, `거래량 어때?`, `점수 산출 기준`\n"
        f"- 전략 질문 예시: `지금 진입해도 될까?`, `목표가·손절가·매수금액 알려줘`, `Top 5 비교해줘`\n"
        f"*(사이드바에서 Gemini API 키를 연결하면 자유로운 자연어 상담도 가능합니다.)*"
    )


def fetch_live_web_news(
    query: str,
    coin_hint: str = "",
    symbol_hint: str = "",
    max_items: int = 6,
) -> list[dict[str, str]]:
    """Fetch recent news headlines from Google News RSS without API quota limits."""
    cleaned = re.sub(r"[^\w\s가-힣A-Za-z0-9.-]", " ", query).strip()
    stop_words = {
        "알려줘", "설명해줘", "어때", "무엇", "뭐야", "인가요", "있나요", "있어",
        "관련", "최근", "요즘", "근황", "이유", "왜", "사실", "맞아", "맞어",
        "맞나요", "확인", "검색", "그래서", "근데", "그런데", "혹시", "진짜",
        "정말", "아니야", "거야", "건가", "이", "그", "저", "좀", "한번",
    }
    synonym_map = {
        "죽은게": "사망",
        "죽었어": "사망",
        "죽었나": "사망",
        "죽었다": "사망",
        "사망했어": "사망",
        "대표": "CEO",
        "창립자": "창업자",
    }
    tokens: list[str] = []
    for raw_tok in cleaned.split():
        mapped = synonym_map.get(raw_tok, raw_tok)
        if mapped in stop_words or len(mapped) < 2:
            continue
        if mapped not in tokens:
            tokens.append(mapped)

    core_phrase = " ".join(tokens[:4])
    queries_to_try: list[tuple[str, str, str, str]] = []

    if coin_hint:
        q_ko = f"{coin_hint} {core_phrase}".strip() if core_phrase else f"{coin_hint} 코인"
        queries_to_try.append((q_ko, "ko", "KR", "KR:ko"))
        if symbol_hint:
            q_en = f"{symbol_hint} crypto {core_phrase}".strip()
            queries_to_try.append((q_en, "en-US", "US", "US:en"))
        queries_to_try.append((f"{coin_hint} 코인 뉴스", "ko", "KR", "KR:ko"))
    elif core_phrase:
        queries_to_try.append((core_phrase, "ko", "KR", "KR:ko"))
        queries_to_try.append((core_phrase, "en-US", "US", "US:en"))

    results: list[dict[str, str]] = []
    seen_titles: set[str] = set()

    for q_text, hl, gl, ceid in queries_to_try:
        if len(results) >= max_items:
            break
        try:
            encoded = urllib.parse.quote(q_text)
            url = f"https://news.google.com/rss/search?q={encoded}&hl={hl}&gl={gl}&ceid={ceid}"
            resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                continue
            root = ET.fromstring(resp.text)
            for item in root.findall(".//item"):
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub_date = (item.findtext("pubDate") or "").strip()
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)
                results.append({"title": title, "link": link, "pubDate": pub_date})
                if len(results) >= max_items:
                    break
        except Exception:
            continue

    return results


RISK_NEWS_KEYWORDS = (
    "사망", "별세", "요절", "해킹", "탈취", "상폐", "상장폐지", "거래지원 종료",
    "유의", "분쟁", "소송", "압수", "파산", "매각설", "급락", "입출금 중단",
    "hack", "exploit", "delist", "lawsuit", "bankrupt", "death",
)
ISSUE_NEWS_KEYWORDS = (
    "상장", "파트너십", "협업", "ETF", "소각", "에어드랍", "업그레이드",
    "메인넷", "승인", "급등", "partnership", "burn", "upgrade", "approval", "etf",
)


def _query_google_news_rss(query_text: str, hl: str, gl: str, ceid: str, limit: int = 5) -> list[dict[str, str]]:
    try:
        encoded = urllib.parse.quote(query_text)
        url = f"https://news.google.com/rss/search?q={encoded}&hl={hl}&gl={gl}&ceid={ceid}"
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.text)
        items: list[dict[str, str]] = []
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            if title:
                items.append({"title": title, "link": link, "pubDate": pub_date})
        return items
    except Exception:
        return []


def fetch_coin_news_digest(korean_name: str, symbol: str, max_items: int = 5) -> dict[str, Any]:
    """Fetch latest coin news, Upbit-related notices, and risk/issue keyword alerts."""
    ko_items = _query_google_news_rss(f"{korean_name} 코인", "ko", "KR", "KR:ko", limit=max_items)
    if len(ko_items) < max_items and symbol:
        seen = {x["title"] for x in ko_items}
        for it in _query_google_news_rss(f"{symbol} crypto", "en-US", "US", "US:en", limit=max_items):
            if it["title"] not in seen:
                ko_items.append(it)
                seen.add(it["title"])
            if len(ko_items) >= max_items:
                break

    upbit_items = _query_google_news_rss(
        f"업비트 {korean_name} 입출금 OR 유의 OR 거래지원 OR 공지",
        "ko",
        "KR",
        "KR:ko",
        limit=3,
    )

    risk_hits: list[str] = []
    issue_hits: list[str] = []
    for item in ko_items + upbit_items:
        lower_t = item["title"].lower()
        for kw in RISK_NEWS_KEYWORDS:
            if kw.lower() in lower_t and kw not in risk_hits:
                risk_hits.append(kw)
        for kw in ISSUE_NEWS_KEYWORDS:
            if kw.lower() in lower_t and kw not in issue_hits:
                issue_hits.append(kw)

    return {
        "news": ko_items[:max_items],
        "upbit_notices": upbit_items[:3],
        "risk_hits": risk_hits,
        "issue_hits": issue_hits,
        "updated_at": datetime.now().strftime("%H:%M:%S"),
    }


def _call_gemini_endpoint(api_key: str, model: str, payload: dict[str, Any]) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    resp = requests.post(
        url,
        headers={"x-goog-api-key": api_key.strip()},
        json=payload,
        timeout=35,
    )
    resp.raise_for_status()
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("Empty Gemini response")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise ValueError("Empty Gemini text")

    grounding = candidates[0].get("groundingMetadata") or {}
    chunks = grounding.get("groundingChunks") or []
    sources: list[str] = []
    seen_uris: set[str] = set()
    for chunk in chunks:
        web = chunk.get("web") or {}
        uri = str(web.get("uri", "")).strip()
        title = str(web.get("title", "")).strip() or uri
        if uri and uri not in seen_uris:
            seen_uris.add(uri)
            sources.append(f"- [{title}]({uri})")
        if len(sources) >= 5:
            break
    if sources:
        text += "\n\n🌐 **참고 출처 (웹 검색)**\n" + "\n".join(sources)
    return text


def test_gemini_connection(api_key: str, model: str = "gemini-3.5-flash-lite") -> tuple[bool, str]:
    """Verify Gemini API key and model availability."""
    if not api_key.strip():
        return False, "API 키가 비어 있습니다."
    try:
        reply = _call_gemini_endpoint(
            api_key=api_key,
            model=model,
            payload={
                "contents": [{"role": "user", "parts": [{"text": "연결 확인. 'OK'만 답하세요."}]}],
                "generationConfig": {"maxOutputTokens": 12, "temperature": 0.0},
            },
        )
        return True, f"연결 성공 ({model}): {reply}"
    except Exception as exc:
        return False, f"연결 실패 ({model}): {exc}"


def ask_gemini_with_context(
    api_key: str,
    question: str,
    history: list[dict[str, str]],
    context: str,
    model: str = "gemini-3.5-flash-lite",
    use_web_search: bool = True,
) -> str:
    """Call Gemini REST API with live market context, live Google News RSS search, and fallback."""
    today_str = datetime.now().strftime("%Y년 %m월 %d일")
    news_items: list[dict[str, str]] = []
    news_block = ""

    if use_web_search:
        coin_hint = ""
        symbol_hint = ""
        m = re.search(r"\[현재 선택 종목\]\s*([^\n(]+?)\s*\((KRW-([A-Za-z0-9]+))?\)", context)
        if m:
            coin_hint = m.group(1).strip()
            symbol_hint = (m.group(3) or "").strip()
        news_items = fetch_live_web_news(
            question,
            coin_hint=coin_hint,
            symbol_hint=symbol_hint,
            max_items=6,
        )
        if news_items:
            news_lines = [
                f"- {item['title']} ({item['pubDate']})"
                for item in news_items
            ]
            news_block = (
                f"\n[실시간 웹/뉴스 검색 결과 (조회일: {today_str})]\n"
                + "\n".join(news_lines)
                + "\n"
            )

    system_instruction = (
        f"너는 업비트 코인 단타·수급·이상거래 분석 AI 어시스턴트다. 오늘 날짜는 {today_str}이다.\n"
        "중요 규칙:\n"
        "1. 사용자가 종목명을 생략하고 'CEO', '창업자', '이슈', '가격' 등만 물어도 `[현재 선택 종목]`에 대한 질문으로 해석하라.\n"
        "2. 모델의 과거 학습 기억보다 아래 제공된 `[실시간 웹/뉴스 검색 결과]`와 실시간 업비트 데이터를 최우선으로 신뢰하라.\n"
        "3. 과거 기억과 최신 뉴스가 충돌하면(예: 인물 사망·별세, 경영권 분쟁, 해킹, 상장폐지 등) 반드시 최신 뉴스를 기준으로 답변하라.\n"
        "4. 없는 수치를 지어내지 말고, 투자 자문이 아닌 데이터 기반 참고 정보임을 지켜라.\n\n"
        f"{context}"
        f"{news_block}"
    )

    contents = []
    for msg in history[-6:]:
        role = "user" if msg["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})
    contents.append({"role": "user", "parts": [{"text": question}]})

    base_payload: dict[str, Any] = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 900},
    }

    attempts: list[tuple[str, dict[str, Any]]] = [(model, base_payload)]
    if model != "gemini-3-flash-preview":
        attempts.append(("gemini-3-flash-preview", base_payload))

    last_exc: Exception | None = None
    reply = ""
    for target_model, payload in attempts:
        try:
            reply = _call_gemini_endpoint(api_key=api_key, model=target_model, payload=payload)
            break
        except Exception as exc:
            last_exc = exc
            continue

    if not reply:
        assert last_exc is not None
        raise last_exc

    if news_items and "🌐 **참고 출처" not in reply:
        sources_md = "\n".join(f"- [{it['title']}]({it['link']})" for it in news_items[:4] if it.get("link"))
        if sources_md:
            reply += f"\n\n📰 **참고 뉴스 (실시간 검색 · {today_str})**\n{sources_md}"
    return reply
