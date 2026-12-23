"""On-chain EVM wallet tracker using direct public JSON-RPC endpoints (no API key required)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"

CHAIN_CONFIGS: dict[str, dict[str, Any]] = {
    "Base": {
        "native": "ETH",
        "rpc": "https://mainnet.base.org",
        "explorer": "https://basescan.org",
        "block_time_sec": 2.0,
        "lookback_blocks": 2000,
    },
    "BNB (BSC)": {
        "native": "BNB",
        "rpc": "https://bsc-dataseed.binance.org",
        "explorer": "https://bscscan.com",
        "block_time_sec": 3.0,
        "lookback_blocks": 1500,
    },
    "Ethereum": {
        "native": "ETH",
        "rpc": "https://ethereum-rpc.publicnode.com",
        "explorer": "https://etherscan.io",
        "block_time_sec": 12.0,
        "lookback_blocks": 1000,
    },
    "Arbitrum": {
        "native": "ETH",
        "rpc": "https://arb1.arbitrum.io/rpc",
        "explorer": "https://arbiscan.io",
        "block_time_sec": 0.25,
        "lookback_blocks": 4000,
    },
    "Optimism": {
        "native": "ETH",
        "rpc": "https://mainnet.optimism.io",
        "explorer": "https://optimistic.etherscan.io",
        "block_time_sec": 2.0,
        "lookback_blocks": 2000,
    },
    "Polygon": {
        "native": "POL",
        "rpc": "https://polygon-rpc.com",
        "explorer": "https://polygonscan.com",
        "block_time_sec": 2.0,
        "lookback_blocks": 1500,
    },
}

_ADDR_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")


def is_valid_evm_address(address: str) -> bool:
    return bool(_ADDR_RE.match(address.strip()))


def load_watchlist(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_watchlist(path: Path, items: list[dict[str, str]]) -> None:
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def _rpc_call(session: requests.Session, rpc_url: str, method: str, params: list[Any]) -> Any:
    resp = session.post(
        rpc_url,
        json={"jsonrpc": "2.0", "method": method, "params": params, "id": 1},
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()
    if "error" in data and data["error"]:
        raise RuntimeError(str(data["error"]))
    return data.get("result")


def _decode_abi_string(hex_data: str) -> str:
    if not isinstance(hex_data, str) or not hex_data.startswith("0x") or len(hex_data) < 66:
        return ""
    raw = bytes.fromhex(hex_data[2:])
    if len(raw) >= 64:
        # Dynamic string: offset (32) + length (32) + data
        try:
            length = int.from_bytes(raw[32:64], "big")
            if 0 < length <= 64 and 64 + length <= len(raw):
                return raw[64 : 64 + length].decode("utf-8", errors="ignore").strip("\x00 ")
        except Exception:
            pass
    # Bytes32 fallback
    return raw[:32].rstrip(b"\x00").decode("utf-8", errors="ignore").strip()


def _get_token_meta_and_balance(
    session: requests.Session, rpc_url: str, token_addr: str, wallet_addr: str
) -> dict[str, Any]:
    symbol = token_addr[:8]
    decimals = 18
    balance = 0.0
    try:
        sym_hex = _rpc_call(session, rpc_url, "eth_call", [{"to": token_addr, "data": "0x95d89b41"}, "latest"])
        decoded = _decode_abi_string(sym_hex)
        if decoded:
            symbol = decoded
    except Exception:
        pass
    try:
        dec_hex = _rpc_call(session, rpc_url, "eth_call", [{"to": token_addr, "data": "0x313ce567"}, "latest"])
        if isinstance(dec_hex, str) and dec_hex.startswith("0x") and len(dec_hex) >= 3:
            decimals = min(30, int(dec_hex, 16))
    except Exception:
        pass
    try:
        bal_data = "0x70a08231" + ("0" * 24) + wallet_addr[2:].lower()
        bal_hex = _rpc_call(session, rpc_url, "eth_call", [{"to": token_addr, "data": bal_data}, "latest"])
        if isinstance(bal_hex, str) and bal_hex.startswith("0x"):
            balance = int(bal_hex, 16) / (10 ** decimals)
    except Exception:
        pass
    return {"address": token_addr, "symbol": symbol, "name": symbol, "decimals": decimals, "balance": balance}


def fetch_wallet_report(address: str, chain: str = "Base", label: str = "") -> dict[str, Any]:
    """Fetch live native balance, ERC-20 transfers & balances, hourly outflow rate, and depletion ETA."""
    addr = address.strip()
    if not is_valid_evm_address(addr):
        raise ValueError("올바른 EVM 지갑 주소(0x로 시작하는 42자)가 아닙니다.")

    cfg = CHAIN_CONFIGS.get(chain, CHAIN_CONFIGS["Base"])
    rpc_url = str(cfg["rpc"])
    native_symbol = str(cfg["native"])
    block_time = float(cfg["block_time_sec"])
    lookback = int(cfg["lookback_blocks"])

    session = requests.Session()
    session.headers.update({"Content-Type": "application/json"})

    latest_block = int(_rpc_call(session, rpc_url, "eth_blockNumber", []), 16)
    bal_hex = _rpc_call(session, rpc_url, "eth_getBalance", [addr, "latest"])
    native_balance = int(bal_hex, 16) / 1e18 if isinstance(bal_hex, str) else None

    from_block = max(0, latest_block - lookback)
    padded_addr = "0x" + ("0" * 24) + addr[2:].lower()

    out_logs: list[dict[str, Any]] = []
    in_logs: list[dict[str, Any]] = []
    api_note = ""

    try:
        out_logs = _rpc_call(
            session,
            rpc_url,
            "eth_getLogs",
            [{"fromBlock": hex(from_block), "toBlock": "latest", "topics": [TRANSFER_TOPIC, padded_addr]}],
        ) or []
    except Exception as exc:
        api_note = f"출금 로그 조회 제한: {exc}"

    try:
        in_logs = _rpc_call(
            session,
            rpc_url,
            "eth_getLogs",
            [{"fromBlock": hex(from_block), "toBlock": "latest", "topics": [TRANSFER_TOPIC, None, padded_addr]}],
        ) or []
    except Exception as exc:
        if not api_note:
            api_note = f"입금 로그 조회 제한: {exc}"

    combined: list[tuple[str, dict[str, Any]]] = [("출금(매도추정)", lg) for lg in out_logs] + [
        ("입금", lg) for lg in in_logs
    ]
    combined.sort(key=lambda pair: int(pair[1].get("blockNumber", "0x0"), 16), reverse=True)
    recent_logs = combined[:40]

    unique_tokens = list({str(lg.get("address", "")).lower() for _, lg in recent_logs if lg.get("address")})[:12]
    token_meta: dict[str, dict[str, Any]] = {
        tok_addr: _get_token_meta_and_balance(session, rpc_url, tok_addr, addr)
        for tok_addr in unique_tokens
    }

    now_utc = datetime.now(timezone.utc)
    kst_tz = timezone(timedelta(hours=9))
    out_1h: dict[str, float] = {}
    out_24h: dict[str, float] = {}
    in_24h: dict[str, float] = {}
    transfers: list[dict[str, Any]] = []

    for direction, lg in recent_logs:
        tok_addr = str(lg.get("address", "")).lower()
        meta = token_meta.get(tok_addr)
        if not meta:
            continue
        raw_val = lg.get("data", "0x0")
        amount = int(raw_val, 16) / (10 ** meta["decimals"]) if isinstance(raw_val, str) and raw_val.startswith("0x") else 0.0
        blk_num = int(lg.get("blockNumber", "0x0"), 16)
        age_sec = max(0.0, (latest_block - blk_num) * block_time)
        ts_kst = (now_utc - timedelta(seconds=age_sec)).astimezone(kst_tz).strftime("%m-%d %H:%M")

        sym = meta["symbol"]
        if direction.startswith("출금"):
            out_24h[sym] = out_24h.get(sym, 0.0) + amount
            if age_sec <= 3600:
                out_1h[sym] = out_1h.get(sym, 0.0) + amount
        else:
            in_24h[sym] = in_24h.get(sym, 0.0) + amount

        topics = lg.get("topics") or []
        peer_topic = topics[2] if direction.startswith("출금") and len(topics) > 2 else (topics[1] if len(topics) > 1 else "")
        peer_addr = ("0x" + peer_topic[-40:]) if len(peer_topic) >= 42 else "-"
        transfers.append(
            {
                "시각(추정 KST)": ts_kst,
                "구분": direction,
                "토큰": sym,
                "수량": round(amount, 4),
                "상대지갑": peer_addr[:12] + "...",
                "tx_hash": str(lg.get("transactionHash") or ""),
            }
        )

    tokens = sorted(
        [m for m in token_meta.values() if m["balance"] > 0],
        key=lambda x: x["balance"],
        reverse=True,
    )
    bal_by_sym = {t["symbol"]: t["balance"] for t in tokens}

    alerts: list[str] = []
    depletion_notes: list[str] = []
    for sym, rate_1h in sorted(out_1h.items(), key=lambda x: x[1], reverse=True):
        if rate_1h <= 0:
            continue
        rem = bal_by_sym.get(sym, 0.0)
        if rem > 0:
            hours_left = rem / rate_1h
            eta_str = (now_utc + timedelta(hours=hours_left)).astimezone(kst_tz).strftime("%m-%d %H:%M")
            depletion_notes.append(
                f"{sym}: 최근 1시간 출금 {rate_1h:,.2f}개 · 잔량 {rem:,.2f}개 → 현재 속도 유지 시 약 {hours_left:.1f}시간 후({eta_str} KST) 소진 예상"
            )
            if hours_left <= 6.0:
                alerts.append(f"⚠️ [{sym}] 단기 대량 출금 중 — 약 {hours_left:.1f}시간 내 잔량 소진 예상")
        else:
            alerts.append(f"⚠️ [{sym}] 최근 1시간 {rate_1h:,.2f}개 출금 감지 (잔량 소진됨)")

    lookback_min = int(round((lookback * block_time) / 60))
    if not alerts and out_24h:
        top_sym, top_val = max(out_24h.items(), key=lambda x: x[1])
        alerts.append(f"최근 약 {lookback_min}분 내 {top_sym} {top_val:,.2f}개 출금 확인")
    elif not alerts:
        alerts.append(f"최근 약 {lookback_min}분 내 특이 대량 토큰 출금 없음")

    return {
        "address": addr,
        "label": label.strip() or f"{addr[:6]}...{addr[-4:]}",
        "chain": chain,
        "explorer_url": f"{cfg['explorer']}/address/{addr}",
        "native_symbol": native_symbol,
        "native_balance": native_balance,
        "tokens": tokens,
        "transfers": transfers[:20],
        "out_1h": out_1h,
        "out_24h": out_24h,
        "in_24h": in_24h,
        "depletion_notes": depletion_notes,
        "alerts": alerts,
        "api_note": api_note,
        "updated_at": datetime.now().strftime("%H:%M:%S"),
    }
