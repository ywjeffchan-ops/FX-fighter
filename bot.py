import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import requests
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrdersRequest,
    MarketOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator

load_dotenv()

# ================= 策略與風控參數 =================
MAX_POSITIONS = 3            # 最多同時持有幾檔股票
MAX_PER_SECTOR = 1           # 單一板塊最多同時持有幾檔（分散風險）
ALLOCATION_PER_TRADE = 5000.0  # 單檔目標投入金額（美元）
MIN_CONFIDENCE = 75          # 觸發下單的最低 AI 信心分數
TAKE_PROFIT_PCT = 0.05       # 止盈 +5%
STOP_LOSS_PCT = 0.03         # 止損 -3%
MAX_WORKERS = 5              # DeepSeek 併發請求執行緒數

WATCHLIST_FILE = Path("watchlist.json")
LOG_FILE = Path("trade_log.csv")
NY_TZ = ZoneInfo("America/New_York")
# =================================================

trading_client = TradingClient(
    os.environ["ALPACA_API_KEY"],
    os.environ["ALPACA_SECRET_KEY"],
    paper=True,
)
data_client = StockHistoricalDataClient(
    os.environ["ALPACA_API_KEY"],
    os.environ["ALPACA_SECRET_KEY"],
)
ai_client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)


class TradeSignal(BaseModel):
    action: Literal["BUY", "SELL", "HOLD"]
    confidence: int = Field(ge=0, le=100)
    reason: str

    @field_validator("action", mode="before")
    @classmethod
    def normalize_action(cls, v: str) -> str:
        return str(v).strip().upper()


def load_watchlist() -> dict[str, str]:
    with WATCHLIST_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def notify_discord(message: str) -> None:
    webhook = os.environ.get("DISCORD_WEBHOOK_URL")
    if webhook:
        try:
            requests.post(webhook, json={"content": message}, timeout=10)
        except Exception as e:
            print(f"[警告] Discord 通知發送失敗: {e}")


def append_csv_rows(rows: list[dict]) -> None:
    if not rows:
        return
    file_exists = LOG_FILE.exists()
    fieldnames = [
        "timestamp_ny",
        "symbol",
        "sector",
        "close_price",
        "has_position",
        "action",
        "confidence",
        "execution",
        "qty",
        "reason",
    ]
    with LOG_FILE.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def get_watchlist_bars(symbols: list[str], days: int = 12) -> dict[str, tuple[list[str], float]]:
    end = datetime.now(timezone.utc) - timedelta(minutes=16)
    start = end - timedelta(days=days)
    req = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
    )
    bar_set = data_client.get_stock_bars(req)
    result = {}
    for sym in symbols:
        bars = bar_set.data.get(sym, [])
        if len(bars) >= 2:
            lines = [
                f"{b.timestamp.strftime('%Y-%m-%d')}: O={b.open} H={b.high} L={b.low} C={b.close} V={b.volume}"
                for b in bars[-7:]
            ]
            result[sym] = (lines, float(bars[-1].close))
    return result


def ask_ai(symbol: str, bar_lines: list[str], has_position: bool) -> TradeSignal:
    system_prompt = """
你是美股短線量化分析師。請根據提供的近期日線數據與持倉狀態輸出交易決策。
你必須嚴格以 JSON 格式輸出，不得包含任何 Markdown 標記或額外解釋文字。

輸出 JSON 範例：
{
  "action": "BUY",
  "confidence": 82,
  "reason": "連續三日放量站穩短均線，動能轉強"
}

欄位規則：
- action: 只能是 "BUY"、"SELL" 或 "HOLD"（趨勢不明確時一律回傳 "HOLD"）
- confidence: 0 到 100 的整數
- reason: 50 字以內的簡短技術面分析理由
"""
    user_prompt = f"""
標的：{symbol}
目前是否持有部位：{"是" if has_position else "否"}
最近 7 個交易日 K 線：
{chr(10).join(bar_lines)}
"""
    resp = ai_client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    return TradeSignal.model_validate_json(resp.choices[0].message.content)


def cancel_symbol_open_orders(symbol: str) -> None:
    orders = trading_client.get_orders(
        GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
    )
    for o in orders:
        trading_client.cancel_order_by_id(o.id)


def main() -> None:
    if not trading_client.get_clock().is_open:
        print("美股目前休市，略過執行。")
        return

    watchlist_map = load_watchlist()
    symbols = list(watchlist_map.keys())
    now_ny = datetime.now(NY_TZ).strftime("%Y-%m-%d %H:%M:%S")

    # 讀取帳戶可用資金、現有持倉與未成交委託
    account = trading_client.get_account()
    buying_power = float(account.buying_power)
    positions = {p.symbol: float(p.qty) for p in trading_client.get_all_positions()}
    open_order_symbols = {
        o.symbol for o in trading_client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
    }

    # 統計目前各板塊已持倉數量
    sector_counts: dict[str, int] = {}
    for held_sym in positions:
        sec = watchlist_map.get(held_sym, "Other")
        sector_counts[sec] = sector_counts.get(sec, 0) + 1

    # 1. 單次批次拉取所有標的 K 線
    bars_map = get_watchlist_bars(symbols)

    # 2. 多執行緒併發向 DeepSeek 取得決策
    signals: dict[str, TradeSignal] = {}
    log_rows: list[dict] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_sym = {
            executor.submit(ask_ai, sym, bars_map[sym][0], sym in positions): sym
            for sym in symbols
            if sym in bars_map
        }
        for future in as_completed(future_to_sym):
            sym = future_to_sym[future]
            try:
                signals[sym] = future.result()
            except Exception as e:
                print(f"[{sym}] DeepSeek API 呼叫失敗: {e}")
                log_rows.append({
                    "timestamp_ny": now_ny,
                    "symbol": sym,
                    "sector": watchlist_map[sym],
                    "close_price": bars_map[sym][1],
                    "has_position": sym in positions,
                    "action": "ERROR",
                    "confidence": 0,
                    "execution": "API_ERROR",
                    "qty": 0,
                    "reason": str(e)[:100],
                })

    # 3. 依信心度由高到低排序處理下單（優先買入最強信號）
    sorted_symbols = sorted(
        signals.keys(),
        key=lambda s: signals[s].confidence,
        reverse=True,
    )

    for symbol in sorted_symbols:
        signal = signals[symbol]
        sector = watchlist_map[symbol]
        _, last_close = bars_map[symbol]
        has_pos = symbol in positions
        has_pending = symbol in open_order_symbols

        print(
            f"[{symbol} | {sector}] 收盤={last_close} | 持倉={has_pos} | "
            f"決策={signal.action} ({signal.confidence}%) - {signal.reason}"
        )

        execution = "SKIPPED"
        trade_qty = 0

        # 賣出邏輯優先執行（釋放倉位名額與資金）
        if signal.action == "SELL" and has_pos and signal.confidence >= MIN_CONFIDENCE:
            cancel_symbol_open_orders(symbol)
            trading_client.close_position(symbol)
            trade_qty = int(positions.pop(symbol, 0))
            sector_counts[sector] = max(0, sector_counts.get(sector, 1) - 1)
            execution = "SELL_SUBMITTED"

            notify_discord(
                f"**[模擬盤平倉]** `{symbol}` ({sector}) x {trade_qty} 股\n"
                f"參考價: `${last_close}` | 信心度: `{signal.confidence}%`\n"
                f"理由: {signal.reason}"
            )

        # 買入邏輯：檢查總持倉上限、板塊上限、可用購買力與信心度
        elif signal.action == "BUY" and not has_pos and not has_pending and signal.confidence >= MIN_CONFIDENCE:
            if len(positions) >= MAX_POSITIONS:
                execution = "MAX_POSITIONS_REACHED"
            elif sector_counts.get(sector, 0) >= MAX_PER_SECTOR:
                execution = "SECTOR_LIMIT_REACHED"
            else:
                qty = int(ALLOCATION_PER_TRADE // last_close)
                est_cost = qty * last_close
                if qty >= 1 and buying_power >= est_cost:
                    tp_price = round(last_close * (1 + TAKE_PROFIT_PCT), 2)
                    sl_price = round(last_close * (1 - STOP_LOSS_PCT), 2)
                    order_req = MarketOrderRequest(
                        symbol=symbol,
                        qty=qty,
                        side=OrderSide.BUY,
                        time_in_force=TimeInForce.DAY,
                        order_class=OrderClass.BRACKET,
                        take_profit=TakeProfitRequest(limit_price=tp_price),
                        stop_loss=StopLossRequest(stop_price=sl_price),
                    )
                    order = trading_client.submit_order(order_req)
                    positions[symbol] = float(qty)
                    sector_counts[sector] = sector_counts.get(sector, 0) + 1
                    buying_power -= est_cost
                    execution = "BUY_SUBMITTED"
                    trade_qty = qty

                    notify_discord(
                        f"**[模擬盤買入]** `{symbol}` ({sector}) x {qty} 股\n"
                        f"參考價: `${last_close}` | 止盈: `${tp_price}` | 止損: `${sl_price}`\n"
                        f"信心度: `{signal.confidence}%` | 單號: `{order.id}`\n"
                        f"理由: {signal.reason}"
                    )
                else:
                    execution = "INSUFFICIENT_FUNDS_OR_QTY"

        log_rows.append({
            "timestamp_ny": now_ny,
            "symbol": symbol,
            "sector": sector,
            "close_price": last_close,
            "has_position": has_pos,
            "action": signal.action,
            "confidence": signal.confidence,
            "execution": execution,
            "qty": trade_qty,
            "reason": signal.reason,
        })

    append_csv_rows(log_rows)

    # 每次巡檢結束發送一則簡短摘要（無論是否有下單）
    executed_count = sum(1 for r in log_rows if r["execution"] in ("BUY_SUBMITTED", "SELL_SUBMITTED"))
    if sorted_symbols:
        top_sym = sorted_symbols[0]
        top_sig = signals[top_sym]
        notify_discord(
            f"**[巡檢完成]** 掃描 `{len(log_rows)}` 檔 | 本輪下單 `{executed_count}` 筆\n"
            f"最高關注標的：`{top_sym}`（`{top_sig.action}` / 信心度 `{top_sig.confidence}%`）— {top_sig.reason}"
        )


if __name__ == "__main__":
    main()