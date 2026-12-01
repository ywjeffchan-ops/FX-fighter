import csv
import os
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
WATCHLIST = ["NVDA", "AAPL", "MSFT", "TSLA", "QQQ"]  # 監控標的池
MAX_POSITIONS = 3          # 最多同時持有幾檔股票
ALLOCATION_PER_TRADE = 5000.0  # 單檔目標投入金額（美元），自動向下取整股
MIN_CONFIDENCE = 75        # 觸發下單的最低 AI 信心分數
TAKE_PROFIT_PCT = 0.05     # 止盈 +5%
STOP_LOSS_PCT = 0.03       # 止損 -3%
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


def notify_discord(message: str) -> None:
    webhook = os.environ.get("DISCORD_WEBHOOK_URL")
    if webhook:
        try:
            requests.post(webhook, json={"content": message}, timeout=10)
        except Exception as e:
            print(f"[警告] Discord 通知發送失敗: {e}")


def append_csv_log(row: dict) -> None:
    file_exists = LOG_FILE.exists()
    fieldnames = [
        "timestamp_ny",
        "symbol",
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
        writer.writerow(row)


def get_watchlist_bars(symbols: list[str], days: int = 12) -> dict[str, tuple[list[str], float]]:
    # 往前推 16 分鐘避開 Alpaca 免費版最近 15 分鐘 SIP 限制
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

    now_ny = datetime.now(NY_TZ).strftime("%Y-%m-%d %H:%M:%S")
    positions = {p.symbol: float(p.qty) for p in trading_client.get_all_positions()}
    open_order_symbols = {
        o.symbol for o in trading_client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
    }

    bars_map = get_watchlist_bars(WATCHLIST)

    for symbol in WATCHLIST:
        if symbol not in bars_map:
            print(f"[{symbol}] 無法取得足夠 K 線資料，略過。")
            continue

        bar_lines, last_close = bars_map[symbol]
        has_pos = symbol in positions
        has_pending = symbol in open_order_symbols

        try:
            signal = ask_ai(symbol, bar_lines, has_pos)
        except Exception as e:
            print(f"[{symbol}] DeepSeek API 呼叫失敗: {e}")
            append_csv_log({
                "timestamp_ny": now_ny,
                "symbol": symbol,
                "close_price": last_close,
                "has_position": has_pos,
                "action": "ERROR",
                "confidence": 0,
                "execution": "API_ERROR",
                "qty": 0,
                "reason": str(e)[:100],
            })
            continue

        print(f"[{symbol}] 收盤={last_close} | 持倉={has_pos} | 決策={signal.action} ({signal.confidence}%) - {signal.reason}")

        execution = "SKIPPED"
        trade_qty = 0

        # 買入邏輯：無持倉、無掛單、未達最大持倉上限、信心度達標
        if (
            signal.action == "BUY"
            and not has_pos
            and not has_pending
            and len(positions) < MAX_POSITIONS
            and signal.confidence >= MIN_CONFIDENCE
        ):
            qty = int(ALLOCATION_PER_TRADE // last_close)
            if qty >= 1:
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
                execution = "BUY_SUBMITTED"
                trade_qty = qty

                notify_discord(
                    f"**[模擬盤買入]** `{symbol}` x {qty} 股\n"
                    f"參考價: `${last_close}` | 止盈: `${tp_price}` | 止損: `${sl_price}`\n"
                    f"信心度: `{signal.confidence}%` | 單號: `{order.id}`\n"
                    f"理由: {signal.reason}"
                )
            else:
                execution = "INSUFFICIENT_ALLOCATION"

        # 賣出邏輯：已有持倉且信心度達標（先撤銷未成交止盈止損子單再平倉）
        elif signal.action == "SELL" and has_pos and signal.confidence >= MIN_CONFIDENCE:
            cancel_symbol_open_orders(symbol)
            trading_client.close_position(symbol)
            trade_qty = int(positions.pop(symbol, 0))
            execution = "SELL_SUBMITTED"

            notify_discord(
                f"**[模擬盤平倉]** `{symbol}` ({trade_qty} 股)\n"
                f"參考價: `${last_close}` | 信心度: `{signal.confidence}%`\n"
                f"理由: {signal.reason}"
            )

        append_csv_log({
            "timestamp_ny": now_ny,
            "symbol": symbol,
            "close_price": last_close,
            "has_position": has_pos,
            "action": signal.action,
            "confidence": signal.confidence,
            "execution": execution,
            "qty": trade_qty,
            "reason": signal.reason,
        })


if __name__ == "__main__":
    main()