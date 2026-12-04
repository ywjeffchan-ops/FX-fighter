import os
import csv
import json
import requests
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from openai import OpenAI

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest,
    TakeProfitRequest,
    StopLossRequest,
    GetOrdersRequest,
)
from alpaca.trading.enums import (
    OrderSide,
    TimeInForce,
    OrderClass,
    QueryOrderStatus,
)
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

load_dotenv()

# ==========================================
# 收益最大化策略參數（模擬盤激進模式）
# ==========================================
MAX_POSITIONS = 10               # 最大同時持倉標的數
MAX_PER_SECTOR = 4               # 單一板塊最大標的數（配合 4 大板塊可打滿 10 檔）
MAX_ADDS_PER_SYMBOL = 2          # 單一標的最多額外加倉次數（共可持有 3 份）
ENTRY_CONFIDENCE = 68            # 首倉買入最低信心度門檻 (%)
ADD_ON_CONFIDENCE = 78           # 激進加倉最低信心度門檻 (%)
SELL_CONFIDENCE = 70             # 主動平倉最低信心度門檻 (%)
TAKE_PROFIT_PCT = 0.12           # 止盈比例 (+12%)
STOP_LOSS_PCT = 0.05             # 止損比例 (-5%)
MAX_WORKERS = 5                  # 並行分析執行緒數量

WATCHLIST_FILE = "watchlist.json"
LOG_FILE = "trade_log.csv"
NY_TZ = ZoneInfo("America/New_York")


class TradeSignal(BaseModel):
    action: Literal["BUY", "SELL", "HOLD"]
    confidence: int = Field(ge=0, le=100)
    reason: str


def notify_discord(message: str) -> None:
    webhook_url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if not webhook_url:
        return
    try:
        resp = requests.post(webhook_url, json={"content": message}, timeout=10)
        if resp.status_code >= 400:
            print(f"[警告] Discord 通知發送失敗 (HTTP {resp.status_code}): {resp.text}")
    except Exception as e:
        print(f"[警告] Discord 通知連線異常: {e}")


def load_watchlist() -> dict[str, str]:
    """讀取 watchlist.json，回傳 {symbol: sector} 對照表"""
    if not os.path.exists(WATCHLIST_FILE):
        raise FileNotFoundError(f"找不到 {WATCHLIST_FILE}")
    with open(WATCHLIST_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    symbol_to_sector: dict[str, str] = {}
    if isinstance(data, dict):
        for sector, symbols in data.items():
            for sym in symbols:
                symbol_to_sector[sym.upper()] = sector
    elif isinstance(data, list):
        for sym in data:
            symbol_to_sector[sym.upper()] = "General"
    return symbol_to_sector


def fetch_market_context(data_client: StockHistoricalDataClient, symbol: str) -> tuple[float, str]:
    """抓取近期日線 K 棒並計算短均線與量比，回傳 (最新收盤價, 格式化數據摘要)"""
    end_dt = datetime.now(NY_TZ)
    start_dt = end_dt - timedelta(days=35)

    req = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Day,
        start=start_dt,
        end=end_dt,
        feed=DataFeed.IEX,
    )
    bars_res = data_client.get_stock_bars(req)
    bars = bars_res[symbol] if symbol in bars_res.data else []

    if len(bars) < 5:
        raise ValueError(f"{symbol} 歷史 K 線不足（僅 {len(bars)} 根）")

    recent = bars[-15:]
    closes = [float(b.close) for b in recent]
    volumes = [int(b.volume) for b in recent]
    latest_close = closes[-1]

    sma5 = sum(closes[-5:]) / 5
    sma10 = sum(closes[-10:]) / min(10, len(closes))
    avg_vol5 = sum(volumes[-6:-1]) / max(1, len(volumes[-6:-1]))
    vol_ratio = round(volumes[-1] / avg_vol5, 2) if avg_vol5 > 0 else 1.0
    pct_change = round((closes[-1] - closes[-2]) / closes[-2] * 100, 2) if len(closes) >= 2 else 0.0

    lines = [
        f"最新價格: {latest_close:.2f} (單日漲跌: {pct_change:+.2f}%)",
        f"5日均價(SMA5): {sma5:.2f} | 10日均價(SMA10): {sma10:.2f} | 當日量比(vs前5日均量): {vol_ratio}x",
        "近10個交易日 OHLCV:",
    ]
    for b in recent[-10:]:
        d_str = b.timestamp.astimezone(NY_TZ).strftime("%m-%d")
        lines.append(
            f"  {d_str}: O={b.open:.2f}, H={b.high:.2f}, L={b.low:.2f}, C={b.close:.2f}, V={int(b.volume)}"
        )

    return latest_close, "\n".join(lines)


def analyze_symbol(
    ai_client: OpenAI,
    data_client: StockHistoricalDataClient,
    symbol: str,
    sector: str,
    has_pos: bool,
    unrealized_plpc: float,
) -> tuple[str, float, TradeSignal]:
    """呼叫 DeepSeek 進行單檔標的動能與突破分析"""
    close_price, market_summary = fetch_market_context(data_client, symbol)

    pos_text = (
        f"是（目前未實現損益: {unrealized_plpc * 100:+.2f}%）"
        if has_pos
        else "否（空手）"
    )

    system_prompt = (
        "你是一位專精於美股動能突破與短線波段的量化交易員，目標是在嚴格止損前提下追求高報酬。\n"
        "請根據提供的近期日線價格、均線位置與成交量變化，給出交易決策，並嚴格只輸出 JSON 格式：\n"
        '{"action": "BUY" | "SELL" | "HOLD", "confidence": 0到100的整數, "reason": "35字以內繁體中文簡評"}\n\n'
        "決策準則：\n"
        "1. BUY：放量突破前高、站穩5日/10日均線多頭排列、或強勢回踩均線止跌轉強（信心度 >= 68 適合建倉，>= 78 代表極強動能適合加碼）。\n"
        "2. SELL：僅在已持有部位且出現跌破關鍵支撐、放量長黑反轉或動能明顯衰竭時給出。\n"
        "3. HOLD：震盪整理、方向未明或量能萎縮觀望。"
    )

    user_prompt = (
        f"標的：{symbol}（板塊：{sector}）\n"
        f"目前是否持有部位：{pos_text}\n\n"
        f"{market_summary}"
    )

    response = ai_client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
        timeout=25,
    )

    raw_json = response.choices[0].message.content
    signal = TradeSignal.model_validate_json(raw_json)
    return symbol, close_price, signal


def cancel_symbol_open_orders(trading_client: TradingClient, symbol: str) -> None:
    """平倉前先撤銷該標的的未成交 GTC 止盈/止損子單，避免股數被鎖定"""
    try:
        req = GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
        open_orders = trading_client.get_orders(filter=req)
        for o in open_orders:
            trading_client.cancel_order_by_id(o.id)
    except Exception as e:
        print(f"[警告] 撤銷 {symbol} 掛單時發生異常: {e}")


def append_csv_rows(rows: list[dict]) -> None:
    if not rows:
        return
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
    file_exists = os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > 0
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    alpaca_key = os.environ["ALPACA_API_KEY"]
    alpaca_secret = os.environ["ALPACA_SECRET_KEY"]
    deepseek_key = os.environ["DEEPSEEK_API_KEY"]

    trading_client = TradingClient(alpaca_key, alpaca_secret, paper=True)
    data_client = StockHistoricalDataClient(alpaca_key, alpaca_secret)
    ai_client = OpenAI(api_key=deepseek_key, base_url="https://api.deepseek.com")

    # 1. 檢查美股是否開盤
    clock = trading_client.get_clock()
    now_ny = datetime.now(NY_TZ).strftime("%Y-%m-%d %H:%M:%S")
    if not clock.is_open:
        print(f"[{now_ny} EST] 美股目前休市中，略過本次巡檢。")
        return

    # 2. 讀取觀察清單與帳戶即時狀態
    sector_map = load_watchlist()
    raw_positions = trading_client.get_all_positions()
    positions: dict[str, object] = {p.symbol: p for p in raw_positions}

    account = trading_client.get_account()
    equity = float(account.equity)
    total_buying_power = float(account.buying_power)

    # 以「淨資產 * 2 倍融資額度 * 95% 安全緩衝」均分為 10 份作為單份基準金額
    target_total_exposure = min(equity * 2.0, total_buying_power + sum(float(p.market_value) for p in raw_positions))
    alloc_per_slice = (target_total_exposure * 0.95) / MAX_POSITIONS

    print(
        f"[{now_ny} EST] 開始巡檢 {len(sector_map)} 檔標的 | "
        f"淨值: ${equity:,.2f} | 可用購買力: ${total_buying_power:,.2f} | "
        f"單份資金: ${alloc_per_slice:,.2f} | 當前持倉: {len(positions)}/{MAX_POSITIONS}"
    )

    # 3. 並行呼叫 DeepSeek 取得所有標的分析結果
    results: dict[str, tuple[float, TradeSignal]] = {}
    errors: dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {}
        for sym, sec in sector_map.items():
            has_pos = sym in positions
            plpc = float(positions[sym].unrealized_plpc) if has_pos else 0.0
            fut = executor.submit(
                analyze_symbol, ai_client, data_client, sym, sec, has_pos, plpc
            )
            future_map[fut] = sym

        for fut in as_completed(future_map):
            sym = future_map[fut]
            try:
                _, close_price, sig = fut.result()
                results[sym] = (close_price, sig)
            except Exception as e:
                errors[sym] = str(e)
                print(f"[錯誤] {sym} 分析失敗: {e}")

    # 4. 依信心度由高至低排序，優先讓最強訊號取得資金與名額
    sorted_symbols = sorted(
        results.keys(), key=lambda s: results[s][1].confidence, reverse=True
    )

    # 統計各板塊目前持有的標的檔數
    sector_counts: dict[str, int] = {}
    for sym in positions:
        sec = sector_map.get(sym, "Other")
        sector_counts[sec] = sector_counts.get(sec, 0) + 1

    log_rows: list[dict] = []

    # 先處理 SELL（釋放資金與倉位名額），再處理 BUY / 加倉
    ordered_for_exec = [
        s for s in sorted_symbols if results[s][1].action == "SELL"
    ] + [
        s for s in sorted_symbols if results[s][1].action != "SELL"
    ]

    for sym in ordered_for_exec:
        close_price, sig = results[sym]
        sec = sector_map[sym]
        has_pos = sym in positions
        exec_status = "SKIPPED"
        exec_qty = 0

        # --- 平倉邏輯 ---
        if has_pos and sig.action == "SELL" and sig.confidence >= SELL_CONFIDENCE:
            try:
                pos_obj = positions[sym]
                exec_qty = int(float(pos_obj.qty))
                cancel_symbol_open_orders(trading_client, sym)
                trading_client.close_position(sym)
                del positions[sym]
                sector_counts[sec] = max(0, sector_counts.get(sec, 1) - 1)
                exec_status = "SELL_SUBMITTED"
                notify_discord(
                    f"**[平倉執行] `{sym}` ({sec})**\n"
                    f"賣出股數：`{exec_qty}` 股 | 現價：`${close_price:.2f}` | 信心度：`{sig.confidence}%`\n"
                    f"理由：{sig.reason}"
                )
            except Exception as e:
                exec_status = "SELL_ERROR"
                print(f"[錯誤] {sym} 平倉失敗: {e}")

        # --- 新建倉與激進加倉邏輯 ---
        elif sig.action == "BUY":
            current_val = float(positions[sym].market_value) if has_pos else 0.0
            current_slices = (
                round(current_val / alloc_per_slice)
                if (has_pos and alloc_per_slice > 0)
                else 0
            )
            max_slices = 1 + MAX_ADDS_PER_SYMBOL

            if not has_pos:
                if sig.confidence < ENTRY_CONFIDENCE:
                    exec_status = "LOW_CONFIDENCE"
                elif len(positions) >= MAX_POSITIONS:
                    exec_status = "MAX_POSITIONS_REACHED"
                elif sector_counts.get(sec, 0) >= MAX_PER_SECTOR:
                    exec_status = "MAX_SECTOR_REACHED"
                else:
                    available_bp = float(trading_client.get_account().buying_power) * 0.95
                    trade_budget = min(alloc_per_slice, available_bp)
                    qty = int(trade_budget // close_price)

                    if qty >= 1:
                        tp_price = round(close_price * (1 + TAKE_PROFIT_PCT), 2)
                        sl_price = round(close_price * (1 - STOP_LOSS_PCT), 2)
                        try:
                            order_req = MarketOrderRequest(
                                symbol=sym,
                                qty=qty,
                                side=OrderSide.BUY,
                                time_in_force=TimeInForce.GTC,
                                order_class=OrderClass.BRACKET,
                                take_profit=TakeProfitRequest(limit_price=tp_price),
                                stop_loss=StopLossRequest(stop_price=sl_price),
                            )
                            trading_client.submit_order(order_req)
                            positions[sym] = None
                            sector_counts[sec] = sector_counts.get(sec, 0) + 1
                            exec_status = "BUY_SUBMITTED"
                            exec_qty = qty
                            notify_discord(
                                f"**[買入建倉] `{sym}` ({sec})**\n"
                                f"數量：`{qty}` 股 @ `${close_price:.2f}` (約 `${qty * close_price:,.0f}`)\n"
                                f"GTC 止盈：`${tp_price:.2f}` (+{int(TAKE_PROFIT_PCT*100)}%) | "
                                f"GTC 止損：`${sl_price:.2f}` (-{int(STOP_LOSS_PCT*100)}%)\n"
                                f"信心度：`{sig.confidence}%` — {sig.reason}"
                            )
                        except Exception as e:
                            exec_status = "BUY_ERROR"
                            print(f"[錯誤] {sym} 買單送出失敗: {e}")
                    else:
                        exec_status = "INSUFFICIENT_BP"

            else:
                # 已有持倉：判斷是否符合激進加倉條件
                if sig.confidence < ADD_ON_CONFIDENCE:
                    exec_status = "HOLD_POS_CONF_LOW"
                elif current_slices >= max_slices:
                    exec_status = "MAX_SLICES_REACHED"
                else:
                    available_bp = float(trading_client.get_account().buying_power) * 0.95
                    trade_budget = min(alloc_per_slice, available_bp)
                    qty = int(trade_budget // close_price)

                    if qty >= 1:
                        tp_price = round(close_price * (1 + TAKE_PROFIT_PCT), 2)
                        sl_price = round(close_price * (1 - STOP_LOSS_PCT), 2)
                        next_slice = current_slices + 1
                        try:
                            order_req = MarketOrderRequest(
                                symbol=sym,
                                qty=qty,
                                side=OrderSide.BUY,
                                time_in_force=TimeInForce.GTC,
                                order_class=OrderClass.BRACKET,
                                take_profit=TakeProfitRequest(limit_price=tp_price),
                                stop_loss=StopLossRequest(stop_price=sl_price),
                            )
                            trading_client.submit_order(order_req)
                            exec_status = f"ADD_ON_SUBMITTED_L{next_slice}"
                            exec_qty = qty
                            notify_discord(
                                f"**[強勢加倉 L{next_slice}/{max_slices}] `{sym}` ({sec})**\n"
                                f"加碼數量：`{qty}` 股 @ `${close_price:.2f}` (約 `${qty * close_price:,.0f}`)\n"
                                f"GTC 止盈：`${tp_price:.2f}` | GTC 止損：`${sl_price:.2f}`\n"
                                f"信心度：`{sig.confidence}%` — {sig.reason}"
                            )
                        except Exception as e:
                            exec_status = "ADD_ON_ERROR"
                            print(f"[錯誤] {sym} 加倉單送出失敗: {e}")
                    else:
                        exec_status = "INSUFFICIENT_BP"

        print(
            f"{sym:5s} | {sec:8s} | ${close_price:7.2f} | "
            f"決策={sig.action:4s} ({sig.confidence:2d}%) | {exec_status}"
        )

        log_rows.append(
            {
                "timestamp_ny": now_ny,
                "symbol": sym,
                "sector": sec,
                "close_price": round(close_price, 4),
                "has_position": has_pos,
                "action": sig.action,
                "confidence": sig.confidence,
                "execution": exec_status,
                "qty": exec_qty,
                "reason": sig.reason,
            }
        )

    # 紀錄 API 分析失敗的標的
    for sym, err_msg in errors.items():
        log_rows.append(
            {
                "timestamp_ny": now_ny,
                "symbol": sym,
                "sector": sector_map[sym],
                "close_price": 0.0,
                "has_position": sym in positions,
                "action": "HOLD",
                "confidence": 0,
                "execution": "API_ERROR",
                "qty": 0,
                "reason": err_msg[:120],
            }
        )

    # 寫入 CSV 日誌
    append_csv_rows(log_rows)

    # 每次巡檢結束發送一則簡短摘要（無論是否有成交）
    executed_count = sum(
        1
        for r in log_rows
        if r["execution"].startswith(("BUY_SUBMITTED", "ADD_ON_SUBMITTED", "SELL_SUBMITTED"))
    )
    if sorted_symbols:
        top_sym = sorted_symbols[0]
        top_close, top_sig = results[top_sym]
        notify_discord(
            f"**[巡檢完成]** 掃描 `{len(log_rows)}` 檔 | 本輪下單 `{executed_count}` 筆 | "
            f"持倉 `{len(positions)}/{MAX_POSITIONS}`\n"
            f"最高關注標的：`{top_sym}` (`${top_close:.2f}` / `{top_sig.action}` / 信心度 `{top_sig.confidence}%`) — {top_sig.reason}"
        )


if __name__ == "__main__":
    main()