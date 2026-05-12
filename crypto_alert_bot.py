"""
Crypto Timing Alert Bot — Telegram
Production-ready, timezone-aware (defaults to America/Los_Angeles / Pacific Time).

Commands:
    /start
    /help
    /timezone <IANA>          e.g. /timezone America/Los_Angeles
    /price <coin>             e.g. /price btc
    /predict <coin> [minutes] e.g. /predict btc 60
    /schedule <coin> HH:MM    e.g. /schedule btc 14:00   (uses your timezone)
    /unschedule <coin> HH:MM  e.g. /unschedule btc 14:00
    /alerts                   list your scheduled alerts

Notes:
- Probabilities are model estimates, not guarantees.
- Times are interpreted in the user's saved IANA timezone (default America/Los_Angeles).
  Pacific Time auto-handles PST <-> PDT via zoneinfo.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import time as dt_time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import requests
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
)

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ImportError:  # pragma: no cover
    from backports.zoneinfo import ZoneInfo, ZoneInfoNotFoundError  # type: ignore


# ---------------------------------------------------------------------------
# Config & logging
# ---------------------------------------------------------------------------

load_dotenv()

BOT_TOKEN: Optional[str] = os.getenv("TELEGRAM_BOT_TOKEN")
COINGECKO_BASE: str = os.getenv("COINGECKO_BASE", "https://api.coingecko.com/api/v3")
COINGECKO_API_KEY: Optional[str] = os.getenv("COINGECKO_API_KEY")  # optional Pro key
DEFAULT_TIMEZONE: str = os.getenv("DEFAULT_TIMEZONE", "America/Los_Angeles")
DEFAULT_HORIZON_MIN: int = int(os.getenv("DEFAULT_HORIZON_MIN", "60"))

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
ALERTS_FILE = DATA_DIR / "alerts.json"
USERS_FILE = DATA_DIR / "users.json"

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    level=os.getenv("LOG_LEVEL", "INFO"),
)
logger = logging.getLogger("crypto-bot")

# Thread-safe file IO
_lock = threading.Lock()

# Coin aliases (extend freely)
COIN_ALIASES: Dict[str, str] = {
    "btc": "bitcoin",
    "bitcoin": "bitcoin",
    "eth": "ethereum",
    "ethereum": "ethereum",
    "sol": "solana",
    "solana": "solana",
    "doge": "dogecoin",
    "dogecoin": "dogecoin",
    "xrp": "ripple",
    "ripple": "ripple",
    "ada": "cardano",
    "cardano": "cardano",
    "bnb": "binancecoin",
    "binancecoin": "binancecoin",
    "ltc": "litecoin",
    "litecoin": "litecoin",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_coin(value: Optional[str]) -> str:
    s = (value or "bitcoin").lower().strip()
    return COIN_ALIASES.get(s, s)


def load_json(path: Path, default: Any) -> Any:
    with _lock:
        if path.exists():
            try:
                return json.loads(path.read_text())
            except json.JSONDecodeError:
                logger.warning("Corrupt JSON at %s — resetting.", path)
        return default


def save_json(path: Path, obj: Any) -> None:
    with _lock:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2))
        tmp.replace(path)


def load_alerts() -> Dict[str, Any]:
    return load_json(ALERTS_FILE, {})


def save_alerts(alerts: Dict[str, Any]) -> None:
    save_json(ALERTS_FILE, alerts)


def load_users() -> Dict[str, Any]:
    return load_json(USERS_FILE, {})


def save_users(users: Dict[str, Any]) -> None:
    save_json(USERS_FILE, users)


def get_user_tz(chat_id: int) -> ZoneInfo:
    users = load_users()
    tz_name = users.get(str(chat_id), {}).get("timezone", DEFAULT_TIMEZONE)
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        logger.warning("Bad tz %s for chat %s — falling back to %s", tz_name, chat_id, DEFAULT_TIMEZONE)
        return ZoneInfo(DEFAULT_TIMEZONE)


def set_user_tz(chat_id: int, tz_name: str) -> None:
    # Validate before saving — raises ZoneInfoNotFoundError if bad.
    ZoneInfo(tz_name)
    users = load_users()
    users.setdefault(str(chat_id), {})
    users[str(chat_id)]["timezone"] = tz_name
    save_users(users)


# ---------------------------------------------------------------------------
# CoinGecko data
# ---------------------------------------------------------------------------

def _cg_headers() -> Dict[str, str]:
    headers = {"accept": "application/json", "user-agent": "crypto-timing-bot/1.0"}
    if COINGECKO_API_KEY:
        # Works for CoinGecko demo keys; Pro uses x-cg-pro-api-key.
        headers["x-cg-demo-api-key"] = COINGECKO_API_KEY
    return headers


def get_current_price(coin_id: str = "bitcoin", vs_currency: str = "usd") -> Tuple[float, Optional[float]]:
    url = f"{COINGECKO_BASE}/simple/price"
    params = {"ids": coin_id, "vs_currencies": vs_currency, "include_24hr_change": "true"}
    r = requests.get(url, params=params, headers=_cg_headers(), timeout=20)
    r.raise_for_status()
    payload = r.json()
    if coin_id not in payload:
        raise ValueError(f"Unknown coin: {coin_id}")
    data = payload[coin_id]
    return float(data[vs_currency]), data.get(f"{vs_currency}_24h_change")


def get_market_chart(coin_id: str = "bitcoin", vs_currency: str = "usd", days: int = 7) -> Dict[str, Any]:
    url = f"{COINGECKO_BASE}/coins/{coin_id}/market_chart"
    params = {"vs_currency": vs_currency, "days": days}
    r = requests.get(url, params=params, headers=_cg_headers(), timeout=30)
    r.raise_for_status()
    return r.json()


def build_frame(chart_json: Dict[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame(chart_json["prices"], columns=["timestamp_ms", "close"])
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    return df.drop(columns=["timestamp_ms"])


# ---------------------------------------------------------------------------
# Directional probability model
# ---------------------------------------------------------------------------

def predict_direction_probability(df: pd.DataFrame) -> Tuple[float, float, float]:
    df = df.copy()
    df["ret_1"] = df["close"].pct_change(1)
    df["ret_3"] = df["close"].pct_change(3)
    df["vol_10"] = df["close"].pct_change().rolling(10).std()
    df["hour"] = df["timestamp"].dt.hour
    df["weekday"] = df["timestamp"].dt.weekday
    df["target"] = (df["close"].shift(-1) > df["close"]).astype(int)
    df = df.dropna().reset_index(drop=True)

    if len(df) < 30:
        raise ValueError("Not enough historical data for prediction.")

    features = ["ret_1", "ret_3", "vol_10", "hour", "weekday"]
    X = df[features]
    y = df["target"]

    model = LogisticRegression(max_iter=2000)
    model.fit(X, y)

    latest = X.iloc[[-1]]
    prob_up = float(model.predict_proba(latest)[0][1])
    last_price = float(df["close"].iloc[-1])
    return prob_up, 1.0 - prob_up, last_price


def forecast_message(coin_id: str, horizon_min: int = DEFAULT_HORIZON_MIN) -> str:
    chart = get_market_chart(coin_id, days=7)
    df = build_frame(chart)
    prob_up, prob_down, last_price = predict_direction_probability(df)
    return (
        f"*{coin_id.title()}* current price: ${last_price:,.2f}\n"
        f"Estimated direction for the next {horizon_min} minutes:\n"
        f"  Up:   {prob_up * 100:.1f}%\n"
        f"  Down: {prob_down * 100:.1f}%\n\n"
        f"_Probabilistic estimate — not financial advice._"
    )


# ---------------------------------------------------------------------------
# Telegram handlers
# ---------------------------------------------------------------------------

WELCOME = (
    "Crypto timing bot online.\n\n"
    "*Commands*\n"
    "/timezone America/Los\\_Angeles — set your IANA timezone\n"
    "/price btc — current price\n"
    "/predict btc 60 — up/down probability for next N minutes\n"
    "/schedule btc 14:00 — daily alert at 2:00 PM local\n"
    "/unschedule btc 14:00 — remove an alert\n"
    "/alerts — list your alerts\n\n"
    f"Default timezone: *{DEFAULT_TIMEZONE}* (Pacific Time — DST aware)."
)


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(WELCOME, parse_mode=ParseMode.MARKDOWN)


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(WELCOME, parse_mode=ParseMode.MARKDOWN)


async def timezone_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text(
            "Usage: /timezone America/Los_Angeles\n"
            "Examples: America/New_York, Europe/London, Asia/Manila"
        )
        return

    tz_name = context.args[0].strip()
    try:
        set_user_tz(update.effective_chat.id, tz_name)
        await update.message.reply_text(f"Timezone set to {tz_name}.")
    except ZoneInfoNotFoundError:
        await update.message.reply_text(
            "Invalid IANA timezone. Try one of: America/Los_Angeles, "
            "America/New_York, Europe/London, Asia/Manila."
        )


async def price_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    coin = normalize_coin(context.args[0]) if context.args else "bitcoin"
    try:
        price, chg = get_current_price(coin)
        text = f"*{coin.title()}* price: ${price:,.2f}"
        if chg is not None:
            text += f"\n24h change: {chg:+.2f}%"
        await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN)
    except Exception as exc:
        logger.exception("price_cmd failed")
        await update.message.reply_text(f"Price lookup failed: {exc}")


async def predict_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    coin = normalize_coin(context.args[0]) if len(context.args) >= 1 else "bitcoin"
    try:
        horizon = int(context.args[1]) if len(context.args) >= 2 else DEFAULT_HORIZON_MIN
    except ValueError:
        await update.message.reply_text("Horizon must be an integer number of minutes.")
        return

    try:
        msg = forecast_message(coin, horizon_min=horizon)
        await update.message.reply_text(msg, parse_mode=ParseMode.MARKDOWN)
    except Exception as exc:
        logger.exception("predict_cmd failed")
        await update.message.reply_text(f"Prediction failed: {exc}")


async def send_scheduled_alert(context: ContextTypes.DEFAULT_TYPE) -> None:
    job = context.job
    coin = job.data["coin"]
    chat_id = job.chat_id
    try:
        msg = forecast_message(coin)
        await context.bot.send_message(
            chat_id=chat_id,
            text=f"⏰ *Scheduled alert*\n\n{msg}",
            parse_mode=ParseMode.MARKDOWN,
        )
    except Exception as exc:
        logger.exception("scheduled alert failed")
        await context.bot.send_message(
            chat_id=chat_id, text=f"Scheduled alert failed for {coin}: {exc}"
        )


def _parse_hhmm(text: str) -> Tuple[int, int]:
    hh, mm = text.split(":")
    h, m = int(hh), int(mm)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError("Hour/minute out of range")
    return h, m


async def schedule_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if len(context.args) < 2:
        await update.message.reply_text("Usage: /schedule btc 14:00")
        return

    coin = normalize_coin(context.args[0])
    time_str = context.args[1].strip()

    try:
        hour, minute = _parse_hhmm(time_str)
    except Exception:
        await update.message.reply_text("Time must be in HH:MM (24h) format. Example: 14:00")
        return

    chat_id = update.effective_chat.id
    user_tz = get_user_tz(chat_id)
    job_name = f"{chat_id}:{coin}:{time_str}"

    # Replace any existing job with the same name
    for j in context.job_queue.get_jobs_by_name(job_name):
        j.schedule_removal()

    run_time = dt_time(hour=hour, minute=minute, tzinfo=user_tz)

    context.job_queue.run_daily(
        send_scheduled_alert,
        time=run_time,
        chat_id=chat_id,
        data={"coin": coin},
        name=job_name,
    )

    alerts = load_alerts()
    alerts[job_name] = {
        "chat_id": chat_id,
        "coin": coin,
        "time": time_str,
        "timezone": user_tz.key,
    }
    save_alerts(alerts)

    await update.message.reply_text(
        f"Scheduled daily alert for {coin.title()} at {time_str} {user_tz.key}."
    )


async def unschedule_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if len(context.args) < 2:
        await update.message.reply_text("Usage: /unschedule btc 14:00")
        return

    coin = normalize_coin(context.args[0])
    time_str = context.args[1].strip()
    chat_id = update.effective_chat.id
    job_name = f"{chat_id}:{coin}:{time_str}"

    jobs = context.job_queue.get_jobs_by_name(job_name)
    if not jobs:
        await update.message.reply_text("No matching alert found.")
        return

    for j in jobs:
        j.schedule_removal()

    alerts = load_alerts()
    alerts.pop(job_name, None)
    save_alerts(alerts)

    await update.message.reply_text(f"Removed alert for {coin.title()} at {time_str}.")


async def alerts_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    alerts = load_alerts()
    chat_id = update.effective_chat.id
    rows = [
        f"• {item['coin'].title()} at {item['time']} {item.get('timezone', DEFAULT_TIMEZONE)}"
        for item in alerts.values()
        if item.get("chat_id") == chat_id
    ]
    if not rows:
        await update.message.reply_text("No active alerts.")
    else:
        await update.message.reply_text("Active alerts:\n" + "\n".join(rows))


# ---------------------------------------------------------------------------
# Persistence: re-register alerts on startup
# ---------------------------------------------------------------------------

async def _restore_alerts(app: Application) -> None:
    """Re-create JobQueue jobs from disk so alerts survive restarts."""
    alerts = load_alerts()
    restored = 0
    for job_name, item in alerts.items():
        try:
            hour, minute = _parse_hhmm(item["time"])
            tz_name = item.get("timezone", DEFAULT_TIMEZONE)
            try:
                tz = ZoneInfo(tz_name)
            except ZoneInfoNotFoundError:
                tz = ZoneInfo(DEFAULT_TIMEZONE)

            run_time = dt_time(hour=hour, minute=minute, tzinfo=tz)
            app.job_queue.run_daily(
                send_scheduled_alert,
                time=run_time,
                chat_id=item["chat_id"],
                data={"coin": item["coin"]},
                name=job_name,
            )
            restored += 1
        except Exception:
            logger.exception("Failed to restore alert %s", job_name)

    logger.info("Restored %d scheduled alert(s) from disk.", restored)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set. Add it to your .env file.")

    app = ApplicationBuilder().token(BOT_TOKEN).post_init(_restore_alerts).build()

    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("timezone", timezone_cmd))
    app.add_handler(CommandHandler("price", price_cmd))
    app.add_handler(CommandHandler("predict", predict_cmd))
    app.add_handler(CommandHandler("schedule", schedule_cmd))
    app.add_handler(CommandHandler("unschedule", unschedule_cmd))
    app.add_handler(CommandHandler("alerts", alerts_cmd))

    logger.info("Starting crypto-bot (default tz: %s)...", DEFAULT_TIMEZONE)
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
