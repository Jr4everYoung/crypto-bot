# Crypto Timing Alert Bot (Telegram)

A production-ready Telegram bot that:

- Reports live crypto prices (CoinGecko)
- Estimates short-horizon up/down probability with a logistic-regression baseline
- Sends daily scheduled alerts in your local timezone
- **Defaults to Pacific Time (`America/Los_Angeles`)** — DST-aware via `zoneinfo`
- Persists alerts to disk and restores them on restart

## Project layout

```
crypto-bot/
├─ crypto_alert_bot.py
├─ requirements.txt
├─ Dockerfile
├─ docker-compose.yml
├─ .env.example
└─ data/                 (alerts.json, users.json — persisted)
```

## 1. Get a bot token

In Telegram, talk to **@BotFather** → `/newbot` → copy the token.

## 2. Configure

```bash
cp .env.example .env
# edit .env and paste your TELEGRAM_BOT_TOKEN
```

## 3a. Run with Docker (recommended)

```bash
docker compose up -d --build
docker compose logs -f
```

To stop:

```bash
docker compose down
```

## 3b. Run locally without Docker

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python crypto_alert_bot.py
```

## Commands

| Command | Example | Description |
|---|---|---|
| `/start` | `/start` | Show welcome + command list |
| `/help` | `/help` | Same as `/start` |
| `/timezone <IANA>` | `/timezone America/Los_Angeles` | Set your IANA timezone |
| `/price <coin>` | `/price btc` | Current price + 24h change |
| `/predict <coin> [min]` | `/predict btc 60` | Up/down probability for next N minutes |
| `/schedule <coin> HH:MM` | `/schedule btc 14:00` | Daily alert at 2:00 PM **local time** |
| `/unschedule <coin> HH:MM` | `/unschedule btc 14:00` | Remove that alert |
| `/alerts` | `/alerts` | List your active alerts |

Supported coin aliases: `btc, eth, sol, doge, xrp, ada, bnb, ltc` (or use CoinGecko IDs directly like `bitcoin`, `ethereum`).

## Pacific Time handling

This bot uses Python's `zoneinfo` with `America/Los_Angeles`, which automatically handles the PST ↔ PDT transition. The `Dockerfile` installs `tzdata` and sets `TZ=America/Los_Angeles` so scheduled jobs fire at the correct wall-clock time inside the container.

If a user runs `/timezone Asia/Manila`, their alerts are scheduled in Manila time; other users on the same bot continue to use their own zones.

## Persistence

- `data/alerts.json` — every scheduled job (chat_id, coin, HH:MM, timezone)
- `data/users.json` — each user's preferred timezone

On startup, the bot re-creates all jobs from `alerts.json`, so restarts and redeploys don't lose schedules. The `data/` folder is mounted as a volume in `docker-compose.yml`.

## Notes & limits

- The probability is a baseline logistic regression fit on the last 7 days of hourly CoinGecko data. Treat it as a probabilistic signal, not a guarantee. Upgrade ideas: walk-forward validation, XGBoost, more features (RSI/MACD/ATR), per-coin models, hourly seasonality table.
- CoinGecko's free tier is rate-limited. If you hit limits often, add a `COINGECKO_API_KEY` (demo key) to `.env`.
- The bot uses long polling — no webhook, HTTPS, or public IP required.

## Roadmap

1. Hourly best-window backtest (`/trend btc today`)
2. SQLite for users/alerts instead of JSON
3. Multi-horizon scheduled alerts (e.g. 30/60/120 min)
4. Per-coin models with persisted weights
5. Sentry/observability hooks
