FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=America/Los_Angeles

WORKDIR /app

# System tzdata so zoneinfo works inside the slim image
RUN apt-get update \
 && apt-get install -y --no-install-recommends tzdata ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY crypto_alert_bot.py .

RUN mkdir -p /app/data

CMD ["python", "crypto_alert_bot.py"]
