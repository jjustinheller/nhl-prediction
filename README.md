# 🤖 AI/ML Stock Trading Bot
### Paper Trading Edition — No Real Money at Risk

---

## ⚡ Quick Start (5 Steps)

### Step 1 — Get a Free Alpaca Account
1. Go to **https://alpaca.markets** and click "Sign Up Free"
2. Complete registration (no credit card needed for paper trading)
3. Go to your dashboard → **Paper Trading** section
4. Click **"View API Keys"** and copy your:
   - `API Key ID`
   - `Secret Key`

---

### Step 2 — Install Python Dependencies
```bash
pip install -r requirements.txt
```

---

### Step 3 — Set Your API Keys
**Mac/Linux:**
```bash
export ALPACA_API_KEY="your_api_key_here"
export ALPACA_SECRET_KEY="your_secret_key_here"
```

**Windows (Command Prompt):**
```cmd
set ALPACA_API_KEY=your_api_key_here
set ALPACA_SECRET_KEY=your_secret_key_here
```

**Windows (PowerShell):**
```powershell
$env:ALPACA_API_KEY="your_api_key_here"
$env:ALPACA_SECRET_KEY="your_secret_key_here"
```

---

### Step 4 — (Optional) Customize Settings
Open `bot.py` and find the `CONFIG` section at the top:

```python
CONFIG = {
    "watchlist": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"],  # stocks to trade
    "max_position_pct": 0.10,   # max 10% of portfolio per stock
    "stop_loss_pct":    0.05,   # sell if down 5%
    "take_profit_pct":  0.10,   # sell if up 10%
    "min_confidence":   0.65,   # only trade when ML is 65%+ confident
    ...
}
```

---

### Step 5 — Run the Bot
```bash
python bot.py
```

---

## 🧠 How the AI Works

The bot uses a **Random Forest** machine learning model trained on:

| Feature Category | Examples |
|-----------------|---------|
| Price momentum   | 1, 3, 5, 10, 20-day returns |
| Moving averages  | SMA/EMA 5, 10, 20, 50-day |
| RSI              | 14-day Relative Strength Index |
| MACD             | Signal line, histogram |
| Bollinger Bands  | %B, bandwidth |
| Volatility       | ATR, rolling std dev |
| Volume           | Volume ratio, trend |
| Candlestick      | Body size, upper/lower wick |

**Training Label:** "Did the stock rise >2% in the next 5 days?"

The bot only trades when the model is **≥65% confident** in a signal.

---

## 🛡️ Risk Management

| Setting | Default | What it does |
|---------|---------|-------------|
| Max position | 10% | Never puts more than 10% of portfolio in one stock |
| Stop loss | 5% | Auto-sells if a position drops 5% |
| Take profit | 10% | Auto-sells if a position gains 10% |
| Min confidence | 65% | Only trades when ML model is sure |

---

## 📊 What You'll See

```
2024-01-15 10:30:00 | INFO | 🔄 Cycle at 2024-01-15 10:30:00
2024-01-15 10:30:05 | INFO | 📚 Training model for AAPL...
2024-01-15 10:30:12 | INFO | AAPL: Model trained | Accuracy: 67.3% | Samples: 892
2024-01-15 10:30:13 | INFO |   AAPL: signal=BUY | conf=71.2% | price=$182.45
2024-01-15 10:30:13 | INFO | 🟢 BUY AAPL | 54 shares @ $182.45 | Confidence: 71.2%
2024-01-15 10:30:14 | INFO |   MSFT: signal=HOLD | conf=58.1% | price=$374.20 | no trade
2024-01-15 10:31:15 | INFO | 💼 Portfolio Value: $100,000.00
```

---

## ⚠️ Important Disclaimers

- **This is paper trading only** — no real money involved
- **Past ML accuracy does NOT guarantee future profits**
- **Never trade money you can't afford to lose**
- This bot is for **educational purposes**
- Always consult a financial advisor before real investing

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|---------|
| "No Alpaca keys found" | Set environment variables (Step 3) |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| "Not enough data" | Symbol may be too new; try different stocks |
| Bot not trading | Check `min_confidence` — lower it slightly to test |

---

## 📁 Files

```
trading_bot/
├── bot.py           ← Main bot (all logic here)
├── requirements.txt ← Python dependencies
├── README.md        ← This file
└── trading_bot.log  ← Generated when bot runs
```
