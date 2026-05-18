# Options Trading Dashboard

A Streamlit V1 options trading workstation for multi-stock monitoring, technical charts, options-chain analysis, smart-money style flow, AI-style signals, scalping setups, institutional heatmaps, and risk management.

## Run

```powershell
& 'C:\Users\Ye Min Hein\AppData\Local\Python\pythoncore-3.14-64\python.exe' -m streamlit run stock_dashboard_app.py
```

## Included

- Watchlist with NVDA, AMZN, META, GOOGL, PLTR, MU, SNDK and custom tickers
- Real market data via Yahoo Finance/yfinance
- Candlestick chart with VWAP, EMA 9/20/50/200, RSI, MACD, Bollinger Bands, Fibonacci levels, and volume
- Options chain summary with OI, volume, IV, put/call ratio, max pain, and estimated GEX
- Smart-money style unusual options flow modeled from premium and volume/open-interest behavior
- AI signal panel structured for XGBoost, LSTM, Random Forest, and CatBoost phase-two integration
- Scalping entry box, institutional heatmap, macro snapshot, and position sizing

## Notes

Free Yahoo Finance data does not provide true real-time exchange-grade quotes, dark pool prints, sweep tape, or full live Greeks. The app is structured so professional feeds such as Polygon.io, Tradier, Finnhub, or Unusual Whales can be wired in later.
