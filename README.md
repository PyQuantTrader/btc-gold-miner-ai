# 🪙 BTC-Gold Miner AI 🤖

This Streamlit app helps investors decide between **Bitcoin (BTC)** and **Gold (XAU)** using machine learning–powered forecasts.

Built as a **capstone project** for the Boston Institute of Analytics (BIA), it processes over **3,000+ days** of historical data and uses **XGBoost classifiers** and **Quantile Regression models** to project realistic 3-year returns for both assets.

## 🚀 Features

- 📊 ML-backed 3-year return forecasting
- ✅ Personalized investment recommendations based on age and risk level
- 📉 Strategy comparison charts (BTC vs Gold vs MACD)
- 📈 Portfolio blending simulations
- 📰 Live news + insights on BTC and Gold
- 🧠 Technical indicators: RSI, MACD, ATR, Stochastic, and lag returns

## 📂 Files Required

Make sure the following files are present:
- `Malik_Adil_Aslam_Bitcoin_Gold_Advisor_BIA_Capstone_v1.py`
- `requirements.txt`
- `model_forecast_returns_by_risk.csv`
- `btc_forecast_quantile.csv`
- Strategy images (`ml_btc_strategy_cumulative_return.png`, etc.)
- Logo: `bia.png`
- `audit_ml_return.py` (rebuilds the 204,869% figure from the trade log)

## 🔎 About the 204,869% figure

`model_forecast_returns.csv` stores `BTC_ML_Return = 204869`. That is **not a tradable 3-year return**.

```bash
python audit_ml_return.py
```

The saved BTC trade log compounds **same-day** close-to-close returns (166× / ~16,532%, 90% win rate). A close-based signal cannot earn that day's move. Filling the same 169 trades on the **next** session yields about **+5.6%**, versus **~+449%** for buy-and-hold Bitcoin over the same window. The Streamlit app now shows this reality check under the strategy charts.

## 🛠 Run Locally

```bash
pip install -r requirements.txt
streamlit run Malik_Adil_Aslam_Bitcoin_Gold_Advisor_BIA_Capstone_v1.py
```

---

© Malik Adil Aslam – Capstone Project | Boston Institute of Analytics  
**Instructor:** Muhammad Atif Ayaz ⭐
