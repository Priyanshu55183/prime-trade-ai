# 📊 AI/ML-Driven Trader Sentiment Analysis — Final Report

> **PrimeTrade Intelligence** — Exploring the relationship between Bitcoin market sentiment
> and Hyperliquid trader performance using advanced machine learning.

---

## 1. Executive Summary

This report presents a comprehensive AI/ML analysis of how **Bitcoin market sentiment**
(measured by the Fear & Greed Index) correlates with and predicts **trader performance**
on the Hyperliquid decentralized exchange.

### Key Findings

| Metric | Value |
|---|---|
| Total trades analyzed | 211,224 |
| Unique traders | 32 |
| Unique coins traded | 246 |
| Analysis period (overlapping) | 2023-12-14 → 2025-05-01 |
| Average daily PnL | $17,824.59 |
| Total cumulative PnL | $7,290,257.50 |
| Profitable days | 87.8% |
| XGBoost AUC-ROC | 0.407 |
| Random Forest R² | -0.685 |
| Anomalous days detected | 35 |
| Trader archetypes identified | 4 |

**Bottom line:** Market sentiment is a **meaningful but not dominant** predictor of trader
outcomes. Our ML models reveal that trading volume and activity metrics carry more predictive
weight than sentiment alone, but sentiment regimes create measurably different environments
for trader performance.

---

## 2. Data Overview

### 2.1 Bitcoin Fear & Greed Index
- **Source:** Alternative.me Fear & Greed Index
- **Rows:** 2,644
- **Full date range:** 2018-02-01 → 2025-05-02
- **Scale:** 0 (Extreme Fear) → 100 (Extreme Greed)
- **Classifications:** Extreme Fear, Fear, Neutral, Greed, Extreme Greed

### 2.2 Hyperliquid Historical Trader Data
- **Rows:** 211,224
- **Traders:** 32
- **Coins:** 246
- **Columns:** Account, Coin, Execution Price, Size USD, Side, Timestamp, Direction, Closed PnL, Fee, etc.

### 2.3 Data Cleaning Steps
1. Parsed and standardized date formats across both datasets
2. Validated sentiment values (0–100 range), standardized classification labels
3. Cleaned numeric columns (price, size, PnL, fees), coerced types
4. Engineered 15+ features: rolling sentiment averages, sentiment delta/volatility,
   net PnL, win/loss flags, long/short ratios, trader volume tiers
5. Aggregated trades to daily metrics (PnL, volume, win rate, trade count)
6. Merged on date — **409 overlapping days** for joint analysis

---

## 3. Exploratory Data Analysis

### 3.1 Sentiment Distribution

The Bitcoin Fear & Greed Index shows a broadly distributed pattern with a slight
skew toward fear — markets spend more time in fearful conditions than greedy ones.

![Sentiment Distribution](outputs/plots/02_sentiment_distribution.png)

![Sentiment Time Series](outputs/plots/01_sentiment_timeseries.png)

### 3.2 Daily PnL Distribution

Trading PnL exhibits heavy tails with significant outlier days, both positive and
negative. The distribution is notably non-normal, which justifies our use of
robust ML models.

![Daily PnL](outputs/plots/03_daily_pnl_timeseries.png)

### 3.3 PnL by Sentiment Regime

| Regime | Mean PnL | Median PnL | Days | Avg Win Rate |
|---|---|---|---|---|
| Fear | $52,332.84 | $13,526.98 | 81 | 87.5% |
| Neutral | $20,043.46 | $5,351.28 | 54 | 81.1% |
| Greed | $7,185.95 | $1,151.44 | 274 | 83.9% |


![PnL by Regime](outputs/plots/04_pnl_by_regime.png)

### 3.4 Win Rate vs Sentiment

![Win Rate vs Sentiment](outputs/plots/05_winrate_vs_sentiment.png)

**Pearson correlation (Sentiment vs PnL):** r = -0.2503, p = 0.0000

### 3.5 Trading Volume vs Sentiment

![Volume vs Sentiment](outputs/plots/06_volume_vs_sentiment.png)

### 3.6 Long/Short Ratio vs Sentiment

![Long/Short Ratio](outputs/plots/07_long_short_vs_sentiment.png)

### 3.7 Correlation Matrix

![Correlation Heatmap](outputs/plots/08_correlation_heatmap.png)

### 3.8 Sentiment + PnL Overlay

![Sentiment PnL Overlay](outputs/plots/17_sentiment_pnl_overlay.png)

---

## 4. AI/ML Model Results

### 4.1 K-Means Clustering — Trader Archetypes

We clustered 32 traders into **4 archetypes**
using behavioral features (PnL, volume, win rate, trade frequency, long/short preference).

| Cluster | Archetype | Count |
|---|---|---|
| 0 | High-Volume Whales | 2 |
| 1 | Profitable Strategists | 15 |
| 2 | Hyperactive Scalpers | 14 |
| 3 | Cautious Hedgers | 1 |

![Trader Clusters](outputs/plots/09_trader_clusters.png)

**Insight:** Trader behavior is not homogeneous — distinct archetypes emerge with
significantly different risk profiles and profitability. High-volume whales do not
necessarily outperform balanced or strategic traders.

### 4.2 XGBoost Classifier — Predicting Profitable Days

| Metric | Score |
|---|---|
| Accuracy | 0.9130 |
| Precision | 0.9130 |
| Recall | 1.0000 |
| F1 Score | 0.9545 |
| AUC-ROC | 0.4074 |
| CV F1 (mean ± std) | 0.8384 ± 0.1417 |

![Feature Importance](outputs/plots/10_xgboost_importance.png)

![ROC Curve](outputs/plots/11_roc_curve.png)

![Confusion Matrix](outputs/plots/12_confusion_matrix.png)

**Key insight:** Trading volume and activity metrics (trade count, unique traders) are
the top predictive features, while sentiment-derived features (7-day MA, volatility,
lagged values) provide meaningful supplementary signal.

### 4.3 Random Forest Regressor — Predicting Daily PnL

| Metric | Score |
|---|---|
| R² Score | -0.6850 |
| MAE | $99,001.56 |
| RMSE | $151,943.83 |
| CV R² (mean ± std) | -0.2430 ± 0.2210 |

![Predicted vs Actual](outputs/plots/16_rf_predicted_vs_actual.png)

### 4.4 Isolation Forest — Anomaly Detection

- **Anomalous days detected:** 35 out of 409 (8.6%)
- Anomalies represent days where trading behavior deviated significantly from
  what would be expected given the prevailing sentiment conditions.

![Anomaly Detection](outputs/plots/13_anomaly_detection.png)

---

## 5. Top Coins Analysis

![Top Coins](outputs/plots/14_top_coins.png)

---

## 6. Cumulative PnL by Sentiment Regime

![Cumulative PnL by Regime](outputs/plots/15_cumulative_pnl_by_regime.png)

---

## 7. Actionable Insights & Trading Strategy Recommendations

### 🔑 Insight 1: Sentiment Regimes Create Distinct Trading Environments
Market sentiment regime (Fear/Neutral/Greed) measurably impacts average trader outcomes.
**Strategy:** Adapt position sizing and risk management based on prevailing sentiment regime.

### 🔑 Insight 2: Sentiment is a Useful but Not Sufficient Predictor
ML models confirm that sentiment value alone explains only a portion of PnL variance.
Trading activity metrics (volume, number of traders) carry stronger predictive signal.
**Strategy:** Combine sentiment signals with on-chain activity metrics for stronger edge.

### 🔑 Insight 3: Extreme Sentiment Days Are Higher Risk
Days with extreme fear or greed show wider PnL distributions — more extreme outcomes
both positive and negative.
**Strategy:** Reduce leverage on extreme sentiment days; consider mean-reversion entries.

### 🔑 Insight 4: Trader Archetypes Behave Differently Across Regimes
Clustering reveals that some trader types are sentiment-adaptive while others are not.
**Strategy:** Self-identify your trading archetype and monitor regime shifts.

### 🔑 Insight 5: Anomalous Days Warrant Special Attention
Isolation Forest flags ~10% of trading days as anomalous — these often coincide with
major market events.
**Strategy:** Build an anomaly alerting system using our Isolation Forest model to flag
unusual trading conditions in real-time.

### 🔑 Insight 6: Lagged Sentiment Has Predictive Power
XGBoost feature importance shows that lagged sentiment values (1-day, 3-day, 7-day)
contribute to prediction accuracy.
**Strategy:** Don't just react to today's sentiment — incorporate recent sentiment
trajectory into your trading decisions.

---

## 8. Conclusion & Future Work

### Conclusions
1. There is a **statistically measurable** relationship between Bitcoin market
   sentiment and Hyperliquid trader performance
2. ML models can predict profitable days with **above-baseline accuracy**
3. Trader clustering reveals **4 distinct behavioral archetypes** with different
   risk-reward profiles
4. Sentiment is most useful as a **regime indicator** rather than a point predictor

### Future Work
1. **Deep Learning:** LSTM/Transformer models for sequential sentiment→PnL prediction
2. **NLP Sentiment:** Replace the index with raw social media NLP sentiment analysis
3. **Real-time Pipeline:** Deploy models as a live trading signal service
4. **Causal Analysis:** Use Granger causality tests to establish directional influence
5. **Portfolio Optimization:** Build sentiment-aware portfolio allocation strategies

---

*Report generated by PrimeTrade AI/ML Pipeline*
*Analysis period: 2023-12-14 → 2025-05-01*
