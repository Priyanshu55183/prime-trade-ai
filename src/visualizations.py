"""
visualizations.py — Phase 4: Publication-Quality Visualizations.

Generates 15+ premium dark-themed plots saved to outputs/plots/.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap

from src.utils import (
    PLOTS_DIR, save_plot, print_section, print_subsection,
    SENTIMENT_COLORS, REGIME_COLORS, PALETTE_MAIN,
    SENTIMENT_LABELS_ORDERED,
)


# ─── Custom Colormap ─────────────────────────────────────────────────────────

FEAR_GREED_CMAP = LinearSegmentedColormap.from_list(
    "fear_greed", ["#D32F2F", "#FF7043", "#78909C", "#66BB6A", "#2E7D32"]
)


def _gradient_fill(ax, x, y, color, alpha=0.3):
    """Add a gradient fill under a line plot."""
    ax.fill_between(x, y, alpha=alpha, color=color, linewidth=0)


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 1 — Fear & Greed Index Time Series
# ═══════════════════════════════════════════════════════════════════════════════

def plot_sentiment_timeseries(sentiment_df: pd.DataFrame):
    """Plot 1: Fear & Greed Index over time with colored zones."""
    fig, ax = plt.subplots(figsize=(16, 6))

    # Color-code by value
    scatter = ax.scatter(
        sentiment_df["date"], sentiment_df["value"],
        c=sentiment_df["value"], cmap=FEAR_GREED_CMAP,
        s=8, alpha=0.7, edgecolors="none"
    )
    ax.plot(sentiment_df["date"], sentiment_df["sentiment_7d_ma"],
            color="#00B4D8", linewidth=1.5, alpha=0.9, label="7-day MA")

    # Zone bands
    ax.axhspan(0, 25, color="#D32F2F", alpha=0.08, label="Extreme Fear")
    ax.axhspan(25, 45, color="#FF7043", alpha=0.06, label="Fear")
    ax.axhspan(45, 55, color="#78909C", alpha=0.05, label="Neutral")
    ax.axhspan(55, 75, color="#66BB6A", alpha=0.06, label="Greed")
    ax.axhspan(75, 100, color="#2E7D32", alpha=0.08, label="Extreme Greed")

    ax.set_xlabel("Date")
    ax.set_ylabel("Fear & Greed Index")
    ax.set_title("Bitcoin Fear & Greed Index — Full History", fontweight="bold", fontsize=18)
    ax.legend(loc="upper left", fontsize=9, ncol=3)
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.colorbar(scatter, ax=ax, label="Sentiment Value", pad=0.02)

    save_plot(fig, "01_sentiment_timeseries.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 2 — Sentiment Distribution
# ═══════════════════════════════════════════════════════════════════════════════

def plot_sentiment_distribution(sentiment_df: pd.DataFrame):
    """Plot 2: Distribution of sentiment values with classification breakdown."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [2, 1]})

    # Histogram + KDE
    ax = axes[0]
    for label in SENTIMENT_LABELS_ORDERED:
        subset = sentiment_df[sentiment_df["classification"] == label]
        if len(subset) > 0:
            ax.hist(subset["value"], bins=20, alpha=0.6,
                    color=SENTIMENT_COLORS[label], label=label, edgecolor="none")
    ax.set_xlabel("Sentiment Value")
    ax.set_ylabel("Frequency")
    ax.set_title("Sentiment Value Distribution", fontweight="bold")
    ax.legend(fontsize=9)

    # Pie chart
    ax2 = axes[1]
    counts = sentiment_df["classification"].value_counts()
    counts = counts.reindex(SENTIMENT_LABELS_ORDERED).dropna()
    colors = [SENTIMENT_COLORS[l] for l in counts.index]
    wedges, texts, autotexts = ax2.pie(
        counts, labels=counts.index, colors=colors, autopct="%1.1f%%",
        startangle=90, textprops={"fontsize": 10, "color": "#C9D1D9"},
        pctdistance=0.8, wedgeprops={"edgecolor": "#0D1117", "linewidth": 2}
    )
    for t in autotexts:
        t.set_fontsize(9)
    ax2.set_title("Classification Breakdown", fontweight="bold")

    fig.suptitle("Bitcoin Market Sentiment Distribution", fontweight="bold", fontsize=18, y=1.02)
    save_plot(fig, "02_sentiment_distribution.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 3 — Daily PnL Time Series
# ═══════════════════════════════════════════════════════════════════════════════

def plot_daily_pnl_timeseries(merged_df: pd.DataFrame):
    """Plot 3: Daily aggregate PnL with cumulative overlay."""
    fig, ax1 = plt.subplots(figsize=(16, 6))

    # Bar chart for daily PnL
    colors = ["#43A047" if x > 0 else "#E53935" for x in merged_df["total_pnl"]]
    ax1.bar(merged_df["date"], merged_df["total_pnl"], color=colors, alpha=0.7, width=0.8)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Daily PnL ($)", color="#C9D1D9")
    ax1.axhline(y=0, color="#8B949E", linewidth=0.5, linestyle="--")

    # Cumulative PnL on secondary axis
    ax2 = ax1.twinx()
    ax2.plot(merged_df["date"], merged_df["cumulative_pnl"],
             color="#00B4D8", linewidth=2.5, alpha=0.9, label="Cumulative PnL")
    ax2.set_ylabel("Cumulative PnL ($)", color="#00B4D8")
    ax2.tick_params(axis="y", labelcolor="#00B4D8")

    ax1.set_title("Daily & Cumulative Trading PnL", fontweight="bold", fontsize=18)
    ax2.legend(loc="upper left")
    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha="right")

    save_plot(fig, "03_daily_pnl_timeseries.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 4 — PnL by Sentiment Regime (Violin)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_pnl_by_regime(merged_df: pd.DataFrame):
    """Plot 4: Violin + Box plot of PnL by sentiment regime."""
    fig, ax = plt.subplots(figsize=(12, 7))

    order = ["Fear", "Neutral", "Greed"]
    palette = [REGIME_COLORS[r] for r in order]

    parts = ax.violinplot(
        [merged_df[merged_df["sentiment_regime"] == r]["total_pnl"].dropna() for r in order],
        positions=range(len(order)),
        showmeans=True, showmedians=True
    )
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(palette[i])
        pc.set_alpha(0.6)
    parts["cmeans"].set_color("#FDCB6E")
    parts["cmedians"].set_color("#FFFFFF")

    # Overlay box plots
    bp = ax.boxplot(
        [merged_df[merged_df["sentiment_regime"] == r]["total_pnl"].dropna() for r in order],
        positions=range(len(order)), widths=0.15, patch_artist=True,
        boxprops=dict(facecolor="none", edgecolor="#8B949E"),
        whiskerprops=dict(color="#8B949E"),
        capprops=dict(color="#8B949E"),
        medianprops=dict(color="#FDCB6E", linewidth=2),
        flierprops=dict(marker="o", markerfacecolor="#E84393", markersize=4, alpha=0.5),
    )

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, fontsize=13)
    ax.set_ylabel("Daily PnL ($)")
    ax.set_title("Daily PnL Distribution by Market Sentiment Regime",
                 fontweight="bold", fontsize=18)
    ax.axhline(y=0, color="#8B949E", linewidth=0.5, linestyle="--")

    # Add annotations
    for i, regime in enumerate(order):
        subset = merged_df[merged_df["sentiment_regime"] == regime]["total_pnl"]
        ax.annotate(
            f"μ=${subset.mean():,.0f}\nn={len(subset)}",
            xy=(i, subset.max() * 0.9),
            ha="center", fontsize=10, color=palette[i], fontweight="bold"
        )

    save_plot(fig, "04_pnl_by_regime.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 5 — Win Rate vs Sentiment Value (Scatter + Regression)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_winrate_vs_sentiment(merged_df: pd.DataFrame):
    """Plot 5: Scatter of win rate vs sentiment with regression line."""
    fig, ax = plt.subplots(figsize=(12, 7))

    scatter = ax.scatter(
        merged_df["value"], merged_df["win_rate"],
        c=merged_df["value"], cmap=FEAR_GREED_CMAP,
        s=60, alpha=0.7, edgecolors="#30363D", linewidth=0.5
    )

    # Regression line
    valid = merged_df.dropna(subset=["value", "win_rate"])
    z = np.polyfit(valid["value"], valid["win_rate"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(valid["value"].min(), valid["value"].max(), 100)
    ax.plot(x_line, p(x_line), color="#E84393", linewidth=2.5,
            linestyle="--", label=f"Trend (slope={z[0]:.4f})")

    ax.set_xlabel("Fear & Greed Index Value")
    ax.set_ylabel("Daily Win Rate")
    ax.set_title("Win Rate vs Market Sentiment", fontweight="bold", fontsize=18)
    ax.legend(fontsize=12)
    plt.colorbar(scatter, ax=ax, label="Sentiment Value")

    save_plot(fig, "05_winrate_vs_sentiment.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 6 — Trading Volume vs Sentiment
# ═══════════════════════════════════════════════════════════════════════════════

def plot_volume_vs_sentiment(merged_df: pd.DataFrame):
    """Plot 6: Average trading volume by sentiment classification."""
    fig, ax = plt.subplots(figsize=(12, 7))

    vol_by_class = merged_df.groupby("classification")["total_volume_usd"].mean()
    vol_by_class = vol_by_class.reindex(
        [l for l in SENTIMENT_LABELS_ORDERED if l in vol_by_class.index]
    )

    colors = [SENTIMENT_COLORS.get(l, "#78909C") for l in vol_by_class.index]
    bars = ax.bar(vol_by_class.index, vol_by_class.values, color=colors,
                  edgecolor="#30363D", linewidth=1.5, alpha=0.85)

    # Add value labels
    for bar, val in zip(bars, vol_by_class.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + val*0.02,
                f"${val:,.0f}", ha="center", va="bottom", fontsize=11,
                fontweight="bold", color="#C9D1D9")

    ax.set_xlabel("Sentiment Classification")
    ax.set_ylabel("Average Daily Volume (USD)")
    ax.set_title("Trading Volume by Market Sentiment",
                 fontweight="bold", fontsize=18)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha="right")

    save_plot(fig, "06_volume_vs_sentiment.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 7 — Long/Short Ratio vs Sentiment
# ═══════════════════════════════════════════════════════════════════════════════

def plot_long_short_vs_sentiment(merged_df: pd.DataFrame):
    """Plot 7: Long/Short ratio grouped by sentiment regime."""
    fig, ax = plt.subplots(figsize=(12, 7))

    order = ["Fear", "Neutral", "Greed"]
    means = []
    stds = []
    for regime in order:
        subset = merged_df[merged_df["sentiment_regime"] == regime]["long_short_ratio"].dropna()
        means.append(subset.mean())
        stds.append(subset.std())

    colors = [REGIME_COLORS[r] for r in order]
    bars = ax.bar(order, means, yerr=stds, color=colors, capsize=8,
                  edgecolor="#30363D", linewidth=1.5, alpha=0.85,
                  error_kw={"elinewidth": 2, "ecolor": "#8B949E"})

    ax.axhline(y=1.0, color="#FDCB6E", linewidth=1.5, linestyle="--",
               label="Balanced (L/S = 1.0)")

    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f"{mean:.2f}", ha="center", fontsize=13, fontweight="bold",
                color="#C9D1D9")

    ax.set_xlabel("Sentiment Regime")
    ax.set_ylabel("Long/Short Ratio")
    ax.set_title("Long/Short Ratio by Market Sentiment Regime",
                 fontweight="bold", fontsize=18)
    ax.legend(fontsize=12)

    save_plot(fig, "07_long_short_vs_sentiment.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 8 — Correlation Heatmap
# ═══════════════════════════════════════════════════════════════════════════════

def plot_correlation_heatmap(eda_results: dict):
    """Plot 8: Correlation heatmap of key features."""
    fig, ax = plt.subplots(figsize=(14, 10))

    corr = eda_results["corr_matrix"]

    # Custom diverging colormap
    cmap = LinearSegmentedColormap.from_list(
        "custom_diverging", ["#E53935", "#161B22", "#43A047"]
    )

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap=cmap,
        center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.5, linecolor="#30363D",
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        annot_kws={"fontsize": 10},
        ax=ax,
    )

    ax.set_title("Feature Correlation Matrix",
                 fontweight="bold", fontsize=18, pad=20)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    save_plot(fig, "08_correlation_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 9 — Trader Clusters (PCA)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_trader_clusters(clustering_results: dict):
    """Plot 9: PCA scatter plot of trader clusters."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    profiles = clustering_results["profiles"]
    cluster_names = clustering_results["cluster_names"]
    n_clusters = len(cluster_names)
    colors = PALETTE_MAIN[:n_clusters]

    # PCA plot
    ax = axes[0]
    for i, (cid, name) in enumerate(cluster_names.items()):
        subset = profiles[profiles["cluster"] == cid]
        ax.scatter(subset["pca_1"], subset["pca_2"],
                   c=colors[i], s=40, alpha=0.7, label=name, edgecolors="#30363D")
    pv = clustering_results["pca_variance"]
    ax.set_xlabel(f"PC1 ({pv[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pv[1]:.1%} variance)")
    ax.set_title("PCA — Trader Clusters", fontweight="bold", fontsize=15)
    ax.legend(fontsize=9, loc="best")

    # t-SNE plot
    ax2 = axes[1]
    for i, (cid, name) in enumerate(cluster_names.items()):
        subset = profiles[profiles["cluster"] == cid]
        ax2.scatter(subset["tsne_1"], subset["tsne_2"],
                    c=colors[i], s=40, alpha=0.7, label=name, edgecolors="#30363D")
    ax2.set_xlabel("t-SNE Dimension 1")
    ax2.set_ylabel("t-SNE Dimension 2")
    ax2.set_title("t-SNE — Trader Clusters", fontweight="bold", fontsize=15)
    ax2.legend(fontsize=9, loc="best")

    fig.suptitle("Trader Archetype Clustering (K-Means)",
                 fontweight="bold", fontsize=18, y=1.02)
    save_plot(fig, "09_trader_clusters.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 10 — XGBoost Feature Importance
# ═══════════════════════════════════════════════════════════════════════════════

def plot_xgboost_importance(xgb_results: dict):
    """Plot 10: Feature importance from XGBoost classifier."""
    fig, ax = plt.subplots(figsize=(12, 8))

    imp = xgb_results["importance"].head(15)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(imp)))

    bars = ax.barh(
        imp["feature"], imp["importance"],
        color=colors, edgecolor="#30363D", linewidth=1
    )

    for bar, val in zip(bars, imp["importance"]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=10, color="#C9D1D9")

    ax.set_xlabel("Feature Importance (Gain)")
    ax.set_title("XGBoost — Feature Importance for Profitable Day Prediction",
                 fontweight="bold", fontsize=16)
    ax.invert_yaxis()

    save_plot(fig, "10_xgboost_importance.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 11 — ROC Curve
# ═══════════════════════════════════════════════════════════════════════════════

def plot_roc_curve(xgb_results: dict):
    """Plot 11: ROC curve for XGBoost classifier."""
    fig, ax = plt.subplots(figsize=(10, 8))

    fpr = xgb_results["fpr"]
    tpr = xgb_results["tpr"]
    auc = xgb_results["auc"]

    ax.plot(fpr, tpr, color="#6C5CE7", linewidth=3,
            label=f"XGBoost (AUC = {auc:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.15, color="#6C5CE7")
    ax.plot([0, 1], [0, 1], color="#8B949E", linewidth=1.5,
            linestyle="--", label="Random Baseline")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Profitable Day Classification",
                 fontweight="bold", fontsize=18)
    ax.legend(fontsize=13, loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    save_plot(fig, "11_roc_curve.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 12 — Confusion Matrix
# ═══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(xgb_results: dict):
    """Plot 12: Confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8, 7))

    cm = xgb_results["confusion_matrix"]
    labels = ["Unprofitable", "Profitable"]

    cmap = LinearSegmentedColormap.from_list("cm_cmap", ["#161B22", "#6C5CE7"])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=cmap,
        xticklabels=labels, yticklabels=labels,
        linewidths=2, linecolor="#30363D",
        annot_kws={"fontsize": 18, "fontweight": "bold"},
        ax=ax,
    )

    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("Actual", fontsize=13)
    ax.set_title("Confusion Matrix — XGBoost Classifier",
                 fontweight="bold", fontsize=16)

    # Add accuracy annotation
    acc = xgb_results["accuracy"]
    ax.annotate(f"Accuracy: {acc:.1%}", xy=(0.5, -0.12),
                xycoords="axes fraction", ha="center", fontsize=13,
                color="#FDCB6E", fontweight="bold")

    save_plot(fig, "12_confusion_matrix.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 13 — Anomaly Detection Overlay
# ═══════════════════════════════════════════════════════════════════════════════

def plot_anomaly_detection(anomaly_results: dict, merged_df: pd.DataFrame):
    """Plot 13: Anomalous trading days overlaid on PnL time series."""
    fig, ax = plt.subplots(figsize=(16, 7))

    anomaly_df = anomaly_results["anomaly_df"]
    normal = anomaly_df[anomaly_df["anomaly"] == 0]
    anomalous = anomaly_df[anomaly_df["anomaly"] == 1]

    ax.scatter(normal["date"], normal["total_pnl"],
               c="#00B894", s=30, alpha=0.6, label="Normal Days", edgecolors="none")
    ax.scatter(anomalous["date"], anomalous["total_pnl"],
               c="#E84393", s=100, alpha=0.9, label="Anomalous Days",
               edgecolors="#FDCB6E", linewidth=2, marker="D")

    # Connect with line
    ax.plot(anomaly_df["date"], anomaly_df["total_pnl"],
            color="#8B949E", linewidth=0.5, alpha=0.3)

    ax.axhline(y=0, color="#8B949E", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily PnL ($)")
    ax.set_title("Anomaly Detection — Unusual Trading Days (Isolation Forest)",
                 fontweight="bold", fontsize=18)
    ax.legend(fontsize=12)

    # Annotate top anomalies
    top_anomalies = anomalous.nsmallest(3, "anomaly_score")
    for _, row in top_anomalies.iterrows():
        ax.annotate(
            f"{row['date'].date()}\n${row['total_pnl']:,.0f}",
            xy=(row["date"], row["total_pnl"]),
            xytext=(10, 20), textcoords="offset points",
            fontsize=9, color="#E84393",
            arrowprops=dict(arrowstyle="->", color="#E84393", lw=1.5),
        )

    save_plot(fig, "13_anomaly_detection.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 14 — Top Coins PnL Breakdown
# ═══════════════════════════════════════════════════════════════════════════════

def plot_top_coins(eda_results: dict):
    """Plot 14: Horizontal bar chart of top coins by PnL."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    coin_stats = eda_results["coin_stats"]

    # Top 15 by volume
    top_vol = coin_stats.nlargest(15, "total_volume")
    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_vol)))
    ax.barh(top_vol["coin"], top_vol["total_volume"], color=colors,
            edgecolor="#30363D")
    ax.set_xlabel("Total Volume (USD)")
    ax.set_title("Top 15 Coins by Trading Volume", fontweight="bold", fontsize=14)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
    ax.invert_yaxis()

    # Top 15 by PnL (color by positive/negative)
    top_pnl = coin_stats.nlargest(15, "total_pnl")
    ax2 = axes[1]
    pnl_colors = ["#43A047" if x > 0 else "#E53935" for x in top_pnl["total_pnl"]]
    ax2.barh(top_pnl["coin"], top_pnl["total_pnl"], color=pnl_colors,
             edgecolor="#30363D")
    ax2.set_xlabel("Total PnL ($)")
    ax2.set_title("Top 15 Coins by PnL", fontweight="bold", fontsize=14)
    ax2.axvline(x=0, color="#8B949E", linewidth=0.5, linestyle="--")
    ax2.invert_yaxis()

    fig.suptitle("Coin Performance Analysis", fontweight="bold", fontsize=18, y=1.02)
    save_plot(fig, "14_top_coins.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 15 — Cumulative PnL by Sentiment Regime
# ═══════════════════════════════════════════════════════════════════════════════

def plot_cumulative_pnl_by_regime(merged_df: pd.DataFrame):
    """Plot 15: Cumulative PnL area chart split by sentiment regime."""
    fig, ax = plt.subplots(figsize=(16, 7))

    df = merged_df.sort_values("date").copy()

    for regime in ["Fear", "Neutral", "Greed"]:
        mask = df["sentiment_regime"] == regime
        regime_pnl = df["total_pnl"].where(mask, 0).cumsum()
        color = REGIME_COLORS[regime]
        ax.plot(df["date"], regime_pnl, color=color, linewidth=2, label=regime, alpha=0.9)
        ax.fill_between(df["date"], regime_pnl, alpha=0.15, color=color)

    # Total cumulative
    ax.plot(df["date"], df["cumulative_pnl"], color="#FDCB6E",
            linewidth=2.5, linestyle="--", label="Total Cumulative", alpha=0.8)

    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative PnL ($)")
    ax.set_title("Cumulative PnL Contribution by Sentiment Regime",
                 fontweight="bold", fontsize=18)
    ax.legend(fontsize=12)
    ax.axhline(y=0, color="#8B949E", linewidth=0.5, linestyle="--")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    save_plot(fig, "15_cumulative_pnl_by_regime.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 16 — Random Forest: Predicted vs Actual PnL
# ═══════════════════════════════════════════════════════════════════════════════

def plot_rf_predicted_vs_actual(rf_results: dict):
    """Plot 16: Scatter of predicted vs actual PnL from Random Forest."""
    fig, ax = plt.subplots(figsize=(10, 8))

    y_test = rf_results["y_test"]
    y_pred = rf_results["y_pred"]

    ax.scatter(y_test, y_pred, c="#6C5CE7", s=50, alpha=0.7,
               edgecolors="#30363D", linewidth=0.5)

    # Perfect prediction line
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, color="#E84393", linewidth=2, linestyle="--",
            label="Perfect Prediction")

    r2 = rf_results["r2"]
    mae = rf_results["mae"]
    ax.annotate(f"R² = {r2:.3f}\nMAE = ${mae:,.0f}",
                xy=(0.05, 0.92), xycoords="axes fraction",
                fontsize=14, fontweight="bold", color="#00B894",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#161B22",
                          edgecolor="#30363D"))

    ax.set_xlabel("Actual Daily PnL ($)")
    ax.set_ylabel("Predicted Daily PnL ($)")
    ax.set_title("Random Forest — Predicted vs Actual PnL",
                 fontweight="bold", fontsize=18)
    ax.legend(fontsize=12)

    save_plot(fig, "16_rf_predicted_vs_actual.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 17 — Sentiment + PnL Dual Axis Time Series
# ═══════════════════════════════════════════════════════════════════════════════

def plot_sentiment_pnl_overlay(merged_df: pd.DataFrame):
    """Plot 17: Overlaid sentiment and PnL time series."""
    fig, ax1 = plt.subplots(figsize=(16, 7))

    # Sentiment on primary axis
    ax1.fill_between(merged_df["date"], merged_df["value"],
                     alpha=0.3, color="#6C5CE7")
    ax1.plot(merged_df["date"], merged_df["value"],
             color="#6C5CE7", linewidth=2, label="Sentiment Index")
    ax1.set_ylabel("Fear & Greed Index", color="#6C5CE7", fontsize=13)
    ax1.tick_params(axis="y", labelcolor="#6C5CE7")
    ax1.set_ylim(0, 100)

    # PnL on secondary axis
    ax2 = ax1.twinx()
    colors = ["#43A047" if x > 0 else "#E53935" for x in merged_df["total_pnl"]]
    ax2.bar(merged_df["date"], merged_df["total_pnl"],
            color=colors, alpha=0.5, width=0.8)
    ax2.set_ylabel("Daily PnL ($)", color="#C9D1D9", fontsize=13)

    ax1.set_xlabel("Date")
    ax1.set_title("Market Sentiment vs Trading PnL — Dual Overlay",
                  fontweight="bold", fontsize=18)

    # Combined legend
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend_elements = [
        Line2D([0], [0], color="#6C5CE7", linewidth=2, label="Sentiment Index"),
        Patch(facecolor="#43A047", alpha=0.5, label="Positive PnL"),
        Patch(facecolor="#E53935", alpha=0.5, label="Negative PnL"),
    ]
    ax1.legend(handles=legend_elements, loc="upper left", fontsize=11)

    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha="right")

    save_plot(fig, "17_sentiment_pnl_overlay.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  MASTER VISUALIZATION PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_visualizations(data: dict, eda_results: dict, ml_results: dict):
    """Generate all visualizations."""
    print_section("📊 GENERATING VISUALIZATIONS")

    sentiment_df = data["sentiment"]
    merged_df = data["merged"]

    print_subsection("Generating plots...")

    plot_sentiment_timeseries(sentiment_df)
    plot_sentiment_distribution(sentiment_df)
    plot_daily_pnl_timeseries(merged_df)
    plot_pnl_by_regime(merged_df)
    plot_winrate_vs_sentiment(merged_df)
    plot_volume_vs_sentiment(merged_df)
    plot_long_short_vs_sentiment(merged_df)
    plot_correlation_heatmap(eda_results)
    plot_trader_clusters(ml_results["clustering"])
    plot_xgboost_importance(ml_results["xgboost"])
    plot_roc_curve(ml_results["xgboost"])
    plot_confusion_matrix(ml_results["xgboost"])
    plot_anomaly_detection(ml_results["anomaly"], merged_df)
    plot_top_coins(eda_results)
    plot_cumulative_pnl_by_regime(merged_df)
    plot_rf_predicted_vs_actual(ml_results["random_forest"])
    plot_sentiment_pnl_overlay(merged_df)

    print(f"\n  ✅ All 17 visualizations saved to {PLOTS_DIR}")
