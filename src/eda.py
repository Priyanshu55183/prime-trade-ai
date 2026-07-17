"""
eda.py — Phase 2: Exploratory Data Analysis.

Generates statistical summaries and EDA insights from cleaned data.
"""

import pandas as pd
import numpy as np
from scipy import stats
from src.utils import (
    SENTIMENT_LABELS_ORDERED, REGIME_COLORS,
    print_section, print_subsection,
)


def run_eda(data: dict) -> dict:
    """Run full EDA on cleaned data. Returns dict of computed statistics."""
    print_section("🔍 EXPLORATORY DATA ANALYSIS")

    sentiment_df = data["sentiment"]
    trades_df = data["trades"]
    daily_df = data["daily"]
    merged_df = data["merged"]
    profiles_df = data["profiles"]

    eda_results = {}

    # ═══════════════════════════════════════════════════════════════════════
    #  1. SENTIMENT DISTRIBUTION ANALYSIS
    # ═══════════════════════════════════════════════════════════════════════
    print_subsection("1. Sentiment Distribution")

    sentiment_stats = sentiment_df["value"].describe()
    print(f"  Mean: {sentiment_stats['mean']:.1f}")
    print(f"  Std:  {sentiment_stats['std']:.1f}")
    print(f"  Skewness: {sentiment_df['value'].skew():.3f}")
    print(f"  Kurtosis: {sentiment_df['value'].kurtosis():.3f}")

    eda_results["sentiment_stats"] = sentiment_stats
    eda_results["sentiment_skew"] = sentiment_df["value"].skew()
    eda_results["sentiment_kurtosis"] = sentiment_df["value"].kurtosis()

    # ═══════════════════════════════════════════════════════════════════════
    #  2. PnL DISTRIBUTION ANALYSIS
    # ═══════════════════════════════════════════════════════════════════════
    print_subsection("2. Daily PnL Distribution")

    pnl_stats = merged_df["total_pnl"].describe()
    print(f"  Mean daily PnL:   ${pnl_stats['mean']:>12,.2f}")
    print(f"  Median daily PnL: ${merged_df['total_pnl'].median():>12,.2f}")
    print(f"  Std:              ${pnl_stats['std']:>12,.2f}")
    print(f"  Skewness: {merged_df['total_pnl'].skew():.3f}")
    print(f"  Kurtosis: {merged_df['total_pnl'].kurtosis():.3f}")
    print(f"  Best day:  ${merged_df['total_pnl'].max():>12,.2f}")
    print(f"  Worst day: ${merged_df['total_pnl'].min():>12,.2f}")

    eda_results["pnl_stats"] = pnl_stats
    eda_results["pnl_skew"] = merged_df["total_pnl"].skew()
    eda_results["pnl_kurtosis"] = merged_df["total_pnl"].kurtosis()

    # ═══════════════════════════════════════════════════════════════════════
    #  3. PnL BY SENTIMENT REGIME
    # ═══════════════════════════════════════════════════════════════════════
    print_subsection("3. PnL by Sentiment Regime")

    regime_pnl = merged_df.groupby("sentiment_regime").agg(
        mean_pnl=("total_pnl", "mean"),
        median_pnl=("total_pnl", "median"),
        std_pnl=("total_pnl", "std"),
        total_pnl=("total_pnl", "sum"),
        day_count=("total_pnl", "count"),
        win_rate_avg=("win_rate", "mean"),
        avg_volume=("total_volume_usd", "mean"),
    )
    print(regime_pnl.to_string())
    eda_results["regime_pnl"] = regime_pnl

    # Statistical test: ANOVA across regimes
    regime_groups = [
        group["total_pnl"].values
        for _, group in merged_df.groupby("sentiment_regime")
    ]
    if len(regime_groups) >= 2:
        f_stat, p_val = stats.f_oneway(*regime_groups)
        print(f"\n  ANOVA F-stat: {f_stat:.3f}, p-value: {p_val:.4f}")
        print(f"  {'✅ Significant' if p_val < 0.05 else '❌ Not significant'} "
              f"difference in PnL across sentiment regimes")
        eda_results["anova_f"] = f_stat
        eda_results["anova_p"] = p_val

    # ═══════════════════════════════════════════════════════════════════════
    #  4. CORRELATION ANALYSIS
    # ═══════════════════════════════════════════════════════════════════════
    print_subsection("4. Correlation Analysis")

    corr_cols = [
        "value", "sentiment_7d_ma", "sentiment_delta", "sentiment_volatility",
        "total_pnl", "total_volume_usd", "trade_count", "win_rate",
        "long_short_ratio", "avg_trade_size", "unique_traders",
    ]
    available_cols = [c for c in corr_cols if c in merged_df.columns]
    corr_matrix = merged_df[available_cols].corr()

    # Key correlations with sentiment
    if "value" in corr_matrix.columns:
        print("  Correlations with Sentiment Value:")
        sentiment_corrs = corr_matrix["value"].drop("value").sort_values(ascending=False)
        for feat, corr in sentiment_corrs.items():
            symbol = "↑" if corr > 0 else "↓"
            print(f"    {feat:>25}: {corr:>7.3f} {symbol}")

    eda_results["corr_matrix"] = corr_matrix

    # Pearson correlation: sentiment value vs PnL
    if "value" in merged_df.columns and "total_pnl" in merged_df.columns:
        r, p = stats.pearsonr(merged_df["value"], merged_df["total_pnl"])
        print(f"\n  Pearson r (sentiment vs PnL): {r:.4f}, p={p:.4f}")
        eda_results["pearson_r_pnl"] = r
        eda_results["pearson_p_pnl"] = p

    # ═══════════════════════════════════════════════════════════════════════
    #  5. WIN RATE vs SENTIMENT
    # ═══════════════════════════════════════════════════════════════════════
    print_subsection("5. Win Rate vs Sentiment")

    if "value" in merged_df.columns and "win_rate" in merged_df.columns:
        r, p = stats.pearsonr(
            merged_df["value"].dropna(),
            merged_df["win_rate"].dropna()
        )
        print(f"  Pearson r (sentiment vs win rate): {r:.4f}, p={p:.4f}")
        eda_results["pearson_r_wr"] = r
        eda_results["pearson_p_wr"] = p

    # Win rate by regime
    wr_by_regime = merged_df.groupby("sentiment_regime")["win_rate"].agg(["mean", "std"])
    print("  Win rate by regime:")
    print(wr_by_regime.to_string())
    eda_results["wr_by_regime"] = wr_by_regime

    # ═══════════════════════════════════════════════════════════════════════
    #  6. VOLUME vs SENTIMENT
    # ═══════════════════════════════════════════════════════════════════════
    print_subsection("6. Volume vs Sentiment")

    vol_by_regime = merged_df.groupby("sentiment_regime")["total_volume_usd"].agg(
        ["mean", "median", "sum"]
    )
    print("  Volume by regime:")
    print(vol_by_regime.to_string())
    eda_results["vol_by_regime"] = vol_by_regime

    # ═══════════════════════════════════════════════════════════════════════
    #  7. LONG/SHORT RATIO vs SENTIMENT
    # ═══════════════════════════════════════════════════════════════════════
    print_subsection("7. Long/Short Ratio vs Sentiment")

    ls_by_regime = merged_df.groupby("sentiment_regime")["long_short_ratio"].agg(
        ["mean", "median"]
    )
    print("  Long/Short ratio by regime:")
    print(ls_by_regime.to_string())
    eda_results["ls_by_regime"] = ls_by_regime

    if "value" in merged_df.columns and "long_short_ratio" in merged_df.columns:
        valid = merged_df.dropna(subset=["value", "long_short_ratio"])
        r, p = stats.pearsonr(valid["value"], valid["long_short_ratio"])
        print(f"  Pearson r (sentiment vs L/S ratio): {r:.4f}, p={p:.4f}")
        eda_results["pearson_r_ls"] = r
        eda_results["pearson_p_ls"] = p

    # ═══════════════════════════════════════════════════════════════════════
    #  8. TOP COINS ANALYSIS
    # ═══════════════════════════════════════════════════════════════════════
    print_subsection("8. Top Coins Analysis")

    closed_trades = trades_df[trades_df["is_closed"] == 1]
    coin_stats = closed_trades.groupby("coin").agg(
        total_pnl=("closed_pnl", "sum"),
        trade_count=("closed_pnl", "count"),
        total_volume=("size_usd", "sum"),
        avg_pnl=("closed_pnl", "mean"),
        win_count=("is_win", "sum"),
    ).reset_index()
    coin_stats["win_rate"] = coin_stats["win_count"] / coin_stats["trade_count"]
    coin_stats = coin_stats.sort_values("total_volume", ascending=False)

    print("  Top 10 coins by volume:")
    top10 = coin_stats.head(10)
    for _, row in top10.iterrows():
        print(f"    {row['coin']:>12}: Vol ${row['total_volume']:>14,.0f} | "
              f"PnL ${row['total_pnl']:>12,.2f} | "
              f"WR {row['win_rate']:.1%} | "
              f"Trades {row['trade_count']:>6,}")

    eda_results["coin_stats"] = coin_stats
    eda_results["top_coins"] = top10

    # ═══════════════════════════════════════════════════════════════════════
    #  9. TRADER PROFILE ANALYSIS
    # ═══════════════════════════════════════════════════════════════════════
    print_subsection("9. Trader Profile Summary")

    tier_stats = profiles_df.groupby("volume_tier", observed=True).agg(
        count=("account", "count"),
        avg_pnl=("total_pnl", "mean"),
        avg_win_rate=("win_rate", "mean"),
        avg_volume=("total_volume", "mean"),
        avg_trades_per_day=("trades_per_day", "mean"),
    )
    print(tier_stats.to_string())
    eda_results["tier_stats"] = tier_stats

    # ═══════════════════════════════════════════════════════════════════════
    #  10. TEMPORAL PATTERNS
    # ═══════════════════════════════════════════════════════════════════════
    print_subsection("10. Temporal Patterns")

    # Day of week analysis
    trades_df_copy = trades_df.copy()
    closed_copy = trades_df_copy[trades_df_copy["is_closed"] == 1]
    dow_pnl = closed_copy.groupby("day_of_week").agg(
        mean_pnl=("closed_pnl", "mean"),
        total_pnl=("closed_pnl", "sum"),
        trade_count=("closed_pnl", "count"),
    )
    day_names = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    dow_pnl.index = dow_pnl.index.map(day_names)
    print("  PnL by Day of Week:")
    print(dow_pnl.to_string())
    eda_results["dow_pnl"] = dow_pnl

    # Hour of day analysis
    hour_pnl = closed_copy.groupby("hour").agg(
        mean_pnl=("closed_pnl", "mean"),
        trade_count=("closed_pnl", "count"),
    )
    eda_results["hour_pnl"] = hour_pnl

    print(f"\n  ✅ EDA complete — {len(eda_results)} result sets generated.")
    return eda_results
