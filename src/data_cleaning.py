"""
data_cleaning.py — Phase 1: Data Cleaning & Feature Engineering Pipeline.

Loads raw CSVs, cleans data, engineers features, merges datasets,
and exports cleaned artifacts.
"""

import pandas as pd
import numpy as np
from src.utils import (
    SENTIMENT_CSV, TRADES_CSV, CLEANED_DIR,
    SENTIMENT_LABELS_ORDERED, SENTIMENT_REGIME_MAP,
    print_section, print_subsection,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  SENTIMENT DATA CLEANING
# ═══════════════════════════════════════════════════════════════════════════════

def clean_sentiment_data() -> pd.DataFrame:
    """Load, clean, and feature-engineer the Fear & Greed Index dataset."""
    print_section("Phase 1A — Cleaning Sentiment Data")

    df = pd.read_csv(SENTIMENT_CSV)
    print(f"  Raw rows: {len(df):,}")
    print(f"  Columns: {list(df.columns)}")

    # ── Parse dates ──────────────────────────────────────────────────────
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df = df.drop(columns=["timestamp"], errors="ignore")

    # ── Validate sentiment value ────────────────────────────────────────
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    df = df[(df["value"] >= 0) & (df["value"] <= 100)]

    # ── Standardize classification labels ────────────────────────────────
    df["classification"] = df["classification"].str.strip().str.title()
    # Map any inconsistent labels
    label_map = {
        "Extreme Fear": "Extreme Fear",
        "Fear": "Fear",
        "Neutral": "Neutral",
        "Greed": "Greed",
        "Extreme Greed": "Extreme Greed",
    }
    df["classification"] = df["classification"].map(label_map)
    df = df.dropna(subset=["classification"])

    # ── Sort by date and remove duplicates ──────────────────────────────
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)

    # ── Feature Engineering ─────────────────────────────────────────────
    print_subsection("Engineering Sentiment Features")

    # Rolling averages
    df["sentiment_7d_ma"] = df["value"].rolling(window=7, min_periods=1).mean()
    df["sentiment_14d_ma"] = df["value"].rolling(window=14, min_periods=1).mean()

    # Sentiment change (day-over-day delta)
    df["sentiment_delta"] = df["value"].diff()

    # Sentiment regime (simplified binary/ternary)
    df["sentiment_regime"] = df["classification"].map(SENTIMENT_REGIME_MAP)

    # Sentiment volatility (7-day rolling std)
    df["sentiment_volatility"] = df["value"].rolling(window=7, min_periods=1).std()

    # Is extreme (Extreme Fear or Extreme Greed)
    df["is_extreme"] = df["classification"].isin(["Extreme Fear", "Extreme Greed"]).astype(int)

    # ── Summary ─────────────────────────────────────────────────────────
    print(f"  Cleaned rows: {len(df):,}")
    print(f"  Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"  Classification distribution:")
    for label in SENTIMENT_LABELS_ORDERED:
        count = (df["classification"] == label).sum()
        print(f"    {label:>15}: {count:>5} ({count/len(df)*100:.1f}%)")

    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  TRADER DATA CLEANING
# ═══════════════════════════════════════════════════════════════════════════════

def clean_trader_data() -> pd.DataFrame:
    """Load, clean, and feature-engineer the Hyperliquid trader dataset."""
    print_section("Phase 1B — Cleaning Trader Data")

    df = pd.read_csv(TRADES_CSV)
    print(f"  Raw rows: {len(df):,}")
    print(f"  Columns: {list(df.columns)}")

    # ── Standardize column names ─────────────────────────────────────────
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("(", "")
        .str.replace(")", "")
    )

    # Rename for consistency
    rename_map = {
        "account": "account",
        "coin": "coin",
        "execution_price": "exec_price",
        "size_tokens": "size_tokens",
        "size_usd": "size_usd",
        "side": "side",
        "timestamp_ist": "timestamp_ist",
        "start_position": "start_position",
        "direction": "direction",
        "closed_pnl": "closed_pnl",
        "transaction_hash": "tx_hash",
        "order_id": "order_id",
        "crossed": "crossed",
        "fee": "fee",
        "trade_id": "trade_id",
        "timestamp": "raw_timestamp",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # ── Parse timestamps ─────────────────────────────────────────────────
    # Timestamp IST format: "02-12-2024 22:50"
    df["datetime"] = pd.to_datetime(df["timestamp_ist"], format="%d-%m-%Y %H:%M", errors="coerce")
    df = df.dropna(subset=["datetime"])
    df["date"] = df["datetime"].dt.date
    df["date"] = pd.to_datetime(df["date"])
    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.dayofweek  # 0=Mon, 6=Sun

    # ── Clean numeric columns ────────────────────────────────────────────
    numeric_cols = ["exec_price", "size_tokens", "size_usd", "start_position",
                    "closed_pnl", "fee"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── Clean categorical columns ────────────────────────────────────────
    if "side" in df.columns:
        df["side"] = df["side"].str.strip().str.upper()
    if "direction" in df.columns:
        df["direction"] = df["direction"].str.strip().str.title()

    # ── Feature Engineering (trade-level) ────────────────────────────────
    print_subsection("Engineering Trade-Level Features")

    # Net PnL per trade
    df["net_pnl"] = df["closed_pnl"].fillna(0) - df["fee"].fillna(0)

    # Win/Loss flag (only for closed trades)
    df["is_closed"] = df["direction"].str.contains("Close", case=False, na=False).astype(int)
    df["is_win"] = ((df["closed_pnl"] > 0) & (df["is_closed"] == 1)).astype(int)
    df["is_loss"] = ((df["closed_pnl"] < 0) & (df["is_closed"] == 1)).astype(int)

    # Trade direction simplified
    df["is_long"] = df["side"].isin(["BUY"]).astype(int)
    df["is_short"] = df["side"].isin(["SELL"]).astype(int)

    # ── Drop rows with critical nulls ─────────────────────────────────────
    df = df.dropna(subset=["account", "size_usd"]).reset_index(drop=True)

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"  Cleaned rows: {len(df):,}")
    print(f"  Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"  Unique accounts: {df['account'].nunique():,}")
    print(f"  Unique coins: {df['coin'].nunique():,}")
    print(f"  Total volume (USD): ${df['size_usd'].sum():,.0f}")
    print(f"  Side distribution: {df['side'].value_counts().to_dict()}")

    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  DAILY AGGREGATION
# ═══════════════════════════════════════════════════════════════════════════════

def aggregate_daily_trader_stats(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate trade-level data to daily metrics."""
    print_subsection("Aggregating Daily Trader Statistics")

    # Filter to closed trades for PnL metrics
    closed = trades_df[trades_df["is_closed"] == 1]

    daily = closed.groupby("date").agg(
        total_pnl=("closed_pnl", "sum"),
        total_net_pnl=("net_pnl", "sum"),
        total_fees=("fee", "sum"),
        total_volume_usd=("size_usd", "sum"),
        trade_count=("closed_pnl", "count"),
        win_count=("is_win", "sum"),
        loss_count=("is_loss", "sum"),
        avg_trade_size=("size_usd", "mean"),
        median_trade_size=("size_usd", "median"),
        max_trade_size=("size_usd", "max"),
        avg_pnl_per_trade=("closed_pnl", "mean"),
        pnl_std=("closed_pnl", "std"),
        unique_traders=("account", "nunique"),
        unique_coins=("coin", "nunique"),
        long_trades=("is_long", "sum"),
        short_trades=("is_short", "sum"),
    ).reset_index()

    # Derived metrics
    daily["win_rate"] = daily["win_count"] / daily["trade_count"].replace(0, np.nan)
    daily["long_short_ratio"] = daily["long_trades"] / daily["short_trades"].replace(0, np.nan)
    daily["avg_volume_per_trader"] = daily["total_volume_usd"] / daily["unique_traders"].replace(0, np.nan)
    daily["is_profitable_day"] = (daily["total_pnl"] > 0).astype(int)
    daily["cumulative_pnl"] = daily["total_pnl"].cumsum()

    # Sharpe-like ratio (rolling 7-day)
    daily["pnl_7d_mean"] = daily["total_pnl"].rolling(7, min_periods=1).mean()
    daily["pnl_7d_std"] = daily["total_pnl"].rolling(7, min_periods=1).std()
    daily["sharpe_7d"] = daily["pnl_7d_mean"] / daily["pnl_7d_std"].replace(0, np.nan)

    print(f"  Daily records: {len(daily):,}")
    print(f"  Profitable days: {daily['is_profitable_day'].sum()} / {len(daily)}"
          f" ({daily['is_profitable_day'].mean()*100:.1f}%)")
    print(f"  Avg daily PnL: ${daily['total_pnl'].mean():,.2f}")
    print(f"  Total cumulative PnL: ${daily['total_pnl'].sum():,.2f}")

    return daily


# ═══════════════════════════════════════════════════════════════════════════════
#  TRADER PROFILING
# ═══════════════════════════════════════════════════════════════════════════════

def build_trader_profiles(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Build per-trader aggregate profiles for clustering."""
    print_subsection("Building Trader Profiles")

    closed = trades_df[trades_df["is_closed"] == 1]

    profiles = closed.groupby("account").agg(
        total_pnl=("closed_pnl", "sum"),
        total_net_pnl=("net_pnl", "sum"),
        total_volume=("size_usd", "sum"),
        trade_count=("closed_pnl", "count"),
        win_count=("is_win", "sum"),
        loss_count=("is_loss", "sum"),
        avg_trade_size=("size_usd", "mean"),
        avg_pnl=("closed_pnl", "mean"),
        pnl_std=("closed_pnl", "std"),
        unique_coins=("coin", "nunique"),
        active_days=("date", "nunique"),
        long_trades=("is_long", "sum"),
        short_trades=("is_short", "sum"),
    ).reset_index()

    profiles["win_rate"] = profiles["win_count"] / profiles["trade_count"].replace(0, np.nan)
    profiles["long_ratio"] = profiles["long_trades"] / profiles["trade_count"].replace(0, np.nan)
    profiles["trades_per_day"] = profiles["trade_count"] / profiles["active_days"].replace(0, np.nan)
    profiles["risk_reward"] = profiles["total_pnl"] / profiles["pnl_std"].replace(0, np.nan)

    # Volume tier
    profiles["volume_tier"] = pd.qcut(
        profiles["total_volume"],
        q=[0, 0.5, 0.9, 1.0],
        labels=["Retail", "Mid-Tier", "Whale"],
        duplicates="drop"
    )

    print(f"  Unique traders profiled: {len(profiles):,}")
    print(f"  Volume tier distribution:")
    for tier in ["Retail", "Mid-Tier", "Whale"]:
        count = (profiles["volume_tier"] == tier).sum()
        print(f"    {tier:>10}: {count:>5} ({count/len(profiles)*100:.1f}%)")

    return profiles


# ═══════════════════════════════════════════════════════════════════════════════
#  MERGE DATASETS
# ═══════════════════════════════════════════════════════════════════════════════

def merge_sentiment_and_trades(
    sentiment_df: pd.DataFrame,
    daily_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge daily trader stats with sentiment data on date."""
    print_subsection("Merging Datasets")

    merged = pd.merge(daily_df, sentiment_df, on="date", how="inner")

    print(f"  Merged rows: {len(merged):,}")
    print(f"  Date range: {merged['date'].min().date()} → {merged['date'].max().date()}")
    print(f"  Columns: {len(merged.columns)}")

    return merged


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN CLEANING PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_cleaning_pipeline() -> dict:
    """Execute the full data cleaning pipeline. Returns dict of DataFrames."""
    print_section("🚀 STARTING DATA CLEANING PIPELINE")

    # 1. Clean individual datasets
    sentiment_df = clean_sentiment_data()
    trades_df = clean_trader_data()

    # 2. Aggregate daily stats
    daily_df = aggregate_daily_trader_stats(trades_df)

    # 3. Build trader profiles
    trader_profiles = build_trader_profiles(trades_df)

    # 4. Merge datasets
    merged_df = merge_sentiment_and_trades(sentiment_df, daily_df)

    # 5. Save cleaned artifacts
    print_subsection("Saving Cleaned Data")
    sentiment_df.to_csv(CLEANED_DIR / "sentiment_cleaned.csv", index=False)
    trades_df.to_csv(CLEANED_DIR / "trades_cleaned.csv", index=False)
    daily_df.to_csv(CLEANED_DIR / "daily_stats.csv", index=False)
    trader_profiles.to_csv(CLEANED_DIR / "trader_profiles.csv", index=False)
    merged_df.to_csv(CLEANED_DIR / "merged_sentiment_trades.csv", index=False)
    print("  ✅ All cleaned datasets saved.")

    return {
        "sentiment": sentiment_df,
        "trades": trades_df,
        "daily": daily_df,
        "profiles": trader_profiles,
        "merged": merged_df,
    }
