"""
ml_models.py — Phase 3: AI/ML Models.

Implements:
  1. K-Means Clustering of trader profiles
  2. XGBoost Classifier — predicting profitable days
  3. Random Forest Regressor — predicting daily PnL
  4. Isolation Forest — anomaly detection
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report,
)
from xgboost import XGBClassifier

from src.utils import MODELS_DIR, print_section, print_subsection


# ═══════════════════════════════════════════════════════════════════════════════
#  1. K-MEANS CLUSTERING — TRADER ARCHETYPES
# ═══════════════════════════════════════════════════════════════════════════════

def cluster_traders(profiles_df: pd.DataFrame, n_clusters: int = 4) -> dict:
    """Cluster traders using K-Means on behavioral features."""
    print_subsection("1. K-Means Trader Clustering")

    # Select features for clustering
    feature_cols = [
        "total_pnl", "total_volume", "trade_count", "win_rate",
        "avg_trade_size", "long_ratio", "trades_per_day", "unique_coins",
    ]
    available = [c for c in feature_cols if c in profiles_df.columns]
    X = profiles_df[available].copy()

    # Handle missing values
    X = X.fillna(X.median())

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Elbow method — compute inertias for k=2..8
    inertias = []
    k_range = range(2, 9)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    # Fit final model
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    profiles_df = profiles_df.copy()
    profiles_df["cluster"] = labels

    # PCA for visualization (2D)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    profiles_df["pca_1"] = X_pca[:, 0]
    profiles_df["pca_2"] = X_pca[:, 1]
    pca_variance = pca.explained_variance_ratio_

    # t-SNE for visualization (2D)
    n_samples = X_scaled.shape[0]
    perplexity = min(30, max(5, n_samples // 5))
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    X_tsne = tsne.fit_transform(X_scaled)
    profiles_df["tsne_1"] = X_tsne[:, 0]
    profiles_df["tsne_2"] = X_tsne[:, 1]

    # Cluster summary
    print(f"\n  Clusters: {n_clusters}")
    print(f"  PCA explained variance: {pca_variance[0]:.1%}, {pca_variance[1]:.1%}")
    print(f"  Cluster sizes: {dict(pd.Series(labels).value_counts().sort_index())}")

    cluster_summary = profiles_df.groupby("cluster")[available].mean()
    print("\n  Cluster Centroids (mean values):")
    print(cluster_summary.round(2).to_string())

    # Name clusters based on characteristics — rank by distinguishing traits
    cluster_names = {}
    archetype_pool = [
        "Profitable Strategists",
        "High-Volume Whales",
        "Aggressive Bulls",
        "Balanced Traders",
        "Loss Chasers",
        "Cautious Hedgers",
        "Hyperactive Scalpers",
        "Momentum Riders",
    ]
    used_names = set()
    vol_q75 = profiles_df["total_volume"].quantile(0.75)
    vol_median = profiles_df["total_volume"].median()
    pnl_median = profiles_df["total_pnl"].median()
    tc_q75 = profiles_df["trade_count"].quantile(0.75)

    for c in range(n_clusters):
        subset = profiles_df[profiles_df["cluster"] == c]
        avg_pnl = subset["total_pnl"].mean()
        avg_wr = subset["win_rate"].mean()
        avg_vol = subset["total_volume"].mean()
        avg_tc = subset["trade_count"].mean()
        avg_lr = subset["long_ratio"].mean() if "long_ratio" in subset.columns else 0.5

        # Assign based on most distinguishing feature, avoiding duplicates
        if avg_vol > vol_q75 and "High-Volume Whales" not in used_names:
            name = "High-Volume Whales"
        elif avg_tc > tc_q75 and "Hyperactive Scalpers" not in used_names:
            name = "Hyperactive Scalpers"
        elif avg_lr > 0.6 and "Aggressive Bulls" not in used_names:
            name = "Aggressive Bulls"
        elif avg_wr < 0.5 and "Loss Chasers" not in used_names:
            name = "Loss Chasers"
        elif avg_pnl > pnl_median and avg_wr > 0.5 and "Profitable Strategists" not in used_names:
            name = "Profitable Strategists"
        elif avg_lr < 0.35 and "Cautious Hedgers" not in used_names:
            name = "Cautious Hedgers"
        else:
            # Pick first unused
            name = "Balanced Traders"
            for candidate in archetype_pool:
                if candidate not in used_names:
                    name = candidate
                    break
        used_names.add(name)
        cluster_names[c] = name
        print(f"  Cluster {c}: {name}")

    profiles_df["cluster_name"] = profiles_df["cluster"].map(cluster_names)

    # Save model
    with open(MODELS_DIR / "kmeans_model.pkl", "wb") as f:
        pickle.dump({"model": kmeans, "scaler": scaler, "features": available}, f)
    print("  ✅ K-Means model saved.")

    return {
        "profiles": profiles_df,
        "kmeans": kmeans,
        "scaler": scaler,
        "pca": pca,
        "pca_variance": pca_variance,
        "inertias": list(zip(k_range, inertias)),
        "cluster_names": cluster_names,
        "cluster_summary": cluster_summary,
        "features": available,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  2. XGBOOST CLASSIFIER — PREDICTING PROFITABLE DAYS
# ═══════════════════════════════════════════════════════════════════════════════

def train_xgboost_classifier(merged_df: pd.DataFrame) -> dict:
    """Train XGBoost to predict if a trading day will be profitable."""
    print_subsection("2. XGBoost Classifier — Profitable Day Prediction")

    # Feature selection
    feature_cols = [
        "value", "sentiment_7d_ma", "sentiment_14d_ma", "sentiment_delta",
        "sentiment_volatility", "is_extreme",
        "total_volume_usd", "trade_count", "avg_trade_size",
        "long_short_ratio", "unique_traders",
    ]
    target_col = "is_profitable_day"

    available = [c for c in feature_cols if c in merged_df.columns]
    df = merged_df[available + [target_col, "date"]].dropna().sort_values("date")

    X = df[available]
    y = df[target_col]

    # Add lagged features
    for lag in [1, 3, 7]:
        if "value" in df.columns:
            X = X.copy()
            X[f"sentiment_lag_{lag}"] = df["value"].shift(lag)

    X = X.dropna()
    y = y.loc[X.index]

    # Chronological train/test split (80/20)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"  Features: {list(X.columns)}")
    print(f"  Train size: {len(X_train)}, Test size: {len(X_test)}")
    print(f"  Train positive rate: {y_train.mean():.1%}")
    print(f"  Test positive rate:  {y_test.mean():.1%}")

    # Train XGBoost
    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
        use_label_encoder=False,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_test, y_prob)
    except ValueError:
        auc = 0.5

    print(f"\n  Classification Results:")
    print(f"    Accuracy:  {acc:.4f}")
    print(f"    Precision: {prec:.4f}")
    print(f"    Recall:    {rec:.4f}")
    print(f"    F1 Score:  {f1:.4f}")
    print(f"    AUC-ROC:   {auc:.4f}")

    # Feature importance
    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print(f"\n  Top Features:")
    for _, row in importance.head(10).iterrows():
        bar = "█" * int(row["importance"] * 50)
        print(f"    {row['feature']:>25}: {row['importance']:.4f} {bar}")

    # ROC curve data
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Manual Time-Series Cross-Validation (avoids sklearn/xgboost tag compat issues)
    tscv = TimeSeriesSplit(n_splits=3)
    cv_scores = []
    for train_idx, val_idx in tscv.split(X):
        X_cv_train, X_cv_val = X.iloc[train_idx], X.iloc[val_idx]
        y_cv_train, y_cv_val = y.iloc[train_idx], y.iloc[val_idx]
        cv_model = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
            eval_metric="logloss", use_label_encoder=False,
        )
        cv_model.fit(X_cv_train, y_cv_train, verbose=False)
        y_cv_pred = cv_model.predict(X_cv_val)
        cv_scores.append(f1_score(y_cv_val, y_cv_pred, zero_division=0))
    cv_scores = np.array(cv_scores)
    print(f"\n  Time-Series CV F1 scores: {cv_scores.round(4)}")
    print(f"  Mean CV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Save model
    with open(MODELS_DIR / "xgboost_classifier.pkl", "wb") as f:
        pickle.dump(model, f)
    print("  ✅ XGBoost model saved.")

    return {
        "model": model,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "y_pred": y_pred, "y_prob": y_prob,
        "accuracy": acc, "precision": prec, "recall": rec,
        "f1": f1, "auc": auc,
        "importance": importance,
        "fpr": fpr, "tpr": tpr,
        "confusion_matrix": cm,
        "cv_scores": cv_scores,
        "features": list(X.columns),
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  3. RANDOM FOREST REGRESSOR — PREDICTING DAILY PnL
# ═══════════════════════════════════════════════════════════════════════════════

def train_rf_regressor(merged_df: pd.DataFrame) -> dict:
    """Train Random Forest to predict daily aggregate PnL."""
    print_subsection("3. Random Forest Regressor — Daily PnL Prediction")

    feature_cols = [
        "value", "sentiment_7d_ma", "sentiment_14d_ma", "sentiment_delta",
        "sentiment_volatility", "is_extreme",
        "total_volume_usd", "trade_count", "avg_trade_size",
        "long_short_ratio", "unique_traders",
    ]
    target_col = "total_pnl"

    available = [c for c in feature_cols if c in merged_df.columns]
    df = merged_df[available + [target_col, "date"]].dropna().sort_values("date")

    X = df[available]
    y = df[target_col]

    # Add lagged features
    for lag in [1, 3, 7]:
        if "value" in df.columns:
            X = X.copy()
            X[f"sentiment_lag_{lag}"] = df["value"].shift(lag)

    X = X.dropna()
    y = y.loc[X.index]

    # Chronological split
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"  Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Train
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"\n  Regression Results:")
    print(f"    R² Score: {r2:.4f}")
    print(f"    MAE:      ${mae:,.2f}")
    print(f"    RMSE:     ${rmse:,.2f}")

    # Feature importance
    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print(f"\n  Top Features:")
    for _, row in importance.head(10).iterrows():
        bar = "█" * int(row["importance"] * 50)
        print(f"    {row['feature']:>25}: {row['importance']:.4f} {bar}")

    # Manual Time-Series Cross-Validation
    tscv = TimeSeriesSplit(n_splits=3)
    cv_scores = []
    for train_idx, val_idx in tscv.split(X):
        X_cv_train, X_cv_val = X.iloc[train_idx], X.iloc[val_idx]
        y_cv_train, y_cv_val = y.iloc[train_idx], y.iloc[val_idx]
        cv_model = RandomForestRegressor(
            n_estimators=200, max_depth=6, min_samples_split=5,
            random_state=42, n_jobs=-1,
        )
        cv_model.fit(X_cv_train, y_cv_train)
        y_cv_pred = cv_model.predict(X_cv_val)
        cv_scores.append(r2_score(y_cv_val, y_cv_pred))
    cv_scores = np.array(cv_scores)
    print(f"\n  Time-Series CV R² scores: {cv_scores.round(4)}")
    print(f"  Mean CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Save
    with open(MODELS_DIR / "rf_regressor.pkl", "wb") as f:
        pickle.dump(model, f)
    print("  ✅ Random Forest model saved.")

    return {
        "model": model,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "y_pred": y_pred,
        "r2": r2, "mae": mae, "rmse": rmse,
        "importance": importance,
        "cv_scores": cv_scores,
        "features": list(X.columns),
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  4. ISOLATION FOREST — ANOMALY DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def detect_anomalies(merged_df: pd.DataFrame) -> dict:
    """Use Isolation Forest to detect anomalous trading days."""
    print_subsection("4. Isolation Forest — Anomaly Detection")

    feature_cols = [
        "value", "total_pnl", "total_volume_usd", "trade_count",
        "win_rate", "long_short_ratio", "sentiment_delta",
    ]
    available = [c for c in feature_cols if c in merged_df.columns]
    df = merged_df[available + ["date"]].dropna()

    X = df[available]

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit Isolation Forest
    iso_forest = IsolationForest(
        n_estimators=200,
        contamination=0.1,  # expect ~10% anomalies
        random_state=42,
    )
    anomaly_labels = iso_forest.fit_predict(X_scaled)
    anomaly_scores = iso_forest.decision_function(X_scaled)

    df = df.copy()
    df["anomaly"] = (anomaly_labels == -1).astype(int)
    df["anomaly_score"] = anomaly_scores

    n_anomalies = df["anomaly"].sum()
    print(f"  Total days analyzed: {len(df)}")
    print(f"  Anomalies detected: {n_anomalies} ({n_anomalies/len(df)*100:.1f}%)")

    # Show most anomalous days
    anomalous = df[df["anomaly"] == 1].sort_values("anomaly_score")
    if len(anomalous) > 0:
        print(f"\n  Top 10 Most Anomalous Days:")
        for _, row in anomalous.head(10).iterrows():
            print(f"    {row['date'].date()} | "
                  f"Sentiment: {row.get('value', 'N/A'):>3.0f} | "
                  f"PnL: ${row.get('total_pnl', 0):>12,.2f} | "
                  f"Score: {row['anomaly_score']:.4f}")

    # Merge anomaly results back
    merged_with_anomalies = merged_df.merge(
        df[["date", "anomaly", "anomaly_score"]],
        on="date", how="left"
    )
    merged_with_anomalies["anomaly"] = merged_with_anomalies["anomaly"].fillna(0).astype(int)

    # Save model
    with open(MODELS_DIR / "isolation_forest.pkl", "wb") as f:
        pickle.dump({"model": iso_forest, "scaler": scaler, "features": available}, f)
    print("  ✅ Isolation Forest model saved.")

    return {
        "model": iso_forest,
        "anomaly_df": df,
        "merged_with_anomalies": merged_with_anomalies,
        "n_anomalies": n_anomalies,
        "anomalous_days": anomalous,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  MASTER ML PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_ml_pipeline(data: dict) -> dict:
    """Execute all ML models. Returns dict of model results."""
    print_section("🤖 RUNNING AI/ML MODELS")

    merged_df = data["merged"]
    profiles_df = data["profiles"]

    results = {}

    # 1. Clustering
    results["clustering"] = cluster_traders(profiles_df)

    # 2. XGBoost classifier
    results["xgboost"] = train_xgboost_classifier(merged_df)

    # 3. Random Forest regressor
    results["random_forest"] = train_rf_regressor(merged_df)

    # 4. Anomaly detection
    results["anomaly"] = detect_anomalies(merged_df)

    print(f"\n  ✅ All ML models trained and saved to {MODELS_DIR}")
    return results
