"""
utils.py — Shared helpers, paths, constants, and style configuration.
"""

import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")
matplotlib.use("Agg")  # Non-interactive backend for saving plots

# ─── Project Paths ───────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CLEANED_DIR = OUTPUT_DIR / "cleaned"
PLOTS_DIR = OUTPUT_DIR / "plots"
MODELS_DIR = OUTPUT_DIR / "models"

# Create output directories
for d in [CLEANED_DIR, PLOTS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Raw Data Paths ──────────────────────────────────────────────────────────

SENTIMENT_CSV = DATA_DIR / "fear_greed_index.csv"
TRADES_CSV = DATA_DIR / "historical_data.csv"

# ─── Sentiment Classification Labels ─────────────────────────────────────────

SENTIMENT_LABELS_ORDERED = [
    "Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"
]

SENTIMENT_REGIME_MAP = {
    "Extreme Fear": "Fear",
    "Fear": "Fear",
    "Neutral": "Neutral",
    "Greed": "Greed",
    "Extreme Greed": "Greed",
}

# ─── Color Palettes ──────────────────────────────────────────────────────────

# Sentiment colors (Red → Orange → Gray → Green → Dark Green)
SENTIMENT_COLORS = {
    "Extreme Fear": "#D32F2F",
    "Fear":         "#FF7043",
    "Neutral":      "#78909C",
    "Greed":        "#66BB6A",
    "Extreme Greed":"#2E7D32",
}

REGIME_COLORS = {
    "Fear":    "#E53935",
    "Neutral": "#78909C",
    "Greed":   "#43A047",
}

# General palette
PALETTE_MAIN = ["#6C5CE7", "#00B894", "#E17055", "#0984E3", "#FDCB6E", "#E84393"]

# ─── Plot Style Configuration ────────────────────────────────────────────────

def setup_plot_style():
    """Apply a premium dark-themed plot style for all visualizations."""
    plt.style.use("dark_background")
    plt.rcParams.update({
        "figure.facecolor":   "#0D1117",
        "axes.facecolor":     "#161B22",
        "axes.edgecolor":     "#30363D",
        "axes.labelcolor":    "#C9D1D9",
        "axes.titlesize":     16,
        "axes.labelsize":     13,
        "xtick.color":        "#8B949E",
        "ytick.color":        "#8B949E",
        "xtick.labelsize":    11,
        "ytick.labelsize":    11,
        "text.color":         "#C9D1D9",
        "legend.fontsize":    11,
        "legend.facecolor":   "#161B22",
        "legend.edgecolor":   "#30363D",
        "figure.titlesize":   20,
        "figure.titleweight": "bold",
        "figure.dpi":         150,
        "savefig.dpi":        200,
        "savefig.bbox":       "tight",
        "savefig.facecolor":  "#0D1117",
        "font.family":        "sans-serif",
        "grid.color":         "#21262D",
        "grid.alpha":         0.5,
    })

setup_plot_style()

# ─── Helper Functions ─────────────────────────────────────────────────────────

def save_plot(fig, filename: str, tight=True):
    """Save a matplotlib figure to the plots output directory."""
    filepath = PLOTS_DIR / filename
    if tight:
        fig.savefig(filepath, bbox_inches="tight", facecolor=fig.get_facecolor())
    else:
        fig.savefig(filepath, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✅ Saved: {filepath.name}")
    return filepath


def print_section(title: str):
    """Print a formatted section header."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def print_subsection(title: str):
    """Print a formatted subsection header."""
    print(f"\n  ── {title} {'─'*(50 - len(title))}")
