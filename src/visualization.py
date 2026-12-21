"""Matplotlib & Seaborn visualization style configuration."""

import matplotlib.pyplot as plt


def configure_plots():
    """Konfigurasi visualisasi default konsisten untuk seluruh notebook."""
    if "seaborn-v0_8-whitegrid" in plt.style.available:
        plt.style.use("seaborn-v0_8-whitegrid")
    else:
        plt.style.use("default")
    plt.rcParams["figure.figsize"] = (8, 5)
    plt.rcParams["figure.dpi"] = 100
