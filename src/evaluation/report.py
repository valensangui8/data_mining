from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_model_comparison(df_metrics: pd.DataFrame):
    pivot = df_metrics.pivot_table(index="model", values=["mae", "rmse"], aggfunc="mean")
    ax = pivot.sort_values("mae").plot(kind="bar", subplots=True, layout=(1, 2), figsize=(10, 4), legend=False)
    plt.tight_layout()
    fig = plt.gcf()
    return fig, ax


def plot_downsampling(df_ds: pd.DataFrame):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for metric_i, metric in enumerate(["mae", "rmse"]):
        for model, grp in df_ds.groupby("model"):
            ax[metric_i].plot(grp["freq_hz"], grp[metric], marker="o", label=model)
        ax[metric_i].set_xlabel("freq [Hz]")
        ax[metric_i].set_ylabel(metric)
        ax[metric_i].invert_xaxis()
        ax[metric_i].grid(True)
    ax[0].legend()
    plt.tight_layout()
    return fig, ax

