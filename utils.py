import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plotter(log_df: pd.DataFrame, save_folder: str, lot_size: int, n_lots: int):
    """
    Generate hedging analysis plots.

    Args:
        log_df : dataframe produced by backtest
        save_folder : folder where plots will be saved
    """

    os.makedirs(save_folder, exist_ok=True)

    df = log_df.copy()

    # Ensure proper ordering
    df = df.sort_values("T", ascending=False).reset_index(drop=True)

    # Formatting
    df["IV"] = df["IV"].round(3)
    df["Liability"] = df["Liability"].round(2)
    df["Cumulative Hedge Error"] = df["Cumulative Hedge Error"].round(2)
    df["Spot"] = df["Spot"].round(2)

    # -------- DAILY HEDGE ERROR --------
    daily_error = np.zeros(len(df))

    for i in range(1, len(df)):
        daily_error[i] = (
            df.loc[i, "Cumulative Hedge Error"]
            - df.loc[i-1, "Cumulative Hedge Error"]
        )

    df["Daily Hedge Error"] = np.round(daily_error, 2)

    # =========================================================
    # Plot 1 : Option Price vs Time to Expiry
    # =========================================================
    plt.figure(figsize=(8,6))

    plt.plot(
        df["T"],
        df["Liability"]/(n_lots*lot_size),
        marker="o",
        linewidth=2
    )
    
    plt.gca().invert_xaxis()

    plt.xlabel("Time to Expiry (Days)", fontsize=16)
    plt.ylabel("Option Price", fontsize=16)
    plt.title("Option Price vs Time to Expiry", fontsize=18)

    plt.grid(True, alpha=0.3)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    plt.tight_layout()

    plt.savefig(os.path.join(save_folder, "option_price_vs_T.png"))
    plt.close()

    # =========================================================
    # Plot 2 : Implied Volatility vs Time to Expiry
    # =========================================================
    iv_df = df[df["T"] > 0]

    plt.figure(figsize=(8,6))

    plt.plot(
        iv_df["T"],
        iv_df["IV"],
        marker="o",
        linewidth=2
    )
    plt.gca().invert_xaxis()

    plt.xlabel("Time to Expiry (Days)", fontsize=16)
    plt.ylabel("Implied Volatility", fontsize=16)
    plt.title("Implied Volatility vs Time to Expiry", fontsize=18)

    plt.grid(True, alpha=0.3)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    plt.tight_layout()

    plt.savefig(os.path.join(save_folder, "iv_vs_T.png"))
    plt.close()

    # =========================================================
    # Plot 3 : Daily Hedging Error
    # =========================================================
    plt.figure(figsize=(8,6))

    plt.bar(
        df["T"],
        df["Daily Hedge Error"]
    )
    plt.gca().invert_xaxis()

    plt.xlabel("Time to Expiry (Days)", fontsize=16)
    plt.ylabel("Daily Hedge Error", fontsize=16)
    plt.title("Daily Hedging Error", fontsize=18)

    plt.grid(True, axis="y", alpha=0.3)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    plt.tight_layout()

    plt.savefig(os.path.join(save_folder, "daily_hedge_error.png"))
    plt.close()

    # =========================================================
    # Plot 4 : Cumulative Hedging Error
    # =========================================================
    plt.figure(figsize=(8,6))

    plt.plot(
        df["T"],
        df["Cumulative Hedge Error"],
        marker="o",
        linewidth=2
    )
    plt.gca().invert_xaxis()

    plt.xlabel("Time to Expiry (Days)", fontsize=16)
    plt.ylabel("Cumulative Hedging Error", fontsize=16)
    plt.title("Cumulative Hedging Error", fontsize=18)

    plt.grid(True, alpha=0.3)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    plt.tight_layout()

    plt.savefig(os.path.join(save_folder, "cumulative_hedge_error.png"))
    plt.close()