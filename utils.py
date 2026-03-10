import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from volatility import *
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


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
    df["Option Calc"] = df["Option Calc"].round(2)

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
        linewidth=2,
        label="Actual"
    )
    mask = df["Option Calc"].notna()
    plt.plot(
        df[mask]["T"],
        df[mask]["Option Calc"],
        marker="o",
        linewidth=2,
        label="Calculated"
    )
    plt.legend()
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


def analyse_hedge_error(log_df: pd.DataFrame, K: float, savefolder: str, lot_size: int):

    os.makedirs(savefolder, exist_ok=True)

    df = log_df.copy()

    # remove T = 0 rows
    df = df[df["T"] > 0].reset_index(drop=True)

    gamma_term = []
    theta_term = []
    vega_term = []
    daily_error = []

    for i in range(len(df)-1):

        row_i = df.iloc[i]
        row_next = df.iloc[i+1]

        T_i = row_i["T"]
        S_i = row_i["Spot"]
        S_next = row_next["Spot"]

        IV_i = row_i["IV"]
        IV_next = row_next["IV"]

        dt = abs(T_i - row_next["T"]) / 365

        # Greeks
        gamma = black_scholes_gamma(S_i, K, 0, T_i/365, IV_i)
        theta = black_scholes_theta(S_i, K, 0, T_i/365, IV_i)
        vega  = black_scholes_vega(S_i, K, 0, T_i/365, IV_i)

        gamma_component = 0.5 * gamma * (S_next - S_i)**2
        theta_component = theta * dt
        vega_component  = vega * (IV_next - IV_i)

        gamma_term.append(gamma_component)
        theta_term.append(theta_component)
        vega_term.append(vega_component)

        error = (
            row_next["Cumulative Hedge Error"]
            - row_i["Cumulative Hedge Error"]
        )

        daily_error.append(error)

    results = pd.DataFrame({
        "Daily Error": daily_error,
        "Gamma Term": gamma_term,
        "Theta Term": theta_term,
        "Vega Term": vega_term
    })

    # ==============================
    # LINEAR REGRESSION
    # ==============================

    X = results[["Gamma Term", "Theta Term", "Vega Term"]]
    y = results["Daily Error"]/lot_size

    model = LinearRegression(fit_intercept=True)
    model.fit(X, y)

    y_pred = model.predict(X)

    mse = mean_squared_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    gamma_coef, theta_coef, vega_coef = model.coef_

    print("\nLinear Regression Results")
    print("--------------------------")
    print(f"MSE : {mse:.4f}")
    print(f"R²  : {r2:.4f}")
    print(f"Gamma coef : {gamma_coef:.4f}")
    print(f"Theta coef : {theta_coef:.4f}")
    print(f"Vega coef  : {vega_coef:.4f}")

    # ==============================
    # INDIVIDUAL CORRELATION PLOTS
    # ==============================

    corr_gamma = results["Daily Error"].corr(results["Gamma Term"])
    corr_theta = results["Daily Error"].corr(results["Theta Term"])
    corr_vega  = results["Daily Error"].corr(results["Vega Term"])

    # Gamma plot
    plt.figure(figsize=(7,6))
    plt.scatter(results["Gamma Term"], results["Daily Error"],
                label=f"Correlation : {corr_gamma:.2f}")
    plt.xlabel("Gamma Component", fontsize=14)
    plt.ylabel("Daily Hedge Error", fontsize=14)
    plt.title("Daily Hedge Error vs Gamma Term", fontsize=16)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{savefolder}/gamma_vs_error.png", dpi=300)
    plt.close()

    # Theta plot
    plt.figure(figsize=(7,6))
    plt.scatter(results["Theta Term"], results["Daily Error"],
                label=f"Correlation : {corr_theta:.2f}")
    plt.xlabel("Theta Component", fontsize=14)
    plt.ylabel("Daily Hedge Error", fontsize=14)
    plt.title("Daily Hedge Error vs Theta Term", fontsize=16)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{savefolder}/theta_vs_error.png", dpi=300)
    plt.close()

    # Vega plot
    plt.figure(figsize=(7,6))
    plt.scatter(results["Vega Term"], results["Daily Error"],
                label=f"Correlation : {corr_vega:.2f}")
    plt.xlabel("Vega Component", fontsize=14)
    plt.ylabel("Daily Hedge Error", fontsize=14)
    plt.title("Daily Hedge Error vs Vega Term", fontsize=16)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{savefolder}/vega_vs_error.png", dpi=300)
    plt.close()

    # ==============================
    # PREDICTED VS TRUE PLOT
    # ==============================

    plt.figure(figsize=(7,6))

    plt.scatter(y, y_pred)

    min_val = min(y.min(), y_pred.min())
    max_val = max(y.max(), y_pred.max())

    plt.plot([min_val, max_val], [min_val, max_val], 'k--')

    plt.xlabel("True Daily Hedge Error", fontsize=14)
    plt.ylabel("Predicted Error", fontsize=14)

    plt.title("Regression Fit: Predicted vs True Error", fontsize=16)

    legend_text = (
        f"MSE = {mse:.4f}\n"
        f"R² = {r2:.4f}\n"
        f"Gamma coef = {gamma_coef:.3f}\n"
        f"Theta coef = {theta_coef:.3f}\n"
        f"Vega coef = {vega_coef:.3f}"
    )

    plt.legend([], [], title=legend_text, fontsize=14)
    # plt.legend([legend_text], )

    plt.grid(True)

    plt.tight_layout()
    plt.savefig(f"{savefolder}/regression_fit.png", dpi=300)
    plt.close()

    return results, model