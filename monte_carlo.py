import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import argparse
import os


# --- BLACK-SCHOLES FUNCTIONS ---

def bs_call_price(S, K, r, T_minus_t, sigma):
    if np.isscalar(T_minus_t) and T_minus_t <= 0:
        return np.maximum(S - K, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T_minus_t) / (sigma * np.sqrt(T_minus_t))
    d2 = d1 - sigma * np.sqrt(T_minus_t)
    return S * norm.cdf(d1) - K * np.exp(-r * T_minus_t) * norm.cdf(d2)

def bs_delta(S, K, r, T_minus_t, sigma):
    if np.isscalar(T_minus_t) and T_minus_t <= 0:
        return np.where(S > K, 1.0, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T_minus_t) / (sigma * np.sqrt(T_minus_t))
    return norm.cdf(d1)

def get_implied_vol(S, K, r, T_minus_t, market_price):
    low, high = 0.001, 5.0
    for _ in range(100):
        mid = (low + high) / 2
        price = bs_call_price(S, K, r, T_minus_t, mid)
        if price > market_price:
            high = mid
        else:
            low = mid
    return mid


# --- CORE SIMULATION ---

def run_simulation(file: str, tc_rate: float, r: float = 0.05, num_paths: int = 1000):
    """
    Run Monte Carlo delta hedging simulation.

    Args:
        file     : path to cleaned CSV with columns [T, S, K, V, F]
        tc_rate  : transaction cost rate (e.g. 0.001 for 0.1%)
        r        : risk-free rate (default 0.05)
        num_paths: number of simulated paths (default 1000)
    """

    # --- Output directory ---
    tc_label = f"TC_{tc_rate*100:.2f}pct".replace(".", "_")
    output_dir = os.path.join("monte_carlo", tc_label)
    os.makedirs(output_dir, exist_ok=True)

    # --- Load data ---
    df = pd.read_csv(file)
    df = df.sort_values("T", ascending=False).reset_index(drop=True)
    row0 = df.iloc[0]

    S0     = row0['S']
    K      = row0['K']
    T_days = row0['T']
    V0     = row0['V']
    T_years = T_days / 365.0

    sigma = get_implied_vol(S0, K, r, T_years, V0)

    print(f"Starting Spot (S0): {S0} | Strike: {K} | IV: {sigma:.4f}")
    print(f"Transaction Cost: {tc_rate*100}% | Output: {output_dir}/\n")

    frequencies = {'Daily': 1, 'Half-Daily': 2, 'Hourly': 6}
    errors_dict = {}
    results_rows = []

    for freq_name, steps_per_day in frequencies.items():

        total_steps = int(T_days * steps_per_day)
        dt          = T_years / total_steps

        # --- Simulate price paths ---
        Z = np.random.standard_normal((total_steps, num_paths))
        growth_factor = np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)

        S_paths    = np.zeros((total_steps + 1, num_paths))
        S_paths[0] = S0
        for t in range(1, total_steps + 1):
            S_paths[t] = S_paths[t-1] * growth_factor[t-1]

        # --- Delta hedge ---
        delta         = bs_delta(S0, K, r, T_years, sigma)
        stock_position = delta

        initial_trade_value = stock_position * S0
        cash_account = V0 - initial_trade_value - initial_trade_value * tc_rate

        for t in range(1, total_steps):
            time_left      = T_years - (t * dt)
            current_spots  = S_paths[t]

            cash_account   = cash_account * np.exp(r * dt)
            new_deltas     = bs_delta(current_spots, K, r, time_left, sigma)
            shares_to_trade = new_deltas - stock_position
            trade_value    = np.abs(shares_to_trade) * current_spots

            cash_account  -= shares_to_trade * current_spots
            cash_account  -= trade_value * tc_rate
            stock_position = new_deltas

        # --- Settlement ---
        cash_account   = cash_account * np.exp(r * dt)
        final_spots    = S_paths[-1]
        liquidation_val = stock_position * final_spots

        cash_account  += liquidation_val
        cash_account  -= liquidation_val * tc_rate

        option_payoff  = np.maximum(final_spots - K, 0)
        terminal_error = cash_account - option_payoff
        errors_dict[freq_name] = terminal_error

        # --- VaR and ES ---
        var_95 = np.percentile(terminal_error, 5)
        var_99 = np.percentile(terminal_error, 1)
        es_95  = terminal_error[terminal_error <= var_95].mean()
        es_99  = terminal_error[terminal_error <= var_99].mean()

        results_rows.append({
            'Frequency' : freq_name,
            'Mean Error': terminal_error.mean(),
            'Std Error' : terminal_error.std(),
            'VaR 95%'   : var_95,
            'VaR 99%'   : var_99,
            'ES 95%'    : es_95,
            'ES 99%'    : es_99,
        })

        print(f"--- {freq_name} ---")
        print(f"  95% VaR: {var_95:.2f} | 99% VaR: {var_99:.2f}")
        print(f"  95% ES : {es_95:.2f} | 99% ES : {es_99:.2f}\n")

    # --- Unhedged comparison ---
    final_spots_unhedged = S_paths[-1]   # reuse last path set
    unhedged_errors      = -np.maximum(final_spots_unhedged - K, 0) + V0

    var_95_uh = np.percentile(unhedged_errors, 5)
    var_99_uh = np.percentile(unhedged_errors, 1)
    es_95_uh  = unhedged_errors[unhedged_errors <= var_95_uh].mean()
    es_99_uh  = unhedged_errors[unhedged_errors <= var_99_uh].mean()

    results_rows.append({
        'Frequency' : 'Unhedged',
        'Mean Error': unhedged_errors.mean(),
        'Std Error' : unhedged_errors.std(),
        'VaR 95%'   : var_95_uh,
        'VaR 99%'   : var_99_uh,
        'ES 95%'    : es_95_uh,
        'ES 99%'    : es_99_uh,
    })

    print(f"--- Unhedged ---")
    print(f"  95% VaR: {var_95_uh:.2f} | 99% VaR: {var_99_uh:.2f}")
    print(f"  95% ES : {es_95_uh:.2f} | 99% ES : {es_99_uh:.2f}\n")

    # --- Save results CSV ---
    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(os.path.join(output_dir, 'var_es_results.csv'), index=False)

    # --- Plot 1: Error distributions by frequency ---
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = {'Daily': 'blue', 'Half-Daily': 'orange', 'Hourly': 'green'}
    for freq_name, errors in errors_dict.items():
        ax.hist(errors, bins=50, alpha=0.5, label=freq_name,
                color=colors[freq_name], density=True)
    ax.set_title(f'Terminal Hedging Error Distribution (TC = {tc_rate*100}%)')
    ax.set_xlabel('Terminal Hedging Error')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, 'error_distribution.png'), dpi=150)
    plt.close()

    # --- Plot 2: Hedged vs Unhedged comparison ---
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(errors_dict['Daily'], bins=50, alpha=0.5,
            label='Hedged (Daily)', color='blue', density=True)
    ax.hist(unhedged_errors, bins=50, alpha=0.5,
            label='Unhedged', color='red', density=True)
    ax.axvline(var_95, color='blue', linestyle='--', label=f'Hedged VaR 95%: {var_95:.1f}')
    ax.axvline(var_95_uh, color='red',  linestyle='--', label=f'Unhedged VaR 95%: {var_95_uh:.1f}')
    ax.set_title('Hedged vs Unhedged Terminal Error Distribution')
    ax.set_xlabel('Terminal Error')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hedged_vs_unhedged.png'), dpi=150)
    plt.close()

    print(f"All results saved to: {output_dir}/")
    return errors_dict, results_df


# --- ENTRY POINT ---

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Monte Carlo delta hedging simulation with transaction costs"
    )
    parser.add_argument("file",    type=str,   help="Path to cleaned CSV file")
    parser.add_argument("tc_rate", type=float, help="Transaction cost rate (e.g. 0.001 for 0.1%%)")
    parser.add_argument("--r",         type=float, default=0.05,   help="Risk-free rate (default 0.05)")
    parser.add_argument("--num_paths", type=int,   default=1000,   help="Number of simulated paths (default 1000)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    run_simulation(
        file      = args.file,
        tc_rate   = args.tc_rate,
        r         = args.r,
        num_paths = args.num_paths
    )