import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


def analyse_funding_rate(file: str, r: float):
    """
    Analyse implied funding rate (r - q) from spot-futures parity.

    Args:
        file : path to cleaned CSV with columns [Date, T, S, F, V]
        r    : risk-free rate (annualised, e.g. 0.065)
    """

    # --- Setup output folder ---
    base_name = os.path.splitext(os.path.basename(file))[0]
    output_dir = os.path.join("transactions", base_name)
    os.makedirs(output_dir, exist_ok=True)

    # --- Load and clean ---
    df = pd.read_csv(file)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df[df['T'] > 0].copy()
    df = df.sort_values("T", ascending=False).reset_index(drop=True)
    

    # --- Core logic ---
    df['tau']       = df['T'] / 365.0
    df['r_minus_q'] = (1 / df['tau']) * np.log(df['F'] / df['S'])
    df['implied_q'] = r - df['r_minus_q']

    date_strings = df['Date'].dt.strftime('%Y-%m-%d')

    # --- Plot 1: Full timeline ---
    plt.figure(figsize=(10, 5))
    plt.plot(date_strings, df['r_minus_q'], marker='o', linestyle='-', color='b')
    plt.title('Evolution of Implied Funding Rate (r - q) Over Time')
    plt.xlabel('Date')
    plt.ylabel('Implied (r - q)')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'implied_funding_rate_full.png'), dpi=150)
    plt.close()

    # --- Plot 2: Excluding erratic final point ---
    df_filtered      = df.iloc[:-1].copy()
    date_strings_filt = df_filtered['Date'].dt.strftime('%Y-%m-%d')

    plt.figure(figsize=(10, 5))
    plt.plot(date_strings_filt, df_filtered['r_minus_q'], marker='o', linestyle='-', color='g')
    plt.title('Evolution of Implied Funding Rate (r - q) — Excluding Final Day')
    plt.xlabel('Date')
    plt.ylabel('Implied (r - q)')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'implied_funding_rate_filtered.png'), dpi=150)
    plt.close()

    # --- Save results ---
    results_path = os.path.join(output_dir, 'funding_rate_results.csv')
    df.to_csv(results_path, index=False)

    print(f"Saved results to: {output_dir}/")
    print(f"  - funding_rate_results.csv")
    print(f"  - implied_funding_rate_full.png")
    print(f"  - implied_funding_rate_filtered.png")

    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Analyse implied funding rate from spot-futures parity")
    parser.add_argument("file", type=str, help="Path to cleaned CSV file")
    parser.add_argument("r",    type=float, help="Risk-free rate (e.g. 0.065)")
    args = parser.parse_args()

    analyse_funding_rate(args.file, args.r)