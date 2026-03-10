import pandas as pd
import os
import math
from datetime import datetime
from delta_hedge_engine import *
import argparse
import json
from utils import *


def backtest(file_path: str, r: float, lot_size: int, n_lots: int = 1, ignore_compounding: bool = False):
    """Run a delta hedging backtest using preprocessed data.

    Args:
        file_path : csv file containing columns T,S,V,K
        r : risk free interest rate (continuous)
        lot_size : option lot size
        n_lots : number of lots traded
    """

    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"{file_path} does not exist")

    df = pd.read_csv(file_path)

    # remove column spaces
    df.columns = df.columns.str.strip()

    required_cols = ["T", "S", "V", "K"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column {col}")

    # sort T descending
    df = df.sort_values("T", ascending=False).reset_index(drop=True)

    logs = []

    # ---------- INITIAL SETUP ----------
    row0 = df.iloc[0]

    T_prev = row0["T"]
    S = row0["S"]
    V = row0["V"]
    K = row0["K"]

    iv, cash, position, hedge_error, option_val_calc = setup(
        K=K,
        r=r,
        spot_S=S,
        option_price=V,
        T=T_prev/365,
        lot_size=lot_size,
        n_lots=n_lots,
        verbose=True
    )

    _, delta = find_IV_delta(T_prev/365, K, r, S, V, method="closedform", verbose=False)

    portfolio = cash + position*S
    liability = V * lot_size * n_lots

    logs.append([
        T_prev, S, iv, delta, position,
        portfolio, liability, hedge_error, option_val_calc
    ])

    # ---------- DELTA HEDGE LOOP ----------
    for i in range(1, len(df)):

        row = df.iloc[i]

        T = row["T"]
        S = row["S"]
        V = row["V"]

        diff_T = T_prev - T

        # apply continuous interest
        if ignore_compounding:
            cash = cash * math.exp(r * diff_T / 365)

        if T > 0:

            iv, cash, position, hedge_error, option_val_calc = delta_hedge(
                K=K,
                r=r,
                spot_S=S,
                option_price=V,
                T=T/365,
                lot_size=lot_size,
                old_position=position,
                cash=cash,
                n_lots=n_lots,
                verbose=True
            )

            _, delta = find_IV_delta(T/365, K, r, S, V, method="closedform", verbose=False)

            portfolio = cash + position*S
            liability = V * lot_size * n_lots

        else:

            hedge_error = settle(
                K=K,
                spot_S=S,
                lot_size=lot_size,
                position=position,
                cash=cash,
                n_lots=n_lots,
                verbose=False
            )

            iv = None
            delta = None
            option_val_calc = None
            position = 0

            portfolio = cash
            liability = max(S-K,0)*lot_size*n_lots

        logs.append([
            T, S, iv, delta, position,
            portfolio, liability, hedge_error, option_val_calc
        ])

        T_prev = T

    # ---------- CREATE LOG DATAFRAME ----------
    log_df = pd.DataFrame(
        logs,
        columns=[
            "T",
            "Spot",
            "IV",
            "Delta",
            "Position",
            "Portfolio",
            "Liability",
            "Cumulative Hedge Error",
            "Option Calc"
        ]
    )

    # ---------- SAVE TRANSACTION ----------
    base_name = os.path.basename(file_path).replace(".csv","")

    # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    root_folder = "transactions"
    os.makedirs(root_folder, exist_ok=True)

    if not ignore_compounding:
        run_folder = os.path.join(root_folder, f"{base_name}")
    else: 
        run_folder = os.path.join(root_folder, f"{base_name}_ignore_compounding")
    os.makedirs(run_folder, exist_ok=True)

    save_path = os.path.join(run_folder, "log.csv")

    log_df.to_csv(save_path, index=False)

    save_path = os.path.join(run_folder, "param.json")
    with open(save_path, 'w') as f: 
        json.dump({'lot_size': lot_size, 'r': r}, f)

    # Plot
    plotter(log_df, run_folder, lot_size, n_lots)
    # Hedge error analysis
    analyse_hedge_error(log_df, K, run_folder, lot_size)

    print(f"Backtest completed")
    print(f"Transaction log saved to : {save_path}")

    return log_df



def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Run delta hedging backtest on preprocessed option data"
    )
    parser.add_argument(
        "file",
        type=str,
        help="Path to preprocessed CSV file containing columns T,S,V,K"
    )
    parser.add_argument(
        "r",
        type=float,
        help="Risk free interest rate (continuous)"
    )
    parser.add_argument(
        "lot_size",
        type=int,
        help="Lot size of the option contract"
    )
    parser.add_argument(
        "--n_lots",
        type=int,
        default=1,
        help="Number of option lots (default = 1)"
    )

    parser.add_argument(
        "--ignore_compounding",
        action="store_true",
        help="Ignore interest compounding on cash between hedge steps"
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    backtest(
        file_path=args.file,
        r=args.r,
        lot_size=args.lot_size,
        n_lots=args.n_lots,
        ignore_compounding = args.ignore_compounding
    )

if __name__ == "__main__":
    main()