import pandas as pd
import argparse
import os
from datetime import datetime


def validate_file(file_path: str) -> str:
    """Check if the file exists."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File '{file_path}' does not exist.")
    return file_path

def validate_date(date_str: str) -> datetime:
    """Validate date in dd-mm-yyyy format."""
    try:
        return datetime.strptime(date_str, "%d-%m-%Y")
    except ValueError:
        raise argparse.ArgumentTypeError(
            "start_date must be in dd-mm-yyyy format"
        )

def load_csv(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)

def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = df.columns.str.strip()
    return df

def convert_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    try:
        df["Date"] = pd.to_datetime(df["Date"], format="%d-%b-%Y")
        df["Expiry"] = pd.to_datetime(df["Expiry"], format="%d-%b-%Y")
    except KeyError as e:
        raise KeyError(f"Missing required column: {e}")
    return df

def filter_by_start_date(df: pd.DataFrame, start_date: datetime) -> pd.DataFrame:
    return df[df["Date"] >= start_date]

def compute_T(df: pd.DataFrame) -> pd.DataFrame:
    df["T"] = (df["Expiry"] - df["Date"]).dt.days
    return df

def process_options(df: pd.DataFrame) -> pd.DataFrame:
    """Keep T, V, S, K from options file."""
    required = ["Date", "T", "Close", "Underlying Value", "Strike Price"]
    for col in required:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in options CSV")
    return df[required].rename(columns={
        "Date" : "Date",
        "Close": "V",
        "Underlying Value": "S",
        "Strike Price": "K"
    })

def process_futures(df: pd.DataFrame) -> pd.DataFrame:
    """Keep Date and F (futures closing price)."""
    required = ["Symbol", "Date", "Close"]
    for col in required:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in futures CSV")
    return df[required].rename(columns={"Close": "F"})

def merge_options_futures(opt_df: pd.DataFrame, fut_df: pd.DataFrame) -> pd.DataFrame:
    """Merge options and futures on Date, keep Date in final output."""
    merged = pd.merge(opt_df, fut_df, on="Date", how="inner")
    merged = merged[["Symbol","Date", "T", "V", "S","K","F"]]
    # merged = merged.sort_values("T", ascending=False).reset_index(drop=True)
    return merged

def save_output(df: pd.DataFrame, input_file: str):
    output_dir = "preprocessed"
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.basename(input_file)
    output_path = os.path.join(output_dir, filename)
    df.to_csv(output_path, index=False)
    print(f"Saved processed file to: {output_path}")

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Preprocess options and futures CSV files"
    )
    parser.add_argument(
        "options_file",
        type=validate_file,
        help="Path to options CSV file"
    )
    parser.add_argument(
        "futures_file",
        type=validate_file,
        help="Path to futures CSV file"
    )
    parser.add_argument(
        "start_date",
        type=validate_date,
        help="Start date in dd-mm-yyyy format"
    )
    return parser.parse_args()

def main():
    args = parse_arguments()

    # --- Options ---
    opt_df = load_csv(args.options_file)
    opt_df = clean_column_names(opt_df)
    opt_df = convert_date_columns(opt_df)
    opt_df = filter_by_start_date(opt_df, args.start_date)
    opt_df = compute_T(opt_df)
    opt_df = process_options(opt_df)

    # --- Futures ---
    fut_df = load_csv(args.futures_file)
    fut_df = clean_column_names(fut_df)
    fut_df = convert_date_columns(fut_df)
    fut_df = filter_by_start_date(fut_df, args.start_date)
    fut_df = process_futures(fut_df)

    # --- Merge ---
    final_df = merge_options_futures(opt_df, fut_df)
    symbol = final_df["Symbol"].iloc[0]
    final_df.drop(columns=["Symbol"], inplace=True)
    save_output(final_df, f"{symbol}.csv")

if __name__ == "__main__":
    main()