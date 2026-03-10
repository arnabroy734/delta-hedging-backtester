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
    """Load CSV file."""
    return pd.read_csv(file_path)

def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Remove leading and trailing spaces from column names."""
    df.columns = df.columns.str.strip()
    return df

def convert_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Date and Expiry columns to datetime."""
    try:
        df["Date"] = pd.to_datetime(df["Date"], format="%d-%b-%Y")
        df["Expiry"] = pd.to_datetime(df["Expiry"], format="%d-%b-%Y")
    except KeyError as e:
        raise KeyError(f"Missing required column: {e}")
    return df

def filter_by_start_date(df: pd.DataFrame, start_date: datetime) -> pd.DataFrame:
    """Keep rows where Date >= start_date."""
    return df[df["Date"] >= start_date]

def compute_T(df: pd.DataFrame) -> pd.DataFrame:
    """Create T = Expiry - Date in days."""
    df["T"] = (df["Expiry"] - df["Date"]).dt.days
    return df

def select_and_rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep required columns and rename them."""
    required = ["T", "Close", "Underlying Value", "Strike Price"]
    for col in required:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in CSV")
    df = df[required].rename(
        columns={
            "Close": "V",
            "Underlying Value": "S",
            "Strike Price": "K"
        }
    )
    return df

def save_output(df: pd.DataFrame, input_file: str):
    """Save processed dataframe to preprocessed folder."""
    output_dir = "preprocessed"
    os.makedirs(output_dir, exist_ok=True)

    filename = os.path.basename(input_file)
    output_path = os.path.join(output_dir, filename)

    df.to_csv(output_path, index=False)
    print(f"Saved processed file to: {output_path}")

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Preprocess options CSV file"
    )
    parser.add_argument(
        "file",
        type=validate_file,
        help="Path to input CSV file"
    )
    parser.add_argument(
        "start_date",
        type=validate_date,
        help="Start date in dd-mm-yyyy format"
    )
    return parser.parse_args()

def main():
    args = parse_arguments()
    df = load_csv(args.file)
    df = clean_column_names(df)
    df = convert_date_columns(df)
    df = filter_by_start_date(df, args.start_date)
    df = compute_T(df)
    df = select_and_rename_columns(df)
    save_output(df, args.file)

if __name__ == "__main__":
    main()