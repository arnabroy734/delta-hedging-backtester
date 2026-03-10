# Options Data Preprocessing Script

This script preprocesses raw options CSV data and extracts the required fields for further analysis.

## Features

The script performs the following steps:

1. Reads a CSV file containing options data.
2. Validates input arguments.
3. Cleans column names by removing leading and trailing spaces.
4. Converts `Date` and `Expiry` columns to proper datetime format.
5. Filters rows where `Date >= start_date`.
6. Computes time to maturity:

(in days)

7. Keeps only the following columns:

- `T`
- `Close`
- `Underlying Value`

8. Renames columns:

| Original | New |
|--------|--------|
| Close | V |
| Underlying Value | S |
| T | T |

9. Saves the processed data into a folder named `preprocessed`.

If the folder does not exist, it will be created automatically.

---

```bash
python preprocess.py <csv_file_path> <start_date>
```

# Backtesting the Delta Hedge Strategy

After preprocessing the raw options data, you can run a **delta hedging backtest** using the `backtest.py` script.

The backtest simulates:

1. Initial hedge setup using Black–Scholes delta
2. Daily delta rebalancing
3. Continuous interest compounding on cash
4. Final option settlement at expiry
5. Logging of hedge performance metrics

---

## Input Data Format

The backtest expects a **preprocessed CSV file** with the following columns:

| Column | Meaning |
|------|------|
| T | Time to expiry (in days) |
| S | Underlying spot price |
| V | Option price |
| K | Strike price |



Notes:

- `T` must be in **days**
- Rows do **not need to be sorted** (the script sorts internally)

---

## Running the Backtest

Basic command:

```bash
python backtest.py <preprocessed_csv> <interest_rate> <lot_size>
```

Example:
```bash
python backtest.py preprocessed/axisbank.csv 0.05 75
```

Optional Arguments
Number of Option Lots

By default the engine hedges 1 lot.

To hedge multiple lots:
```bash
python backtest.py preprocessed/axisbank.csv 0.05 75 --n_lots 3
```

Ignore Interest Compounding

To disable cash compounding between hedge steps:
```bash
python backtest.py preprocessed/axisbank.csv 0.05 75 --ignore_compounding
```