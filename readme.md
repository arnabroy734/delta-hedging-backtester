# Options Data Preprocessing Script

This script preprocesses raw options and futures CSV data and merges them into a clean file for further analysis.

## Features

The script performs the following steps:

1. Reads an options CSV file and a futures CSV file.
2. Validates all input arguments.
3. Cleans column names by removing leading and trailing spaces.
4. Converts `Date` and `Expiry` columns to proper datetime format.
5. Filters rows where `Date >= start_date` in both files.
6. Computes time to maturity `T` in days:

$$T = \text{Expiry} - \text{Date} \quad \text{(in calendar days)}$$

7. Keeps and renames the following columns:

**Options file:**

| Original         | New |
|------------------|-----|
| Close            | V   |
| Underlying Value | S   |
| Strike Price     | K   |
| T                | T   |

**Futures file:**

| Original | New |
|----------|-----|
| Close    | F   |
| Date     | Date|

8. Merges options and futures on `Date` (inner join).
9. Final output contains the following columns:

| Column | Meaning                        |
|--------|-------------------------------|
| Date   | Trading date                   |
| T      | Time to expiry (calendar days) |
| V      | Option closing price           |
| S      | Underlying spot price          |
| F      | Futures closing price          |

10. Saves the processed data into a folder named `preprocessed`.

If the folder does not exist, it will be created automatically.

---

## Usage
```bash
python preprocess.py <options_csv> <futures_csv> <start_date>
```

### Example
```bash
python preprocess.py axisbank_options.csv axisbank_futures.csv 01-01-2026
```

- `start_date` must be in `dd-mm-yyyy` format.

---

---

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

| Column | Meaning                        |
|--------|-------------------------------|
| T      | Time to expiry (in days)       |
| S      | Underlying spot price          |
| V      | Option price                   |
| K      | Strike price                   |

Notes:

- `T` must be in **days**
- Rows do **not need to be sorted** (the script sorts internally)

---

## Running the Backtest

Basic command:
```bash
python backtest.py <preprocessed_csv> <interest_rate> <lot_size>
```

### Example
```bash
python backtest.py preprocessed/axisbank.csv 0.05 75
```

---

## Optional Arguments

### Number of Option Lots

By default the engine hedges 1 lot. To hedge multiple lots:
```bash
python backtest.py preprocessed/axisbank.csv 0.05 75 --n_lots 3
```

### Ignore Interest Compounding

To disable cash compounding between hedge steps:
```bash
python backtest.py preprocessed/axisbank.csv 0.05 75 --ignore_compounding
```

# Monte Carlo Delta Hedging Simulation

After running the backtest on empirical data, you can run a **Monte Carlo simulation** to study the theoretical behaviour of delta hedging under different rebalancing frequencies and transaction costs.

The simulation:

1. Extracts starting conditions (S0, K, T, IV) from the first row of the cleaned CSV
2. Simulates 1000 GBM price paths using the implied volatility as the volatility parameter
3. Runs a delta hedging strategy on each path for three rebalancing frequencies
4. Computes terminal hedging error for each path and frequency
5. Calculates VaR and ES at 95% and 99% confidence levels
6. Compares hedged vs unhedged risk metrics

---

## Input Data Format

Same as the backtest --- a preprocessed CSV with columns:

| Column | Meaning                        |
|--------|-------------------------------|
| T      | Time to expiry (in days)       |
| S      | Underlying spot price          |
| V      | Option price                   |
| K      | Strike price                   |

---

## Running the Simulation

Basic command:
```bash
python monte_carlo.py <preprocessed_csv> <tc_rate>
```

### Example
```bash
python monte_carlo.py preprocessed/axisbank.csv 0.001
```

### Optional Arguments

| Argument | Default | Meaning |
|----------|---------|---------|
| `--r` | 0.05 | Risk-free rate |
| `--num_paths` | 1000 | Number of simulated paths |
```bash
python monte_carlo.py preprocessed/axisbank.csv 0.001 --r 0.06 --num_paths 1000
```

---

## Output

Results are saved in `monte_carlo/TC_<tc_rate>pct/`:

| File | Description |
|------|-------------|
| `var_es_results.csv` | VaR and ES for each frequency and unhedged |
| `error_distribution.png` | Terminal error distributions by rebalancing frequency |
| `hedged_vs_unhedged.png` | Hedged vs unhedged error distribution comparison |

---

## Rebalancing Frequencies

| Frequency | Steps per Day |
|-----------|--------------|
| Daily | 1 |
| Half-Daily | 2 |
| Hourly | 6 |

Higher rebalancing frequency reduces terminal hedging error but increases transaction costs.