import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# --- 1. VECTORIZED BLACK-SCHOLES FUNCTIONS ---
# We write these here so you don't need to import your friend's complex files
def bs_call_price(S, K, r, T_minus_t, sigma):
    # If time is up, return intrinsic value
    if T_minus_t <= 0: return np.maximum(S - K, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T_minus_t) / (sigma * np.sqrt(T_minus_t))
    d2 = d1 - sigma * np.sqrt(T_minus_t)
    return S * norm.cdf(d1) - K * np.exp(-r * T_minus_t) * norm.cdf(d2)

def bs_delta(S, K, r, T_minus_t, sigma):
    if T_minus_t <= 0: return np.where(S > K, 1.0, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T_minus_t) / (sigma * np.sqrt(T_minus_t))
    return norm.cdf(d1)

def get_implied_vol(S, K, r, T_minus_t, market_price):
    """Simple bisection method to find Implied Volatility for Day 1"""
    low, high = 0.001, 5.0
    for _ in range(100):
        mid = (low + high) / 2
        price = bs_call_price(S, K, r, T_minus_t, mid)
        if price > market_price: high = mid
        else: low = mid
    return mid

# --- 2. GET STARTING CONDITIONS ---
print("Extracting Day 1 parameters...")
df = pd.read_csv('[Futures_Options] AXISBANK_Cleaned [1-Jan-26 to 24-Feb-26].csv')
row0 = df.iloc[0]

S0 = row0['S']
K = row0['K']
r = 0.05 # Risk-free rate
T_days = row0['T']
T_years = T_days / 365.0
V0 = row0['V']

# Calculate implied volatility using our simple function
sigma = get_implied_vol(S0, K, r, T_years, V0)
print(f"Starting Spot (S0): {S0}, Strike: {K}, IV: {sigma:.4f}\n")

# --- 3. MONTE CARLO SIMULATION SETUP ---
num_paths = 1000
# Define trading frequencies: Daily (1 step/day), Half-Daily (2 steps/day), Hourly (6 steps/day assuming 6 trading hours)
frequencies = {'Daily': 1, 'Half-Daily': 2, 'Hourly': 6}

# Dictionary to store the terminal hedging errors for plotting later
errors_dict = {}

print("Running simulations... This will be fast!")

for freq_name, steps_per_day in frequencies.items():
    total_steps = int(T_days * steps_per_day)
    dt = (T_years) / total_steps
    
    # Generate geometric brownian motion paths for all 1000 universes at once
    # S_t = S_{t-1} * exp((r - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    Z = np.random.standard_normal((total_steps, num_paths))
    growth_factor = np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
    
    # Create an array to hold all price paths and set the first row to S0
    S_paths = np.zeros((total_steps + 1, num_paths))
    S_paths[0] = S0
    
    # Build the paths cumulatively
    for t in range(1, total_steps + 1):
        S_paths[t] = S_paths[t-1] * growth_factor[t-1]
        
    # --- 4. DELTA HEDGING ENGINE ---
    # Setup initial portfolio on Day 0
    delta = bs_delta(S0, K, r, T_years, sigma)
    stock_position = delta # We short 1 option, so we buy 'delta' shares to hedge
    cash_account = V0 - (stock_position * S0) # Premium received minus cost of shares
    
    # Run the hedge through time
    for t in range(1, total_steps):
        time_left = T_years - (t * dt)
        current_spots = S_paths[t]
        
        # Grow cash by risk-free rate
        cash_account = cash_account * np.exp(r * dt)
        
        # Calculate new deltas for all 1000 paths
        new_deltas = bs_delta(current_spots, K, r, time_left, sigma)
        
        # Rebalance: buy/sell shares to match new delta
        shares_to_trade = new_deltas - stock_position
        cash_account -= shares_to_trade * current_spots
        stock_position = new_deltas
        
    # --- 5. SETTLEMENT AT EXPIRY ---
    # Final cash growth
    cash_account = cash_account * np.exp(r * dt)
    final_spots = S_paths[-1]
    
    # Liquidate remaining stock position at expiry
    cash_account += stock_position * final_spots
    
    # Pay off the option liability (we sold the option, so we lose max(S - K, 0))
    option_payoff = np.maximum(final_spots - K, 0)
    
    # Terminal Hedging Error = Final Cash - Option Payout
    # (If perfect, this would be exactly 0)
    terminal_error = cash_account - option_payoff
    errors_dict[freq_name] = terminal_error
    
    # --- 6. CALCULATE VaR and EXPECTED SHORTFALL (ES) ---
    # Unhedged position is just selling the option and doing nothing:
    # Error = Premium received (grown by r) - Option Payout
    unhedged_error = (V0 * np.exp(r * T_years)) - option_payoff
    
    # We look at the negative tail (losses)
    # VaR is the threshold where 95% or 99% of outcomes are better
    var_95_hedged = np.percentile(terminal_error, 5)
    var_99_hedged = np.percentile(terminal_error, 1)
    
    var_95_unhedged = np.percentile(unhedged_error, 5)
    var_99_unhedged = np.percentile(unhedged_error, 1)
    
    # Expected Shortfall (ES) is the average of the worst losses beyond VaR
    es_95_hedged = terminal_error[terminal_error <= var_95_hedged].mean()
    es_99_hedged = terminal_error[terminal_error <= var_99_hedged].mean()
    
    es_95_unhedged = unhedged_error[unhedged_error <= var_95_unhedged].mean()
    es_99_unhedged = unhedged_error[unhedged_error <= var_99_unhedged].mean()

    print(f"--- {freq_name} Rebalancing ---")
    print(f"HEDGED   | 95% VaR: {var_95_hedged:.2f} | 99% VaR: {var_99_hedged:.2f} | 95% ES: {es_95_hedged:.2f} | 99% ES: {es_99_hedged:.2f}")
    print(f"UNHEDGED | 95% VaR: {var_95_unhedged:.2f} | 99% VaR: {var_99_unhedged:.2f} | 95% ES: {es_95_unhedged:.2f} | 99% ES: {es_99_unhedged:.2f}\n")

# --- 7. PLOTTING THE DISTRIBUTIONS ---
plt.figure(figsize=(12, 6))
colors = {'Daily': 'blue', 'Half-Daily': 'orange', 'Hourly': 'green'}

for freq_name, errors in errors_dict.items():
    plt.hist(errors, bins=50, alpha=0.5, label=freq_name, color=colors[freq_name], density=True)

plt.title('Distribution of Terminal Hedging Errors by Rebalancing Frequency')
plt.xlabel('Terminal Hedging Error (Cash - Liability)')
plt.ylabel('Frequency')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('6_monte_carlo_errors.png')
plt.show()

print("Part 6 complete. Histogram saved as '6_monte_carlo_errors.png'.")