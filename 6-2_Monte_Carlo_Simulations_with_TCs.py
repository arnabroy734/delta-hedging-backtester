import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


# --- 1. VECTORIZED BLACK-SCHOLES FUNCTIONS ---
def bs_call_price(S, K, r, T_minus_t, sigma):
    if T_minus_t <= 0: return np.maximum(S - K, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T_minus_t) / (sigma * np.sqrt(T_minus_t))
    d2 = d1 - sigma * np.sqrt(T_minus_t)
    return S * norm.cdf(d1) - K * np.exp(-r * T_minus_t) * norm.cdf(d2)

def bs_delta(S, K, r, T_minus_t, sigma):
    if T_minus_t <= 0: return np.where(S > K, 1.0, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T_minus_t) / (sigma * np.sqrt(T_minus_t))
    return norm.cdf(d1)

def get_implied_vol(S, K, r, T_minus_t, market_price):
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
r = 0.05 
T_days = row0['T']
T_years = T_days / 365.0
V0 = row0['V']

sigma = get_implied_vol(S0, K, r, T_years, V0)
print(f"Starting Spot (S0): {S0}, Strike: {K}, IV: {sigma:.4f}\n")

# --- 3. MONTE CARLO SETUP WITH TRANSACTION COSTS ---
num_paths = 1000
frequencies = {'Daily': 1, 'Half-Daily': 2, 'Hourly': 6}
errors_dict = {}

# We add a realistic 0.1% transaction fee
tc_rate = 0.001 

print(f"Running simulations with a {tc_rate*100}% transaction cost fee...")

for freq_name, steps_per_day in frequencies.items():
    total_steps = int(T_days * steps_per_day)
    dt = (T_years) / total_steps
    
    Z = np.random.standard_normal((total_steps, num_paths))
    growth_factor = np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
    
    S_paths = np.zeros((total_steps + 1, num_paths))
    S_paths[0] = S0
    for t in range(1, total_steps + 1):
        S_paths[t] = S_paths[t-1] * growth_factor[t-1]
        
    # --- 4. DELTA HEDGING ENGINE ---
    delta = bs_delta(S0, K, r, T_years, sigma)
    stock_position = delta 
    
    # Calculate Day 0 transaction costs for initial hedge
    initial_trade_value = stock_position * S0
    initial_fees = initial_trade_value * tc_rate
    
    # Cash account = Premium - Cost of Shares - Transaction Fees
    cash_account = V0 - initial_trade_value - initial_fees
    
    for t in range(1, total_steps):
        time_left = T_years - (t * dt)
        current_spots = S_paths[t]
        
        cash_account = cash_account * np.exp(r * dt)
        
        new_deltas = bs_delta(current_spots, K, r, time_left, sigma)
        shares_to_trade = new_deltas - stock_position
        
        # Calculate the absolute value of the trade to apply the fee
        trade_value = np.abs(shares_to_trade) * current_spots
        fees = trade_value * tc_rate
        
        # Deduct share cost AND the broker fee
        cash_account -= (shares_to_trade * current_spots)
        cash_account -= fees
        
        stock_position = new_deltas
        
    # --- 5. SETTLEMENT AT EXPIRY ---
    cash_account = cash_account * np.exp(r * dt)
    final_spots = S_paths[-1]
    
    # Liquidating the final position also incurs a fee
    liquidation_value = stock_position * final_spots
    liquidation_fees = liquidation_value * tc_rate
    
    cash_account += liquidation_value
    cash_account -= liquidation_fees
    
    option_payoff = np.maximum(final_spots - K, 0)
    terminal_error = cash_account - option_payoff
    errors_dict[freq_name] = terminal_error
    
    var_95_hedged = np.percentile(terminal_error, 5)
    var_99_hedged = np.percentile(terminal_error, 1)
    es_95_hedged = terminal_error[terminal_error <= var_95_hedged].mean()
    es_99_hedged = terminal_error[terminal_error <= var_99_hedged].mean()

    print(f"--- {freq_name} Rebalancing (With Costs) ---")
    print(f"95% VaR: {var_95_hedged:.2f} | 99% VaR: {var_99_hedged:.2f} | 95% ES: {es_95_hedged:.2f}")

# --- 6. PLOTTING THE DISTRIBUTIONS ---
# Using subplots to avoid .figure() as per best practices
fig, ax = plt.subplots(figsize=(12, 6))
colors = {'Daily': 'blue', 'Half-Daily': 'orange', 'Hourly': 'green'}

for freq_name, errors in errors_dict.items():
    ax.hist(errors, bins=50, alpha=0.5, label=freq_name, color=colors[freq_name], density=True)

ax.set_title(f'Hedging Errors with {tc_rate*100}% Transaction Costs')
ax.set_xlabel('Terminal Hedging Error (Cash - Liability)')
ax.set_ylabel('Frequency')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()

# Only using savefig as instructed
plt.savefig('6_monte_carlo_errors_with_TC.png')

print("Part 6 (Extra Credit) complete. Histogram saved as '6_monte_carlo_errors_with_TC.png'.")