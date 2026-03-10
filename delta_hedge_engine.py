from volatility import *
import argparse
import pandas as pd


def setup(K: int,r: float,
        spot_S: float, option_price: float, 
        T: float, lot_size: int, n_lots: int = 1, verbose: bool = True): 
    """To setup the margin account and hedge portfolio
    Args: 
        K : Strike price
        r : Interest rate
        spot_S: spot price of the underlying stock
        option_price: option price at that moment
        T : time to expiry (in years)
        lot_size: lot size of that stock
    Returns: 
        iv: sigma or implied vol calculated from BS
        cash: the amount in my margin account
        position: the no of stocks I am holding
        hedge_error: the cumulative hedge error
    """
    cash = n_lots*lot_size*option_price # The premium you collect
    iv, delta = find_IV_delta(T, K, r, spot_S, option_price, method='closedform', verbose=False)
    position = int(delta*n_lots*lot_size) # No of stocks to hold for Delta Neutral
    stock_holding = position*spot_S
    cash = cash - stock_holding
    portfolio_value = cash + stock_holding
    option_value = option_price*lot_size*n_lots
    hedge_error = portfolio_value - option_value
    option_val_calc = black_scholes_call(spot_S, K, r, T, iv)
    if verbose:
        print("--------- Hedge Setup ----------") 
        print(f'Portfolio : {portfolio_value:0.2f} (Cash : {cash:0.2f} + Stock : {stock_holding:0.2f}) | Option val : {option_value: 0.2f} | Cumulative error : {hedge_error}')
        print(f"IV : {iv:0.3f}, Delta : {delta:0.3f}, stocks held: {position:0.2f}") 
        print(f"\n")
    return iv, cash, position, hedge_error, option_val_calc

def delta_hedge(K:int, r:float, spot_S:float, option_price:float,
            T: float, lot_size: int,
            old_position: int, cash: int,
            n_lots = 1, verbose:bool = True):
    """This function will rebalance the portfolio everyday using delta hedging
    Args: 
        K : Strike price
        r : Interest rate
        spot_S : spot price of the underlying stock
        option_price : option price at that moment
        T : time to expiry (in years)
        lot_size : lot size of that stock
        old_position: the no of stocks already held
        cash: the cash available in the margin account
        ignore_interest: if True then interest calc will not be considered
    Returns: 
        iv: sigma or implied vol calculated from BS
        cash: the amount in my margin account
        position: the no of stocks I am holding
        hedge_error: the cumulative hedge error
    """ 
    iv, delta = find_IV_delta(T, K, r, spot_S, option_price, method='closedform', verbose=False)
    new_position = int(delta*n_lots*lot_size)
    diff_position = new_position - old_position
    cash = cash - diff_position*spot_S 
    portfolio_value = cash + new_position*spot_S
    option_value = option_price*lot_size*n_lots
    hedge_error = portfolio_value - option_value
    option_val_calc = black_scholes_call(spot_S, K, r, T, iv)
    if verbose:
        print(f"--------- Time to Expiry : {int(T*365)} Days----------") 
        if diff_position > 0: 
            print(f"{diff_position} units of stocks bought")
        elif diff_position < 0: 
            print(f"{abs(diff_position)} units of stocks sold")
        print(f'Portfolio : {portfolio_value:0.2f} | Option val : {option_value: 0.2f} | Cumulative error : {hedge_error:0.2f}')
        print(f"IV : {iv:0.3f}, Delta : {delta:0.3f}, stocks held: {new_position:0.2f}") 
        print(f"\n")
    return iv, cash, new_position, hedge_error, option_val_calc


def settle(K: int, spot_S: float, lot_size: int,
           position: int, cash: float,
           n_lots: int = 1, verbose: bool = True):
    """This function settles the option position at expiry (T = 0)

    Args:
        K : Strike price
        spot_S : Spot price at expiry
        lot_size : lot size of the stock
        position : number of stocks currently held
        cash : cash available in margin account
        n_lots : number of option lots sold
        verbose : print settlement details

    Returns:
        cash : final cash after settlement
        hedge_error : final hedge error
    """

    stock_value = position * spot_S
    cash = cash + stock_value
    option_payoff = max(spot_S - K, 0)
    payout = option_payoff * lot_size * n_lots

    # Pay the option holder
    cash = cash - payout

    # Final portfolio only contains cash
    hedge_error = cash

    if verbose:
        print("--------- Option Settlement ----------")
        if position != 0:
            print(f"{abs(position)} units of stock liquidated at {spot_S}")
        print(f"Option payoff per share : {option_payoff:0.2f}")
        print(f"Total payout : {payout:0.2f}")

        print(f"Final Cash : {cash:0.2f}")
        print(f"Hedge Error : {hedge_error:0.2f}")
        print("\n")

    return cash


