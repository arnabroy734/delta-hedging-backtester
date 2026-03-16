from cn import *
from scipy.stats import norm

def black_scholes_call(S, K, r, T_minus_t, sigma):
    d_plus  = (np.log(S / K) + (r + 0.5 * sigma**2) * T_minus_t) / (sigma * np.sqrt(T_minus_t))
    d_minus = (np.log(S / K) + (r - 0.5 * sigma**2) * T_minus_t) / (sigma * np.sqrt(T_minus_t))
    return S * norm.cdf(d_plus) - K * np.exp(-r * T_minus_t) * norm.cdf(d_minus)

def black_scholes_delta(S, K, r, T_minus_t, sigma):
    d_plus = (np.log(S / K) + (r + 0.5 * sigma**2) * T_minus_t) / (sigma * np.sqrt(T_minus_t))
    return norm.cdf(d_plus)

def solve_BS_cn( 
    T, K, r, sigma, spot_S,
    M = 10000, N = 700
): 
    """This method will provide V(spot, time=0). T will be in day/365"""
    S_min, S_max = 0.01, 3*K 
    x_min, x_max = S_to_x(K,S_min), S_to_x(K,S_max)
    tao_min, tao_max = 0.0, t_to_tao(T, sigma, 0.0)
    delta_x = (x_max - x_min)/M
    delta_tao = (tao_max - tao_min)/N
    solution_matrix = initial_condition(S_min, S_max, delta_x, T, delta_tao, K, r, sigma)
    a, b = 2*(r-0.0)/sigma**2 - 1, -2*r/sigma**2
    solution_matrix = CN_solver(solution_matrix, delta_tao, delta_x, a, b)
    x = S_to_x(K, spot_S)
    idx = int((x - S_to_x(K, S_min))/delta_x)
    # Delta calculation
    if idx != M-1:
        delta = (solution_matrix[idx+1, -1] - solution_matrix[idx, -1])/(spot_S*delta_x)
    else: 
        delta = (solution_matrix[idx, -1] - solution_matrix[idx-1, -1])/(spot_S*delta_x)
    return solution_matrix[idx, -1], delta

def find_IV_delta(T, K, r, spot_S, market_price, max_iter=500, tol=0.1, verbose = True, method = 'numerical'):
    """Find IV at time 0 at spot price, method is 'numerical' or 'closedform'"""
    sigma_a = 0.0001
    sigma_b = 5.0
    for iter in range(max_iter): 
        # print(T, K, r, sigma, spot_S)
        mid_sigma = (sigma_a + sigma_b)/2
        if method == 'numerical':
            solution, _ = solve_BS_cn(T, K, r, mid_sigma, spot_S)
        else: 
            solution = black_scholes_call(spot_S, K, r, T, mid_sigma)
        if solution - market_price > 0: 
            sigma_b = mid_sigma 
        else: 
            sigma_a = mid_sigma
        if verbose:
            print(f"Iter - {iter+1} | sigma : {sigma_a, sigma_b} | Diff : {solution - market_price}")
        # if sigma_b - sigma_a < tol: 
        if abs(solution - market_price) < tol: 
            if verbose:
                print(f"Tolerance reached")
            break 
    sigma = (sigma_a + sigma_b)/2 
    # Delta
    if method == 'numerical':
        _, delta = solve_BS_cn(T, K, r, sigma, spot_S)
    else: 
        delta = black_scholes_delta(spot_S, K, r, T, sigma)

    return sigma, delta

def black_scholes_gamma(S, K, r, T_minus_t, sigma):
    d_plus = (np.log(S / K) + (r + 0.5 * sigma**2) * T_minus_t) / (sigma * np.sqrt(T_minus_t))
    return norm.pdf(d_plus) / (S * sigma * np.sqrt(T_minus_t))

def black_scholes_vega(S, K, r, T_minus_t, sigma):
    d_plus = (np.log(S / K) + (r + 0.5 * sigma**2) * T_minus_t) / (sigma * np.sqrt(T_minus_t))
    return S * np.sqrt(T_minus_t) * norm.pdf(d_plus)


def black_scholes_theta(S, K, r, T_minus_t, sigma):
    d_plus  = (np.log(S / K) + (r + 0.5 * sigma**2) * T_minus_t) / (sigma * np.sqrt(T_minus_t))
    d_minus = d_plus - sigma * np.sqrt(T_minus_t)
    
    term1 = -(S * norm.pdf(d_plus) * sigma) / (2 * np.sqrt(T_minus_t))
    term2 = -r * K * np.exp(-r * T_minus_t) * norm.cdf(d_minus)
    
    return (term1 + term2)
        
    

