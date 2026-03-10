import numpy as np 
from scipy.linalg import solve_banded

def CN_solver(solution_matrix, delta_t, delta_x, a, b):

    M, N = solution_matrix.shape
    M -= 1
    N -= 1

    lambda1 = delta_t / (2 * delta_x**2)
    lambda2 = a * delta_t / (4 * delta_x)
    lambda3 = b * delta_t / 2

    alpha  = -lambda1 + lambda2
    beta   = 1 + 2*lambda1 - lambda3
    gamma  = -lambda1 - lambda2

    alpha_p =  lambda1 - lambda2
    beta_p  =  1 - 2*lambda1 + lambda3
    gamma_p =  lambda1 + lambda2

    A_banded = np.zeros((3, M-1))
    A_banded[0,1:] = gamma
    A_banded[1,:]  = beta
    A_banded[2,:-1]= alpha

    B = np.zeros((M-1, M-1))
    np.fill_diagonal(B, beta_p)
    np.fill_diagonal(B[1:], alpha_p)
    np.fill_diagonal(B[:, 1:], gamma_p)

    for n in range(N):

        rhs = B @ solution_matrix[1:M, n]

        rhs[0] += alpha_p * solution_matrix[0, n] - alpha * solution_matrix[0, n+1]
        rhs[-1] += gamma_p * solution_matrix[M, n] - gamma * solution_matrix[M, n+1]

        solution_matrix[1:M, n+1] = solve_banded((1,1), A_banded, rhs)

    return solution_matrix

def x_to_S(K, x): 
    return K*np.exp(x)

def S_to_x(K, S): 
    return np.log((S+10**(-12))/K)

def tao_to_t(sigma, T, tao): 
    return T - 2*tao/sigma**2

def t_to_tao(T, sigma, t): 
    return (T - t)*sigma**2/2

def initial_condition(
        S_min, S_max, delta_x, 
        T, delta_tao,
        K, r, sigma
    ): 
    x_min, x_max = S_to_x(K, S_min), S_to_x(K, S_max)
    tao_min, tao_max = 0.0, t_to_tao(T, sigma, 0.0) 
    M, N = int((x_max - x_min)/delta_x) + 1, int((tao_max - tao_min)/delta_tao) + 1
    solution_matrix = np.zeros((M, N))

    # Spatial grid
    x = x_min + np.arange(M) * delta_x
    S = x_to_S(K,x)
    
    # Initial condition at tao=0
    V_initial = np.maximum(S - K, 0.0)
    solution_matrix[:, 0] = V_initial

    # Time grid
    tao = tao_min + np.arange(N) * delta_tao

    # Upper boundary for all time steps
    # S_max = x_to_S(x_max)
    solution_matrix[-1, :] = S_max - K * np.exp(-r * 2 * tao / sigma**2)

    # Lower boundary (V=0 when S->0)
    solution_matrix[0, :] = 0.0

    return solution_matrix