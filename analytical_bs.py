import numpy as np
from scipy.stats import norm

def black_scholes_call(S, t, K, T, r, sigma):
    """
    Calculates the exact analytical Black-Scholes price for a European Call Option.
    
    Parameters:
    S (float or ndarray): Current stock price(s)
    t (float or ndarray): Current time(s) in years
    K (float): Strike price
    T (float): Time to maturity in years
    r (float): Risk-free interest rate (annualized decimal)
    sigma (float): Volatility of the underlying stock (annualized decimal)
    
    Returns:
    float or ndarray: Exact fair value of the call option
    """
    # 1. Calculate time remaining until expiration (Tau)
    # Avoid division by zero if evaluating exactly at expiration (tau = 0)
    tau = np.maximum(T - t, 1e-8)
    
    # 2. Compute the d1 and d2 components
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    
    # 3. Calculate the cumulative distribution function (CDF) values
    N_d1 = norm.cdf(d1)
    N_d2 = norm.cdf(d2)
    
    # 4. Apply the Black-Scholes formula
    call_price = S * N_d1 - K * np.exp(-r * tau) * N_d2
    
    # 5. Handle boundary edge cases safely
    # If the stock price is 0, the option is worth exactly 0
    if isinstance(S, np.ndarray):
        call_price[S == 0] = 0.0
    elif S == 0:
        return 0.0
        
    return call_price

# Quick Verification Check
if __name__ == "__main__":
    # Define baseline parameters
    K_test = 100.0
    T_test = 1.0
    r_test = 0.05
    sigma_test = 0.20
    
    # Test Point: Stock price is $105, 0.4 years have passed (0.6 years remaining)
    S_test = 105.0
    t_test = 0.4
    
    price = black_scholes_call(S_test, t_test, K_test, T_test, r_test, sigma_test)
    print(f"--- Analytical Black-Scholes Verification ---")
    print(f"Stock Price (S): ${S_test}")
    print(f"Current Time (t): {t_test} years ({T_test - t_test:.1f} years left)")
    print(f"Calculated Option Price: ${price:.4f}")