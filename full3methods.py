#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Heston model option pricing with:
1) Semi-closed form (P1/P2 integration)
2) Carr-Madan FFT - CORRECTED VERSION
3) Monte Carlo (Andersen QE scheme)
"""

import numpy as np
from scipy.integrate import quad
from scipy.fft import fft
from scipy.interpolate import CubicSpline
from scipy.stats import norm, qmc
import matplotlib.pyplot as plt
import time
import cmath
from tqdm import trange

# ------------------------
# Heston characteristic function (little trap)
# ------------------------
def heston_cf(u, tau, S0, v0, kappa, theta, sigma, rho, r, q):
    """Characteristic function for Heston model (Little Trap formulation)"""
    X0 = np.log(S0)
    b = kappa - rho * sigma * 1j * u
    d = cmath.sqrt(b**2 + sigma**2 * (u**2 + 1j*u))
    if d.real < 0: d = -d  # Ensure positive real part
    g = (b - d)/(b + d)
    exp_d_tau = cmath.exp(-d*tau)
    
    # Use little trap formulation for numerical stability
    numerator = (b - d)*(1 - exp_d_tau)
    denominator = sigma**2 * (1 - g*exp_d_tau)
    D = numerator/denominator
    log_term = cmath.log((1 - g*exp_d_tau)/(1 - g))
    C = 1j*u*(r-q)*tau + (kappa*theta/sigma**2)*((b-d)*tau - 2*log_term)
    
    return cmath.exp(C + D*v0 + 1j*u*X0)

def heston_cf_vectorized(u, tau, S0, v0, kappa, theta, sigma, rho, r, q):
    """Vectorized version of characteristic function"""
    if isinstance(u, (int, float, complex)):
        return heston_cf(u, tau, S0, v0, kappa, theta, sigma, rho, r, q)
    else:
        return np.array([heston_cf(uj, tau, S0, v0, kappa, theta, sigma, rho, r, q) for uj in u])

# ------------------------
# Semi-closed P1/P2 integrals
# ------------------------
def P2_integral(k, tau, S0, v0, kappa, theta, sigma, rho, r, q, U=100):
    """Compute P2 probability via numerical integration"""
    def integrand(u):
        if np.abs(u) < 1e-10: return 0
        phi = heston_cf(u, tau, S0, v0, kappa, theta, sigma, rho, r, q)
        return np.real(np.exp(-1j*u*k)*phi/(1j*u))
    result,_ = quad(integrand, 1e-10, U, epsabs=1e-8, epsrel=1e-8, limit=1000)
    P2 = 0.5 + (1/np.pi)*result
    return np.clip(P2, 0, 1)

def P1_integral(k, tau, S0, v0, kappa, theta, sigma, rho, r, q, U=100):
    """Compute P1 probability via numerical integration"""
    def integrand(u):
        if np.abs(u) < 1e-10: return 0
        phi_shift = heston_cf(u - 1j, tau, S0, v0, kappa, theta, sigma, rho, r, q)
        phi_neg_i = heston_cf(-1j, tau, S0, v0, kappa, theta, sigma, rho, r, q)
        if abs(phi_neg_i) < 1e-12: return 0
        return np.real(np.exp(-1j*u*k)*phi_shift/(1j*u*phi_neg_i))
    result,_ = quad(integrand, 1e-10, U, epsabs=1e-8, epsrel=1e-8, limit=1000)
    P1 = 0.5 + (1/np.pi)*result
    return np.clip(P1, 0, 1)

def heston_semi_closed_call(K, tau, S0, v0, kappa, theta, sigma, rho, r, q, U=100):
    """Compute call price using semi-closed form (P1/P2 integrals)"""
    k = np.log(K)
    P2 = P2_integral(k, tau, S0, v0, kappa, theta, sigma, rho, r, q, U)
    P1 = P1_integral(k, tau, S0, v0, kappa, theta, sigma, rho, r, q, U)
    C = S0*np.exp(-q*tau)*P1 - K*np.exp(-r*tau)*P2
    intrinsic = max(S0*np.exp(-q*tau) - K*np.exp(-r*tau), 0)
    return max(C, intrinsic)

# ------------------------
# CORRECTED Carr-Madan FFT
# ------------------------
def carr_madan_fft(tau, S0, v0, kappa, theta, sigma, rho, r, q, 
                   alpha=1.5, N=4096, eta=0.15, K_targets=None):
    """
    Compute call prices using Carr-Madan FFT method - CORRECTED
    
    Parameters:
    -----------
    tau : float
        Time to maturity
    S0 : float
        Initial stock price
    v0 : float
        Initial variance
    kappa, theta, sigma, rho : float
        Heston parameters
    r, q : float
        Risk-free rate and dividend yield
    alpha : float
        Damping factor (α > 0)
    N : int
        Number of FFT points (should be power of 2)
    eta : float
        Integration grid spacing
    K_targets : array-like, optional
        Target strike prices for interpolation
    
    Returns:
    --------
    dict with 'strikes', 'call_prices', 'k_grid', 'C_grid'
    """
    # Fundamental FFT relationship
    lmbda = 2*np.pi/(N*eta)  # log-strike spacing
    b = np.log(S0) - lmbda*N/2  # log-strike grid starts at b
    
    # Create log-strike grid
    ku = b + lmbda * np.arange(N)  # log-strikes
    
    # Frequency grid
    v = eta * np.arange(N)  # integration points
    
    # Simpson's rule weights (3/8 rule for better accuracy)
    weights = np.ones(N)
    weights[1:N-1:2] = 4  # odd indices
    weights[2:N-2:2] = 2  # even indices
    weights *= eta/3
    
    # Compute Ψ(v) values (Carr-Madan formula)
    psi = np.zeros(N, dtype=complex)
    
    for j in range(N):
        # Evaluate characteristic function at shifted argument
        u_complex = v[j] - (alpha + 1)*1j
        
        # Get characteristic function
        phi = heston_cf(u_complex, tau, S0, v0, kappa, theta, sigma, rho, r, q)
        
        # Denominator from Carr-Madan formula
        denom = alpha**2 + alpha - v[j]**2 + 1j*(2*alpha + 1)*v[j]
        
        # Ψ(v) = e^{-rT} * φ(v - (α+1)i) / denominator
        psi[j] = np.exp(-r*tau) * phi / denom
    
    # Apply Simpson's rule weights
    psi_weighted = psi * weights
    
    # Perform FFT (no shift needed - Carr-Madan uses standard FFT)
    # Note: FFT assumes summation from j=0 to N-1 of e^{-i*2π*j*k/N}
    fft_result = fft(psi_weighted)
    
    # Map FFT output to call prices
    # C(k) = e^{-αk}/π * Re[FFT{Ψ(v)}]
    C_grid = np.real(fft_result) * np.exp(-alpha * ku) / np.pi
    
    # Ensure non-negativity and apply intrinsic value floor
    C_grid = np.maximum(C_grid, 0)
    
    # Apply intrinsic value floor more carefully
    intrinsic_grid = np.maximum(S0*np.exp(-q*tau) - np.exp(ku)*np.exp(-r*tau), 0)
    C_grid = np.maximum(C_grid, intrinsic_grid)
    
    # Create strike grid for output
    K_grid = np.exp(ku)
    
    # Interpolate to target strikes if provided
    if K_targets is not None:
        k_targets = np.log(K_targets)
        
        # Create interpolator on log-strike space
        # Use cubic spline for smooth interpolation
        valid_mask = (k_targets >= ku.min()) & (k_targets <= ku.max())
        
        if np.any(valid_mask):
            # Sort for interpolation
            sort_idx = np.argsort(ku)
            ku_sorted = ku[sort_idx]
            C_sorted = C_grid[sort_idx]
            
            # Create cubic spline interpolator
            interpolator = CubicSpline(ku_sorted, C_sorted, extrapolate=False)
            
            # Initialize result array
            call_prices = np.zeros_like(K_targets)
            
            # Interpolate where valid
            k_valid = k_targets[valid_mask]
            C_valid = interpolator(k_valid)
            
            # For out-of-range strikes, use intrinsic value
            C_intrinsic = np.maximum(S0*np.exp(-q*tau) - K_targets[valid_mask]*np.exp(-r*tau), 0)
            C_valid = np.maximum(C_valid, C_intrinsic)
            
            call_prices[valid_mask] = C_valid
            
            # For invalid strikes, use intrinsic value
            call_prices[~valid_mask] = np.maximum(
                S0*np.exp(-q*tau) - K_targets[~valid_mask]*np.exp(-r*tau), 0
            )
        else:
            # All targets out of range, use intrinsic values
            call_prices = np.maximum(S0*np.exp(-q*tau) - K_targets*np.exp(-r*tau), 0)
    else:
        K_targets = K_grid
        call_prices = C_grid
    
    return {
        'strikes': K_targets,
        'call_prices': call_prices,
        'k_grid': ku,
        'C_grid': C_grid,
        'K_grid': K_grid
    }

# ------------------------
# Monte Carlo QE simulation (unchanged from your version)
# ------------------------
def Monte_Carlo(S0, V0, rho, theta, sigma, kappa, r, q, dt, T_steps, N_paths, 
                psi_thresh=1.5, gamma1=0.5, gamma2=0.5, Martingale_Correction=True, 
                _show_progress=True):
    """Monte Carlo simulation using Andersen's QE scheme"""
    E = np.exp(-kappa * dt)
    
    # Coefficients for discretization
    K0 = -(kappa * rho * theta) / sigma * dt
    K1 = (kappa * rho / sigma - 1 / 2) * gamma1 * dt - rho / sigma
    K2 = (kappa * rho / sigma - 1 / 2) * gamma2 * dt + rho / sigma
    K3 = (1 - rho ** 2) * gamma1 * dt
    K4 = (1 - rho ** 2) * gamma2 * dt
    
    A = K2 + 0.5 * K4
    
    if Martingale_Correction: 
        K0_star = np.empty(N_paths)

    # Quasi-Monte Carlo with Sobol sequences
    sobol_gen = qmc.Sobol(d=T_steps + 1)
    Uv = sobol_gen.random(n=N_paths).T
    Us = sobol_gen.random(n=N_paths).T
    Zv, Zs = norm.ppf(Uv), norm.ppf(Us)

    # Initialize arrays
    S = np.zeros((T_steps+1, N_paths))
    V = np.zeros((T_steps+1, N_paths))
    S[0] = np.log(S0)
    V[0] = V0

    # Time-stepping loop
    for t in trange(1, T_steps+1, desc="Simulating Paths", position=0, 
                    leave=False, disable=not _show_progress): 
        
        # Conditional moments of variance
        m = theta + (V[t - 1] - theta) * E
        s2 = (V[t - 1] * sigma**2 * E)/kappa * (1 - E) + (theta * sigma**2)/(2 * kappa)*(1 - E)**2
        psi = s2 / m ** 2

        # Split paths based on psi threshold
        idx = psi <= psi_thresh
        
        # Chi-square approximation for psi <= psi_thresh
        if np.any(idx):
            b = np.sqrt(2/psi[idx] - 1 + np.sqrt(2/psi[idx] * (2/psi[idx] - 1)))
            a = m[idx] / (1 + b**2)     
            V[t, idx] = a * (b + Zv[t, idx]) ** 2

        # Exponential approximation for psi > psi_thresh
        if np.any(~idx):
            p = (psi[~idx] - 1) / (psi[~idx] + 1)
            beta = (1 - p) / m[~idx]
            idx2 = (Uv[t, ~idx] <= p)
            V[t, ~idx] = np.where(idx2, 0, 1 / beta * np.log((1 - p) / (1 - Uv[t, ~idx])))
        
        # Martingale correction
        if Martingale_Correction:
            if np.any(idx):
                K0_star[idx] = (-(A * b**2 * a) / (1 - 2 * A * a)
                                + 0.5 * np.log(1 - 2 * A * a)
                                - (K1 + 0.5 * K3) * V[t - 1, idx])

            if np.any(~idx):
                K0_star[~idx] = (-np.log(p + (beta * (1 - p)) / (beta - A))
                                 - (K1 + 0.5 * K3) * V[t - 1, ~idx])
          
            # Update log-stock price
            S[t] = (S[t - 1]                      # previous log-price
                    + (r - q) * dt                # risk-neutral drift
                    + K0_star                     # martingale correction
                    + K1 * V[t - 1]               # variance contribution (old)
                    + K2 * V[t]                   # variance contribution (new)
                    + np.sqrt(K3 * V[t - 1] + K4 * V[t]) * Zs[t])  # stochastic shock
        else:
            # Without martingale correction
            S[t] = (S[t - 1]
                    + (r - q) * dt
                    + K0
                    + K1 * V[t - 1]
                    + K2 * V[t]
                    + np.sqrt(K3 * V[t - 1] + K4 * V[t]) * Zs[t])
    
    # Convert to prices
    S = np.exp(S).T
    V = V.T

    # Handle NaN values
    idx = np.isnan(S).sum(axis=1) == 0
    if idx.sum() < N_paths:
        print(f"Warning: {N_paths - idx.sum()} paths replaced due to NaNs")
        time_grid = np.arange(T_steps + 1) * dt
        S[~idx] = S0 * np.exp((r - q) * time_grid)
        V[~idx] = V0 * np.exp(-kappa * time_grid) + theta * (1 - np.exp(-kappa * time_grid))

    return S, V

# ------------------------
# MAIN EXECUTION
# ------------------------
def main():
    # Parameters from your project
    S0 = 100
    V0 = 0.04
    kappa = 1.5
    theta = 0.04
    sigma = 0.2
    rho = -0.7
    r = 0.05
    q = 0.0
    tau = 1.0

    K_grid = np.array([70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130])
    
    print("Heston Model Parameters:")
    print(f"S0 = {S0}, V0 = {V0}, kappa = {kappa}, theta = {theta}")
    print(f"sigma = {sigma}, rho = {rho}, r = {r}, q = {q}, tau = {tau}")
    print(f"Strikes: {K_grid}")
    print("-" * 80)
    
    # ------------------------
    # 1. Semi-closed pricing
    # ------------------------
    print("Computing semi-closed form prices...")
    semi_prices = []
    semi_times = []
    
    for K in K_grid:
        start = time.time()
        price = heston_semi_closed_call(K, tau, S0, V0, kappa, theta, 
                                        sigma, rho, r, q, U=200)  # Increased U for accuracy
        semi_prices.append(price)
        semi_times.append(time.time() - start)
    
    print(f"Semi-closed pricing complete. Average time per strike: {np.mean(semi_times):.4f}s")
    
    # ------------------------
    # 2. CORRECTED FFT pricing
    # ------------------------
    print("\nComputing CORRECTED FFT prices...")
    start = time.time()
    
    # Use parameters from Carr-Madan paper for better accuracy
    fft_result = carr_madan_fft(tau, S0, V0, kappa, theta, sigma, rho, 
                               r, q, alpha=1.5, N=4096, eta=0.15, K_targets=K_grid)
    
    fft_prices = fft_result['call_prices']
    fft_time = time.time() - start
    
    print(f"FFT pricing complete. Total time: {fft_time:.4f}s")
    
    # ------------------------
    # 3. Monte Carlo pricing
    # ------------------------
    print("\nRunning Monte Carlo simulation...")
    dt = 1/252  # Daily steps
    T_steps = int(tau / dt)
    N_paths = 50000  # Number of paths
    
    start = time.time()
    S_MC, V_MC = Monte_Carlo(S0, V0, rho, theta, sigma, kappa, r, q, 
                             dt, T_steps, N_paths, psi_thresh=1.5)
    MC_time = time.time() - start
    
    # Compute call prices and confidence intervals
    C_MC = np.zeros(len(K_grid))
    MC_std = np.zeros(len(K_grid))
    
    for i, K in enumerate(K_grid):
        payoffs = np.maximum(S_MC[:, -1] - K, 0)
        C_MC[i] = np.exp(-r*tau) * payoffs.mean()  # Discounting
        MC_std[i] = np.exp(-r*tau) * payoffs.std() / np.sqrt(N_paths)
    
    C_MC_CI_lower = C_MC - 1.96 * MC_std
    C_MC_CI_upper = C_MC + 1.96 * MC_std
    
    print(f"Monte Carlo complete. {N_paths} paths, {T_steps} steps.")
    print(f"Total simulation time: {MC_time:.2f}s")
    
    # ------------------------
    # REPORT RESULTS
    # ------------------------
    print("\n" + "=" * 80)
    print("HESTON MODEL PRICE COMPARISON (CORRECTED FFT)")
    print("=" * 80)
    print("\nStrike | Semi-Closed | FFT (Corrected) | MC Price ± 95% CI")
    print("-" * 75)
    
    for i, K in enumerate(K_grid):
        print(f"{K:6.2f} | {semi_prices[i]:11.4f} | {fft_prices[i]:14.4f} | "
              f"{C_MC[i]:10.4f} [{C_MC_CI_lower[i]:.4f},{C_MC_CI_upper[i]:.4f}]")
    
    # Compute error metrics
    semi_fft_diff = np.abs(np.array(semi_prices) - np.array(fft_prices))
    semi_mc_diff = np.abs(np.array(semi_prices) - C_MC)
    
    print(f"\nAverage absolute difference Semi-Closed vs FFT: {semi_fft_diff.mean():.6f}")
    print(f"Maximum absolute difference Semi-Closed vs FFT: {semi_fft_diff.max():.6f}")
    print(f"Average absolute difference Semi-Closed vs MC: {semi_mc_diff.mean():.6f}")
    
    print(f"\nTiming Summary:")
    print(f"Average Semi-Closed time per strike: {np.mean(semi_times):.4f}s")
    print(f"FFT total time for {len(K_grid)} strikes: {fft_time:.4f}s")
    print(f"Monte Carlo total time for {len(K_grid)} strikes: {MC_time:.2f}s")
    
    # ------------------------
    # COMPARISON METRICS
    # ------------------------
    semi_array = np.array(semi_prices)
    fft_array = np.array(fft_prices)
    mc_array = C_MC
    
    # Relative differences
    rel_diff_fft = 100 * semi_fft_diff / semi_array
    rel_diff_mc = 100 * semi_mc_diff / semi_array
    
    # RMSE
    rmse_fft = np.sqrt(np.mean((fft_array - semi_array)**2))
    rmse_mc = np.sqrt(np.mean((mc_array - semi_array)**2))
    
    print("\n" + "=" * 80)
    print("COMPARISON METRICS (Semi-Closed as Benchmark)")
    print("=" * 80)
    print(f"{'Metric':<25} {'FFT':>10} {'Monte Carlo':>15}")
    print("-"*55)
    print(f"{'Mean Abs Diff':<25} {semi_fft_diff.mean():>10.6f} {semi_mc_diff.mean():>15.6f}")
    print(f"{'Mean Rel Diff (%)':<25} {rel_diff_fft.mean():>10.4f} {rel_diff_mc.mean():>15.4f}")
    print(f"{'RMSE':<25} {rmse_fft:>10.6f} {rmse_mc:>15.6f}")
    print(f"{'Max Abs Diff':<25} {semi_fft_diff.max():>10.6f} {semi_mc_diff.max():>15.6f}")
    
    # ------------------------
    # VISUALIZATION
    # ------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Price Comparison
    ax = axes[0, 0]
    ax.plot(K_grid, semi_prices, 'b-', marker='o', linewidth=2, markersize=6, label='Semi-Closed')
    ax.plot(K_grid, fft_prices, 'r--', marker='s', linewidth=2, markersize=6, label='Carr-Madan FFT (Corrected)')
    ax.errorbar(K_grid, C_MC, yerr=1.96*MC_std, fmt='g-', marker='^', 
                linewidth=2, markersize=6, capsize=4, label='Monte Carlo ±95% CI')
    ax.set_xlabel('Strike K', fontsize=12)
    ax.set_ylabel('Call Price', fontsize=12)
    ax.set_title('Heston Call Prices Comparison (Corrected FFT)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Relative Errors
    ax = axes[0, 1]
    ax.plot(K_grid, rel_diff_fft, 'r--', marker='s', linewidth=2, markersize=6, 
            label='FFT vs Semi-Closed')
    ax.plot(K_grid, rel_diff_mc, 'g-', marker='^', linewidth=2, markersize=6, 
            label='MC vs Semi-Closed')
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax.set_xlabel('Strike K', fontsize=12)
    ax.set_ylabel('Relative Error (%)', fontsize=12)
    ax.set_title('Relative Pricing Errors', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 3: FFT Grid vs Interpolated
    ax = axes[1, 0]
    K_fft_grid = fft_result['K_grid']
    C_fft_grid = fft_result['C_grid']
    
    # Plot full FFT grid (subsampled for clarity)
    step = max(1, len(K_fft_grid) // 100)
    ax.plot(K_fft_grid[::step], C_fft_grid[::step], 'b-', alpha=0.5, linewidth=1, 
            label='FFT Grid (subsampled)')
    ax.plot(K_grid, fft_prices, 'ro', markersize=8, label='Interpolated Prices')
    ax.set_xlabel('Strike', fontsize=12)
    ax.set_ylabel('Call Price', fontsize=12)
    ax.set_title('FFT Grid vs Interpolated Prices', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([K_grid.min()*0.9, K_grid.max()*1.1])
    
    # Plot 4: Monte Carlo Paths
    ax = axes[1, 1]
    n_show_paths = min(20, N_paths)
    time_grid = np.arange(T_steps + 1) * dt
    
    for i in range(n_show_paths):
        ax.plot(time_grid, S_MC[i], color='gray', alpha=0.3, linewidth=0.5)
    
    ax.plot(time_grid, S_MC.mean(axis=0), 'b-', linewidth=2, label='MC Mean Price')
    ax.plot(time_grid, S0*np.exp((r-q)*time_grid), 'r--', linewidth=2, 
            label=f'Forward Price: S0*exp((r-q)t)')
    
    ax.set_xlabel('Time (years)', fontsize=12)
    ax.set_ylabel('Stock Price', fontsize=12)
    ax.set_title(f'Monte Carlo Paths (First {n_show_paths} paths)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return {
        'semi_prices': semi_prices,
        'fft_prices': fft_prices,
        'mc_prices': C_MC,
        'mc_ci': (C_MC_CI_lower, C_MC_CI_upper),
        'errors': {
            'fft_abs': semi_fft_diff,
            'fft_rel': rel_diff_fft,
            'mc_abs': semi_mc_diff,
            'mc_rel': rel_diff_mc
        }
    }

if __name__ == "__main__":
    results = main()