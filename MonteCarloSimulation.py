import numpy as np
import scipy.stats as stats
from scipy.special import gamma
from scipy.optimize import fsolve
import random
import time as tm
import matplotlib.pyplot as plt

from COMBINEDMAIN import evaluate_failure_load 

start_time = tm.time()

# ============================================================================
#  Weibull Shape (k) and Scale (lambda)
# ============================================================================
def get_weibull_params(mean, cov):
    def cov_eq(k):
        return np.sqrt(gamma(1.0 + 2.0/k) / (gamma(1.0 + 1.0/k)**2) - 1.0) - cov
    k_guess = 1.2 / cov
    k = fsolve(cov_eq, k_guess)[0]
    lam = mean / gamma(1.0 + 1.0/k)
    return k, lam

# ============================================================================
# PART 1: MONTE CARLO RANDOM SAMPLING
# ======================================================

N_mcs = 15000

print(f"Generating {N_mcs:,} Direct Monte Carlo samples")
seed_value = 42  
random.seed(seed_value)
np.random.seed(seed_value)

# --- ELASTIC PROPERTIES (Normal Distribution) ---
mcs_e1   = 139.4e3
mcs_e2   = 7.65e3
mcs_pr12 = 0.29


mcs_pr13 = 0.29
mcs_pr23 = 0.49
mcs_g12  = 4.35e3
mcs_g13  = 4.35e3
mcs_g23  = 1.02e3
alfa = np.array([0,90,90,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,90,90,0])


# --- STRENGTH PROPERTIES (Normal Distribution) ---
mcs_Xt = stats.norm(loc=1.537e3, scale=1.537e3 * 0.021).rvs(N_mcs)
mcs_Xc = stats.norm(loc=1.722e3, scale=1.722e3 * 0.021).rvs(N_mcs)
mcs_Yt = stats.norm(loc=42.7, scale=42.7 * 0.063).rvs(N_mcs)
mcs_Yc = stats.norm(loc=213.95, scale=213.95 * 0.063).rvs(N_mcs)
mcs_R  = stats.norm(loc=79.67, scale=79.67 * 0.057).rvs(N_mcs)
mcs_S  = stats.norm(loc=102.42, scale=102.42 * 0.057).rvs(N_mcs)
mcs_T  = stats.norm(loc=102.42, scale=102.42 * 0.057).rvs(N_mcs)

# ============================================================================
# PART 2: DIRECT FEA EVALUATION LOOP 
# ============================================================================
failure_loads = np.zeros(N_mcs)

# For tracking arrays for convergence check
conv_steps = []
conv_means = []
conv_stds = []

print(f"\nStarting Direct FEA Solver Loop")

for i in range(N_mcs):
    
    
    
    result = evaluate_failure_load(
        mcs_e1,     # e1 
        mcs_e2,     # e2 
        mcs_pr12,   # pr12 
        mcs_pr13,   # pr13      
        mcs_pr23,   # pr23        
        mcs_g12,    # g12 
        mcs_g13,    # g13      
        mcs_g23,    # g23       
        mcs_Xt[i],     # Xt (Random)
        mcs_Xc[i],     # Xc (Random)    
        mcs_Yt[i],     # Yt (Random)
        mcs_Yc[i],     # Yc (Random)    
        mcs_R[i],      # R (Random)
        mcs_S[i],      # S (Random)    
        mcs_T[i],      # T (Random)
        alfa,     # Alfa (randomized independently for each ply)
    )
    
    # Safety net
    if result is None:
        print(f"Warning: Run {i+1}/{N_mcs} failed to solve. Assigning NaN.")
        failure_loads[i] = np.nan
        continue
    
    loadvalue, MaxFITsaiWu = result
    
    # Convert potential array/matrix return values into a clean Python float scalar
    scalar_load = float(np.ravel(loadvalue)[0])
    failure_loads[i] = scalar_load
    
    # Record convergence metrics every 100 simulations 
    if (i + 1) >= 30 and (i + 1) % 100 == 0:
       valid_subset = failure_loads[:i+1]
       valid_subset = valid_subset[~np.isnan(valid_subset)]

       if len(valid_subset) > 0:
            conv_steps.append(i + 1)
            conv_means.append(np.mean(valid_subset))
            conv_stds.append(np.std(valid_subset))
    
    # Progress tracking
    if (i + 1) % 100 == 0 or (i + 1) == N_mcs:
        print(f"Completed {i+1}/{N_mcs} | Capacity: {scalar_load:.8f} mpa | MaxFITsaiwu:{MaxFITsaiWu:8f}")

# Cleaning out failed runs from the array
failure_loads = failure_loads[~np.isnan(failure_loads)]
N_successful = len(failure_loads)
print(f"\nSuccessfully completed {N_successful} out of {N_mcs} simulations.")

# ============================================================================
# PART 3: STATISTICAL DISTRIBUTION FITS
# ============================================================================
print("\n" + "="*50)
print(" MONTE CARLO RESULTS ")
print("="*50)

mean_capacity = np.mean(failure_loads)
std_capacity = np.std(failure_loads)
cov_capacity = std_capacity / mean_capacity

print(f'mean failure load = {mean_capacity:.8e} mpa')
print(f'standard deviation of load = {std_capacity:.8e} mpa')
print(f'coefficient of variation (COV) = {cov_capacity:.8f}')
print("="*50)

mu_norm, std_norm = stats.norm.fit(failure_loads)

# Lognormal fit parameters
shape_log, loc_log, scale_log = stats.lognorm.fit(failure_loads, floc=0)
mean_log10 = np.log(scale_log) / np.log(10)
std_log10 = shape_log / np.log(10)    
# Weibull fit parameters
shape_weib, loc_weib, scale_weib = stats.weibull_min.fit(failure_loads, floc=0)

print(f"\nFitted Parameters:")
print(f"Normal     -> Mean (μ): {mu_norm:.8f}, Std (σ): {std_norm:.8f}")
print(f"Lognormal  -> Mean (ln p): {mean_log10:.8f}, Std (ln p): {std_log10 :.8f} (Scale: {scale_log:.8f})")
print(f"Weibull    -> Shape parameter (k): {shape_weib:.8f}, Scale parameter (λ): {scale_weib:.8f}")

# ============================================================================
# PART 4: VECTORIZED DESIGN LOAD EVALUATION 
# ============================================================================
min_load = np.min(failure_loads)
max_load = np.max(failure_loads)

print(f"\nGenerating design load evaluation range from min capacity ({min_load:.5f}) to max capacity ({max_load:.5f})")
design_loads = np.linspace(1000,1600, 16)

p_failures_emp = np.mean(failure_loads[:, None] <= design_loads, axis=0)
reliabilities_emp = 1.0 - p_failures_emp

p_failures_norm = stats.norm.cdf(design_loads, mu_norm, std_norm)
reliabilities_norm = 1.0 - p_failures_norm

p_failures_log = stats.lognorm.cdf(design_loads, shape_log, loc=loc_log, scale=scale_log)
reliabilities_log = 1.0 - p_failures_log

p_failures_weib = stats.weibull_min.cdf(design_loads, shape_weib, loc=loc_weib, scale=scale_weib)
reliabilities_weib = 1.0 - p_failures_weib
print(f"\n{'Design Load':<11} | {'Empirical Pf':<13} | {'Normal Pf':<13} | {'Lognorm Pf':<13} | {'Weibull Pf':<13}")
print("-" * 75)
for idx in range(len(design_loads)):
    print(f"{design_loads[idx]:<11.4f} | {p_failures_emp[idx]:<13.5g} | {p_failures_norm[idx]:<13.5g} | {p_failures_log[idx]:<13.5g} | {p_failures_weib[idx]:<13.5g}")
print(f"\n{'Design Load':<11} | {'Empirical Rel':<13} | {'Normal Rel':<13} | {'Lognorm Rel':<13} | {'Weibull Rel':<13}")
print("-" * 75)
for idx in range(len(design_loads)):
    print(f"{design_loads[idx]:<11.5f} | {reliabilities_emp[idx]:<13.5g} | {reliabilities_norm[idx]:<13.5g} | {reliabilities_log[idx]:<13.5g} | {reliabilities_weib[idx]:<13.5g}")
target_load = 1175.0

# 1. Empirical reliability from Monte Carlo failure_loads
pf_emp_1175 = np.mean(failure_loads <= target_load)
rel_emp_1175 = 1.0 - pf_emp_1175

# 2. Parametric reliabilities from fitted distributions
pf_norm_1175 = stats.norm.cdf(target_load, loc=mu_norm, scale=std_norm)
rel_norm_1175 = 1.0 - pf_norm_1175

pf_log_1175 = stats.lognorm.cdf(
    target_load, shape_log, loc=loc_log, scale=scale_log
)
rel_log_1175 = 1.0 - pf_log_1175

pf_weib_1175 = stats.weibull_min.cdf(
    target_load, shape_weib, loc=loc_weib, scale=scale_weib
)
rel_weib_1175 = 1.0 - pf_weib_1175

print(f"\nReliability at Design Load = {target_load}:")
print(f"  Empirical Reliability : {rel_emp_1175:.6f}  (Pf = {pf_emp_1175:.6f})")
print(f"  Normal Reliability    : {rel_norm_1175:.6f}  (Pf = {pf_norm_1175:.6f})")
print(f"  Lognormal Reliability : {rel_log_1175:.6f}  (Pf = {pf_log_1175:.6f})")
print(f"  Weibull Reliability   : {rel_weib_1175:.6f}  (Pf = {pf_weib_1175:.6f})")


# ============================================================================
# PART 6: CONVERGENCE PLOT (MEAN & STANDARD DEVIATION)
# ============================================================================
print("Generating Convergence Plot")

fig, ax1 = plt.subplots(figsize=(10, 6))

color = 'royalblue'
ax1.set_xlabel('Number of Simulations (N)', fontsize=12)
ax1.set_ylabel('Mean Failure Load (MPa)', color=color, fontsize=12)
ax1.plot(conv_steps, conv_means, color=color, linewidth=2, label='Mean')
ax1.tick_params(axis='y', labelcolor=color)
ax1.grid(True, linestyle=':', alpha=0.7)

ax2 = ax1.twinx()  
color = 'crimson'
ax2.set_ylabel('Standard Deviation (MPa)', color=color, fontsize=12)
ax2.plot(conv_steps, conv_stds, color=color, linestyle='--', linewidth=2, label='Standard Deviation')
ax2.tick_params(axis='y', labelcolor=color)

plt.title('Monte Carlo Statistical Convergence Study', fontsize=14)
fig.tight_layout()
plt.savefig('MCS_Convergence_Plot.png', dpi=300)
plt.close()

print("Plots saved successfully.")

np.savetxt("Monte_Carlo_Failure_Loads.csv", failure_loads, delimiter=",", header="Failure_Loads", comments="")
print("Failure Loads saved as 'Monte_Carlo_Failure_Loads.csv'")

end_time = tm.time()
print(f"\nTotal Execution Time: {(end_time - start_time) / 60:.2f} minutes")