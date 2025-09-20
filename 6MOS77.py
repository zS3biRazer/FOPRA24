import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate

q = 1.602e-19
C_ox = 2.302e-7   # F/m^2
W = 0.0001        # m
L = 0.0000001     # m
V_drainvoltage = 0.1  # V

data_77K = np.loadtxt("mosfetsweep_1_77K.txt")
gate_voltage_77K = data_77K[:, 0]
differential_sourcedrain_current_77K = data_77K[:, 1]

I_SD_77K = integrate.cumulative_trapezoid(
    differential_sourcedrain_current_77K, gate_voltage_77K, initial=0
)

V_T_77K = 3.014

n_s_77K = C_ox * (gate_voltage_77K - V_T_77K) / q

mu_eff_77K = np.zeros_like(I_SD_77K)
for i in range(len(gate_voltage_77K)):
    if gate_voltage_77K[i] > V_T_77K:
        mu_eff_77K[i] = (I_SD_77K[i] / V_drainvoltage) / (
            (W / L) * C_ox * (gate_voltage_77K[i] - V_T_77K)
        )

dISD_dns = np.gradient(I_SD_77K, n_s_77K)

mu_FE_77K = (L / (W * q * V_drainvoltage)) * dISD_dns

valid_77K = (gate_voltage_77K > V_T_77K) & (n_s_77K > 0) & (mu_eff_77K > 0) & (mu_FE_77K > 0)



#Bereich eingeschränkt da der Bereich komisch ist
n_s_min = 0.1e13  #0.1* 10^13 m^-2
n_s_max = 0.3e13  #0.3 * 10^13 m^-2

interval_mask = (n_s_77K >= n_s_min) & (n_s_77K <= n_s_max)

combined_mask = valid_77K & interval_mask

if np.any(combined_mask):
    idx_max = np.argmax(mu_eff_77K[combined_mask])
    mu_eff_max = mu_eff_77K[combined_mask][idx_max]
    ns_at_max = n_s_77K[combined_mask][idx_max]

    print(f"Maximum µ_eff im Intervall [{n_s_min:.1e}, {n_s_max:.1e}] m^-2:")
    print(f"µ_eff = {mu_eff_max:.3f} m^2/Vs bei ns = {ns_at_max:.2e} m^-2")
else: print("kein Maximum")

