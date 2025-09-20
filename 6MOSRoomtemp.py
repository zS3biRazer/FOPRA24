import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate

q = 1.602e-19
C_ox = 2.302e-7   # F/m^2
W = 0.0001        # m
L = 0.0000001     # m
V_drainvoltage = 0.1  # V

data_RMT = np.loadtxt("mosfetsweep_1_roomtmp.txt")
gate_voltage_RMT = data_RMT[:, 0]
differential_sourcedrain_current_RMT = data_RMT[:, 1]

I_SD_RMT = integrate.cumulative_trapezoid(
    differential_sourcedrain_current_RMT, gate_voltage_RMT, initial=0
)

#Threshold Voltage
V_T_RMT = 2.256

n_s_RMT = C_ox * (gate_voltage_RMT - V_T_RMT) / q

mu_eff_RMT = np.zeros_like(I_SD_RMT)
for i in range(len(gate_voltage_RMT)):
    if gate_voltage_RMT[i] > V_T_RMT:
        mu_eff_RMT[i] = (I_SD_RMT[i] / V_drainvoltage) / (
            (W / L) * C_ox * (gate_voltage_RMT[i] - V_T_RMT)
        )



dISD_dns = np.gradient(I_SD_RMT, n_s_RMT) # numerisch Ableitung dI/dn_s

mu_FE_RMT = (L / (W * q * V_drainvoltage)) * dISD_dns

valid_RMT = (gate_voltage_RMT > V_T_RMT) & (n_s_RMT > 0) & (mu_eff_RMT > 0) & (mu_FE_RMT > 0)



#Bereich eingeschränkt da der Bereich komisch ist
n_s_min = 0.1e13  #0.1* 10^13 m^-2
n_s_max = 0.3e13  #0.3 * 10^13 m^-2

interval_mask = (n_s_RMT >= n_s_min) & (n_s_RMT <= n_s_max)

combined_mask = valid_RMT & interval_mask

if np.any(combined_mask):
    idx_max = np.argmax(mu_eff_RMT[combined_mask])
    mu_eff_max = mu_eff_RMT[combined_mask][idx_max]
    ns_at_max = n_s_RMT[combined_mask][idx_max]

    print(f"Maximum µ_eff im Intervall [{n_s_min:.1e}, {n_s_max:.1e}] m^-2:")
    print(f"µ_eff = {mu_eff_max:.3f} m^2/Vs bei ns = {ns_at_max:.2e} m^-2")
else: print("kein Maximum")