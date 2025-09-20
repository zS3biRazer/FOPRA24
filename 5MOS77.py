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

plt.plot(n_s_77K[valid_77K], mu_eff_77K[valid_77K], label=r'$\mu_{eff}$ 77K')
plt.plot(n_s_77K[valid_77K], mu_FE_77K[valid_77K], '--', label=r'$\mu_{FE}$ 77K')
plt.xlabel(r'$n_s$ [m$^{-2}$]')
plt.ylabel(r'$\mu$ [m$^2$/Vs]')
plt.legend()
plt.show()
