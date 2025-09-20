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

plt.plot(n_s_RMT[valid_RMT], mu_eff_RMT[valid_RMT], label=r'$\mu_{eff}$ RMT')
plt.plot(n_s_RMT[valid_RMT], mu_FE_RMT[valid_RMT], '--', label=r'$\mu_{FE}$ RMT')
plt.xlabel(r'$n_s$ [m$^{-2}$]')
plt.ylabel(r'$\mu$ [m$^2$/Vs]')
plt.legend()
plt.show()