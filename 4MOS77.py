import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate 

q = 1.602e-19 
C_ox = 2.302e-7 
W_over_L = 1000.0 
V_drainvoltage = 0.1

data_77K = np.loadtxt("mosfetsweep_1_77K.txt") 
gate_voltage_77K = data_77K[:, 0]
differential_sourcedrain_current_77K = data_77K[:, 1]
I_SD_77K = integrate.cumulative_trapezoid(differential_sourcedrain_current_77K, gate_voltage_77K, initial=0) 

V_T_77K = 3.014 

n_s_77K = C_ox * (gate_voltage_77K - V_T_77K) / q 

mu_eff_77K = np.zeros_like(I_SD_77K) 
for i in range(len(gate_voltage_77K)): 
    if gate_voltage_77K[i] > V_T_77K: 
        mu_eff_77K[i] = (I_SD_77K[i] / V_drainvoltage) / (W_over_L * C_ox * (gate_voltage_77K[i] - V_T_77K))

valid_77K = (gate_voltage_77K > V_T_77K) & (n_s_77K > 0) & (mu_eff_77K > 0) 

plt.figure(figsize=(10, 6)) 
plt.plot(n_s_77K[valid_77K] / 1e12, mu_eff_77K[valid_77K], label="µ_eff bei 77 K")
plt.xlabel("n_s (10^12 cm^-2)")
plt.ylabel("µ_eff (cm^2/V·s)")
plt.title("Effektive Beweglichkeit vs. Ladungsträgerdichte bei 77 K")
plt.grid(True) 
plt.legend() 
plt.show() 