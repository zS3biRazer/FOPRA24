import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate 


q = 1.602e-19
C_ox = 2.302e-7  
W_over_L = 1000.0 
V_DS = 0.1 


data_300K = np.loadtxt("mosfetsweep_1_roomtmp.txt") 
gate_voltage_300K = data_300K[:, 0]
differential_sourcedrain_current_300K = data_300K[:, 1]
I_SD_300K = integrate.cumulative_trapezoid(differential_sourcedrain_current_300K, gate_voltage_300K, initial=0) 


V_T_300K = 2.256 


n_s_300K = C_ox * (gate_voltage_300K - V_T_300K) / q 


mu_eff_300K = np.zeros_like(I_SD_300K) 
for i in range(len(gate_voltage_300K)): 
    if gate_voltage_300K[i] > V_T_300K: 
        mu_eff_300K[i] = (I_SD_300K[i] / V_DS) / (W_over_L * C_ox * (gate_voltage_300K[i] - V_T_300K)) 


valid_300K = (gate_voltage_300K > V_T_300K) & (n_s_300K > 0) & (mu_eff_300K > 0) 

plt.figure(figsize=(10, 6)) 
plt.plot(n_s_300K[valid_300K] / 1e12, mu_eff_300K[valid_300K], label="µ_eff bei Raumtemperatur") 
plt.xlabel("n_s (10^12 cm^-2)") 
plt.ylabel("µ_eff (cm^2/V·s)") 
plt.title("Effektive Beweglichkeit vs. Ladungsträgerdichte bei Raumtemperatur") 
plt.grid(True) 
plt.legend() 
plt.show() 