import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
from scipy.stats import linregress ###

#Datensatz
data = np.loadtxt("mosfetsweep_1_roomtmp.txt")
gate_voltage = data[:, 0]
differential_sourcedrain_current = data[:, 1]

#Integral
cumulative_integral = integrate.cumulative_trapezoid(
    differential_sourcedrain_current,
    gate_voltage,
    initial=0
)

#Wurzel von Drain Strom
sqrt_current = np.sqrt(np.maximum(cumulative_integral, 0)) 

#Linearer Fit Intervall
start_idx = np.argmax(gate_voltage > 2.5)  
end_idx = np.argmax(gate_voltage > 3.3)   
if end_idx == 0:
    end_idx = len(gate_voltage) - 1 

slope, intercept, r_value, p_value, std_err = linregress(gate_voltage[start_idx:end_idx], sqrt_current[start_idx:end_idx])

V_th = -intercept / slope 
print(f"Threshold Voltage (V_th): {V_th:.3f} V")

plt.figure(figsize=(10, 8)) 

plt.subplot(2, 1, 1) 
plt.plot(gate_voltage, differential_sourcedrain_current, label="Differentieller Strom") 
plt.plot(gate_voltage, cumulative_integral, "r-", label="Drain Strom (I_D)") 
plt.xlabel("Gate-Spannung [V]") 
plt.ylabel("Strom") 
plt.title("MOSFET Sweep bei Raumtemperatur") 
plt.grid(True) 
plt.legend() 

plt.subplot(2, 1, 2) 
plt.plot(gate_voltage, sqrt_current, label="sqrt(I_D)") 

fit_line = slope * gate_voltage[start_idx:end_idx] + intercept 
plt.plot(gate_voltage[start_idx:end_idx], fit_line, "k--", label="Linearer Fit") 
plt.axvline(V_th, color="green", linestyle="--", label=f"V_th = {V_th:.3f} V") 
plt.xlabel("Gate Spannung [V]") 
plt.ylabel("sqrt(I_D)") 
plt.title("Bestimmung der Schwellenspannung") 
plt.grid(True) 
plt.legend() 
plt.tight_layout() 

plt.show()
