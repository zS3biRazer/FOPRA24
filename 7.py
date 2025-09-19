import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumtrapz

files = ["2komma3V.txt", "2komma5V.txt", "2komma7V.txt", 
         "2komma9V.txt", "3komma1V.txt", "3komma3V.txt"]

plt.figure(figsize=(8,6))

for file in files:
    data = np.loadtxt(file)
    U = data[:,0]
    g = data[:,1] 
    

    I = cumtrapz(g, U, initial=0) 
    
    # Gate Spannung aus Dateiname
    Vg = file.replace("komma", ".").replace("V.txt","")
    
    plt.plot(U, I, label=f"Vg = {Vg} V")  # Ampere

plt.xlabel(r"$U_{SD}$ [V]")
plt.ylabel(r"$I_{SD}$ [A]")
plt.title("Nummer 7")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
