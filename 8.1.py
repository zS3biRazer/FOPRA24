import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumtrapz
from scipy.ndimage import gaussian_filter1d

files = ["2komma3V.txt", "2komma5V.txt", "2komma7V.txt",
         "2komma9V.txt", "3komma1V.txt", "3komma3V.txt"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

vg_values = []
vd_sat_values = []
for file in files:
    data = np.loadtxt(file)
    U = data[:,0] 
    g = data[:,1]  
    
    I = cumtrapz(g, U, initial=0)  
    
    Vg = float(file.replace("komma", ".").replace("V.txt",""))
    vg_values.append(Vg)
    
    ax1.plot(U, I, 'o-', label=f"VG = {Vg} V", markersize=3)
    
    I_smooth = gaussian_filter1d(I, sigma=2)
    dI_dU = np.gradient(I_smooth, U)
    
    ax2.plot(U, dI_dU, 'o-', label=f"VG = {Vg} V", markersize=3)

ax1.set_xlabel(r"$V_{DS}$ [V]")
ax1.set_ylabel(r"$I_{DS}$ [A]")
ax1.set_title("MOSFET I-V (Integriert)")
ax1.legend()
ax1.grid(True)
ax2.set_xlabel(r"$V_{DS}$ [V]")
ax2.set_ylabel(r"$dI_{DS}/dV_{DS}$ [S]")
ax2.set_title("Transconductance (dI/dV Ableitung)")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

print(f"Gate voltages: {vg_values}")







