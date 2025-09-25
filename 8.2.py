import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumtrapz
from scipy.ndimage import gaussian_filter1d

files = ["2komma3V.txt", "2komma5V.txt", "2komma7V.txt",
         "2komma9V.txt", "3komma1V.txt", "3komma3V.txt"]

vg_values = []
vd_sat_values = []

plt.figure(figsize=(12, 8))

for i, file in enumerate(files):
    print(f"Processing file {i+1}: {file}") 
    
    data = np.loadtxt(file)
    U = data[:,0]  
    g = data[:,1]  
    
    I = cumtrapz(g, U, initial=0)  
    Vg = float(file.replace("komma", ".").replace("V.txt",""))
    
    vg_values.append(Vg)
    g_smooth = gaussian_filter1d(g, sigma=1)
    
    max_g = np.max(g_smooth)
    saturation_threshold = 0.15 * max_g
    
    below_threshold = g_smooth < saturation_threshold
    
    if np.any(below_threshold):
        for j in range(len(below_threshold) - 2):
            if below_threshold[j] and below_threshold[j+1] and below_threshold[j+2]:
                sat_idx = j
                vd_sat = U[sat_idx]
                break
        else:
            sat_idx = np.where(below_threshold)[0][0]
            vd_sat = U[sat_idx]
    else:
        peak_idx = np.argmax(g_smooth)
        if peak_idx < len(g_smooth) - 5:
            sat_idx = peak_idx + np.argmin(g_smooth[peak_idx:])
            vd_sat = U[sat_idx]
        else:
            sat_idx = len(U) // 2
            vd_sat = U[sat_idx]
    
    vd_sat_values.append(vd_sat)
    
    subplot_num = i + 1
    print(f"Creating subplot {subplot_num}") 
    plt.subplot(2, 3, subplot_num)
    plt.plot(U, I, 'b-', linewidth=2)
    plt.axvline(x=vd_sat, color='r', linestyle='--', linewidth=2)
    plt.title(f"VG = {Vg} V, VD,sat = {vd_sat:.3f} V")
    plt.xlabel(r"$V_{DS}$ [V]")
    plt.ylabel(r"$I_{DS}$ [A]")
    plt.grid(True)

plt.tight_layout()
plt.show()

print("VG values:", vg_values)
print("VD,sat values:", vd_sat_values)