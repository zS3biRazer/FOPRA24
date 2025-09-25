import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumtrapz
from scipy.ndimage import gaussian_filter1d

def analyze_vdsat_vs_vg():
    files = ["2komma3V.txt", "2komma5V.txt", "2komma7V.txt",
             "2komma9V.txt", "3komma1V.txt", "3komma3V.txt"]
    
    vg_values = []
    vd_sat_values = []
    
    for file in files:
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
    
    return np.array(vg_values), np.array(vd_sat_values)

vg_array, vd_sat_array = analyze_vdsat_vs_vg()

plt.figure(figsize=(8, 6))

plt.plot(vg_array, vd_sat_array, 'bo', markersize=8, label='Gemessene VD,sat')

linear_coeffs = np.polyfit(vg_array, vd_sat_array, 1)
linear_fit = np.poly1d(linear_coeffs)
vg_fit = np.linspace(np.min(vg_array), np.max(vg_array), 100)
plt.plot(vg_fit, linear_fit(vg_fit), 'r--', linewidth=2, 
         label=f'Linear: {linear_coeffs[0]:.3f}·VG + {linear_coeffs[1]:.3f}')

quad_coeffs = np.polyfit(vg_array, vd_sat_array, 2)
quad_fit = np.poly1d(quad_coeffs)
plt.plot(vg_fit, quad_fit(vg_fit), 'g-', linewidth=2, 
         label=f'Quadratisch: {quad_coeffs[0]:.3f}·VG² + {quad_coeffs[1]:.3f}·VG + {quad_coeffs[2]:.3f}')

plt.xlabel(r"$V_G$ [V]")
plt.ylabel(r"$V_{D,sat}$ [V]")
plt.legend()
plt.grid(True)
plt.show()


