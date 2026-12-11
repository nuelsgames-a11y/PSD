import os
import numpy as np
import matplotlib.pyplot as plt

FS = 32000.0
FAULT_FILE = "data/fault_or_025hp_072mm_1.txt"
NORMAL_FILE = "data/normal_025hp_sinal2_2.txt"
OUT_FIG = "figures/fig1_time_domain.png"

os.makedirs("figures", exist_ok=True)
x_fault = np.loadtxt(FAULT_FILE)
x_norm = np.loadtxt(NORMAL_FILE)

N = len(x_fault)
t = np.arange(N) / FS
print("=== BAGIAN 1: KARAKTERISASI AKUISISI DATA ===")
print(f"Jumlah Sampel (N)          : {N} sampel")
print(f"Frekuensi Sampling (fs)    : {FS:.1f} Hz")
print(f"Durasi Perekaman (T)       : {N / FS:.3f} detik")
print(f"Frekuensi Nyquist (fs/2)   : {FS / 2.0:.1f} Hz")
print(f"Resolusi Frekuensi (fs/N)  : {FS / N:.4f} Hz")
print(f"Fault Peak-to-Peak         : {np.ptp(x_fault):.4f} (RMS: {np.sqrt(np.mean(x_fault**2)):.4f})")
print(f"Normal Peak-to-Peak        : {np.ptp(x_norm):.4f} (RMS: {np.sqrt(np.mean(x_norm**2)):.4f})")

fig, axes = plt.subplots(2, 1, figsize=(12, 7), dpi=200)
axes[0].plot(t, x_fault, color="#d62728", linewidth=0.5, alpha=0.85, label="OR Fault 0.72 mm (0.25 Hp)")
axes[0].plot(t, x_norm, color="#1f77b4", linewidth=0.5, alpha=0.75, label="Normal Baseline (0.25 Hp)")
axes[0].set_title("Perbandingan Sinyal Getaran Domain Waktu Penuh (N = 32.000, fs = 32 kHz)")
axes[0].set_xlabel("Waktu (detik)")
axes[0].set_ylabel("Amplitudo Getaran (g / V)")
axes[0].legend(loc="upper right")
axes[0].grid(True, linestyle=":", alpha=0.6)

zoom_n = 1600
t_zoom = t[:zoom_n] * 1000.0
axes[1].plot(t_zoom, x_fault[:zoom_n], color="#d62728", linewidth=0.9, label="OR Fault 0.72 mm (Impuls Periodik)")
axes[1].plot(t_zoom, x_norm[:zoom_n], color="#1f77b4", linewidth=0.8, alpha=0.8, label="Normal Baseline")
thresh = 3.5 * np.std(x_fault[:zoom_n])
peaks_idx = np.where(np.abs(x_fault[:zoom_n]) > thresh)[0]
axes[1].scatter(t_zoom[peaks_idx], x_fault[peaks_idx], color="black", s=18, zorder=5, label="Lonjakan Impulsif Cacat (>3.5σ)")
axes[1].set_title("Zoom Segmen Awal (0 - 50 ms): Identifikasi Impuls Tumbukan & Derau Latar")
axes[1].set_xlabel("Waktu (ms)")
axes[1].set_ylabel("Amplitudo Getaran (g / V)")
axes[1].legend(loc="upper right")
axes[1].grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig(OUT_FIG, dpi=200)
print(f"Grafik tersimpan di: {OUT_FIG}\n")
