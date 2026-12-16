import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

FS = 12000.0
N_FULL = 32000
FAULT_MAT = "data/130.mat"
NORMAL_MAT = "data/97.mat"
OUT_FIG = "figures/fig1_time_domain.png"

os.makedirs("figures", exist_ok=True)

def load_cwru_signal(mat_path, var_name, max_samples=None):
    mat = loadmat(mat_path)
    sig = mat[var_name].ravel().astype(np.float64)
    if max_samples is not None:
        sig = sig[:max_samples]
    return sig

x_fault = load_cwru_signal(FAULT_MAT, "X130_DE_time", N_FULL)
x_norm = load_cwru_signal(NORMAL_MAT, "X097_DE_time", N_FULL)

N = len(x_fault)
t = np.arange(N) / FS
f_nyquist = FS / 2.0
delta_f = FS / N

print("=== BAGIAN 1: KARAKTERISASI AKUISISI DATA (CWRU 130.mat vs 97.mat) ===")
print(f"Jumlah Sampel (N)          : {N} sampel")
print(f"Frekuensi Sampling (fs)    : {FS:.1f} Hz")
print(f"Durasi Perekaman (T)       : {N / FS:.4f} detik")
print(f"Frekuensi Nyquist (fs/2)   : {f_nyquist:.1f} Hz")
print(f"Resolusi Frekuensi (fs/N)  : {delta_f:.4f} Hz")
print(f"ORF Peak-to-Peak           : {np.ptp(x_fault):.4f} g (RMS: {np.sqrt(np.mean(x_fault**2)):.4f} g)")
print(f"Normal Peak-to-Peak        : {np.ptp(x_norm):.4f} g (RMS: {np.sqrt(np.mean(x_norm**2)):.4f} g)")

fig, axes = plt.subplots(2, 1, figsize=(12, 7), dpi=200)

# Subplot 1: Sinyal penuh (2.667 detik pada fs = 12 kHz)
axes[0].plot(t, x_fault, color="#d62728", linewidth=0.5, alpha=0.85, label="CWRU 130.mat ORF 0.007\" (0 HP, 1797 RPM)")
axes[0].plot(t, x_norm, color="#1f77b4", linewidth=0.5, alpha=0.75, label="CWRU 97.mat Normal Baseline (0 HP, 1797 RPM)")
axes[0].set_title("Perbandingan Sinyal Getaran Domain Waktu Penuh (N = 32.000, fs = 12 kHz)")
axes[0].set_xlabel("Waktu (detik)")
axes[0].set_ylabel("Akselerasi (g)")
axes[0].legend(loc="upper right")
axes[0].grid(True, linestyle=":", alpha=0.6)

# Subplot 2: Zoom 0 - 50 ms (600 sampel pada fs = 12 kHz, mencakup ~5.4 siklus BPFO 107.36 Hz)
zoom_n = 600
t_zoom = t[:zoom_n] * 1000.0
axes[1].plot(t_zoom, x_fault[:zoom_n], color="#d62728", linewidth=0.9, label="CWRU 130.mat ORF (Impuls Periodik)")
axes[1].plot(t_zoom, x_norm[:zoom_n], color="#1f77b4", linewidth=0.8, alpha=0.8, label="CWRU 97.mat Normal Baseline")

thresh = 3.0 * np.std(x_fault[:zoom_n])
peaks_idx = np.where(np.abs(x_fault[:zoom_n]) > thresh)[0]
axes[1].scatter(t_zoom[peaks_idx], x_fault[peaks_idx], color="black", s=18, zorder=5, label="Lonjakan Impulsif Cacat (>3.0σ)")

axes[1].set_title("Zoom Segmen Awal (0 - 50 ms): Identifikasi Impuls Tumbukan Outer Race & Derau Latar")
axes[1].set_xlabel("Waktu (ms)")
axes[1].set_ylabel("Akselerasi (g)")
axes[1].legend(loc="upper right")
axes[1].grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig(OUT_FIG, dpi=200)
print(f"Grafik tersimpan di: {OUT_FIG}\n")
