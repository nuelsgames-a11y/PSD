import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

FS = 12000.0
N_SEG = 1024
N_FULL = 32000
FAULT_MAT = "data/130.mat"
NORMAL_MAT = "data/97.mat"

os.makedirs("figures", exist_ok=True)

def load_cwru_signal(mat_path, var_name, max_samples=None):
    mat = loadmat(mat_path)
    sig = mat[var_name].ravel().astype(np.float64)
    if max_samples is not None:
        sig = sig[:max_samples]
    return sig - np.mean(sig)

def manual_dft(x):
    x = np.asarray(x, dtype=np.float64)
    N = x.shape[0]
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return np.dot(W, x)

x_fault_full = load_cwru_signal(FAULT_MAT, "X130_DE_time", N_FULL)
x_norm_full = load_cwru_signal(NORMAL_MAT, "X097_DE_time", N_FULL)
x_seg = x_fault_full[:N_SEG]

# ==============================================================================
# 3.1 VERIFIKASI DFT MANUAL VS NP.FFT (N = 1024)
# ==============================================================================
X_dft = manual_dft(x_seg)
X_fft = np.fft.fft(x_seg)
max_err = np.max(np.abs(X_dft - X_fft))
rmse_err = np.sqrt(np.mean(np.abs(X_dft - X_fft) ** 2))

print("=== BAGIAN 3.1: VERIFIKASI DFT MANUAL VS NP.FFT (CWRU 130.mat) ===")
print(f"Frekuensi Sampling (fs)   : {FS:.1f} Hz")
print(f"Panjang Segmen (N)        : {N_SEG}")
print(f"Galat Absolut Maksimum    : {max_err:.4e}")
print(f"Galat RMS                 : {rmse_err:.4e}\n")

# ==============================================================================
# 3.2 BENCHMARK WAKTU KOMPUTASI: O(N^2) VS O(N log2 N)
# ==============================================================================
lengths = [256, 512, 1024, 2048, 4096]
dft_times, fft_times = [], []

print("=== BAGIAN 3.2: BENCHMARK WAKTU KOMPUTASI ===")
for L in lengths:
    sig_test = x_fault_full[:L]
    t0 = time.perf_counter()
    for _ in range(5):
        _ = manual_dft(sig_test)
    t_dft = (time.perf_counter() - t0) / 5.0

    t0 = time.perf_counter()
    for _ in range(50):
        _ = np.fft.fft(sig_test)
    t_fft = (time.perf_counter() - t0) / 50.0

    dft_times.append(t_dft * 1000.0)
    fft_times.append(t_fft * 1000.0)
    print(f"N = {L:4d} | DFT Manual = {t_dft*1000:8.4f} ms | FFT = {t_fft*1000:7.4f} ms | Rasio = {t_dft/t_fft:7.1f}x")

lengths_arr = np.array(lengths, dtype=float)
ref_idx = lengths.index(1024)
theo_n2 = dft_times[ref_idx] * (lengths_arr / 1024.0) ** 2
theo_nlogn = fft_times[ref_idx] * (lengths_arr * np.log2(lengths_arr)) / (1024.0 * np.log2(1024.0))

fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=200)
axes[0].plot(lengths, dft_times, "o-", color="#d62728", linewidth=1.8, label="DFT Manual (Terukur)")
axes[0].plot(lengths, theo_n2, "--", color="black", alpha=0.75, label="Teoretis O(N²)")
axes[0].plot(lengths, fft_times, "s-", color="#1f77b4", linewidth=1.8, label="FFT NumPy (Terukur)")
axes[0].set_title("Perbandingan Waktu Komputasi (Skala Linear)")
axes[0].set_xlabel("Panjang Data N (Sampel)")
axes[0].set_ylabel("Waktu Eksekusi (ms)")
axes[0].legend()
axes[0].grid(True, linestyle=":", alpha=0.6)

axes[1].loglog(lengths, dft_times, "o-", color="#d62728", linewidth=1.8, label="DFT Manual (Terukur)")
axes[1].loglog(lengths, theo_n2, "--", color="black", alpha=0.75, label="Teoretis O(N²)")
axes[1].loglog(lengths, fft_times, "s-", color="#1f77b4", linewidth=1.8, label="FFT NumPy (Terukur)")
axes[1].loglog(lengths, theo_nlogn, ":", color="#2ca02c", linewidth=1.8, label="Teoretis O(N log₂ N)")
axes[1].set_title("Kompleksitas Asimtotik (Skala Log-Log)")
axes[1].set_xlabel("Panjang Data N (Sampel)")
axes[1].set_ylabel("Waktu Eksekusi (ms)")
axes[1].legend()
axes[1].grid(True, which="both", linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("figures/fig3a_dft_vs_fft_benchmark.png", dpi=200)

# ==============================================================================
# 3.3 & 3.4 PERBANDINGAN WINDOWING & EFEK ZERO-PADDING
# ==============================================================================
windows = {
    "Rectangular": np.ones(N_SEG),
    "Hann": np.hanning(N_SEG),
    "Hamming": np.hamming(N_SEG),
}
freqs_seg = np.fft.rfftfreq(N_SEG, d=1.0 / FS)

fig, axes = plt.subplots(2, 1, figsize=(12, 8), dpi=200)
for name, win in windows.items():
    cg = np.mean(win)
    spec_win = (2.0 / (N_SEG * cg)) * np.abs(np.fft.rfft(x_seg * win))
    spec_db = 20.0 * np.log10(spec_win + 1e-12)
    axes[0].plot(freqs_seg, spec_db, linewidth=1.0, alpha=0.85, label=f"Window {name}")

axes[0].set_title("Perbandingan Windowing (N = 1024, fs = 12 kHz): Kebocoran Spektral & Lebar Main Lobe")
axes[0].set_xlabel("Frekuensi (Hz)")
axes[0].set_ylabel("Magnitudo (dB)")
axes[0].set_xlim(0, 6000)
axes[0].set_ylim(-100, 5)
axes[0].legend(loc="upper right")
axes[0].grid(True, linestyle=":", alpha=0.6)

win_hann = np.hanning(N_SEG)
x_win = x_seg * win_hann
for n_fft, style, col in [(1024, "o-", "#1f77b4"), (4096, "--", "#ff7f0e"), (8192, "-", "#2ca02c")]:
    f_zp = np.fft.rfftfreq(n_fft, d=1.0 / FS)
    mag_zp = (2.0 / (N_SEG * np.mean(win_hann))) * np.abs(np.fft.rfft(x_win, n=n_fft))
    axes[1].plot(f_zp, mag_zp, style, color=col, markersize=3, linewidth=1.1,
                 label=f"N_FFT = {n_fft} (df_plot = {FS/n_fft:.2f} Hz)")

axes[1].set_title("Efek Zero-Padding (Zoom 2.400 - 4.200 Hz): Interpolasi Kurva Tanpa Menambah Resolusi")
axes[1].set_xlabel("Frekuensi (Hz)")
axes[1].set_ylabel("Magnitudo Terkalibrasi (g)")
axes[1].set_xlim(2400, 4200)
axes[1].legend(loc="upper right")
axes[1].grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("figures/fig3b_window_and_zeropadding.png", dpi=200)

# ==============================================================================
# 3.5 SPEKTRUM SINYAL PENUH (N = 32.000, df = 0.375 Hz) & PENENTUAN PITA
# ==============================================================================
freqs_full = np.fft.rfftfreq(N_FULL, d=1.0 / FS)
mag_fault_full = (2.0 / N_FULL) * np.abs(np.fft.rfft(x_fault_full))
mag_norm_full = (2.0 / N_FULL) * np.abs(np.fft.rfft(x_norm_full))

top_full = np.argsort(mag_fault_full)[::-1][:8]
print("\n=== BAGIAN 3.5: PUNCAK SPEKTRUM SINYAL PENUH (N = 32.000, df = 0.375 Hz) ===")
for rank, idx in enumerate(top_full, 1):
    print(f"  {rank}. f = {freqs_full[idx]:7.2f} Hz | Magnitudo ORF = {mag_fault_full[idx]:.5f} | Normal = {mag_norm_full[idx]:.5f}")

fig, ax = plt.subplots(figsize=(13, 5.5), dpi=200)
ax.plot(freqs_full, mag_fault_full, color="#d62728", linewidth=0.7, alpha=0.9, label="CWRU 130.mat ORF 0.007\" (N=32.000)")
ax.plot(freqs_full, mag_norm_full, color="#1f77b4", linewidth=0.7, alpha=0.75, label="CWRU 97.mat Normal (N=32.000)")
ax.axvspan(0, 1800, color="gray", alpha=0.18, label="Pita Gangguan Rendah (Harmonik Poros & Struktur < 1.8 kHz)")
ax.axvspan(2400, 4200, color="#2ca02c", alpha=0.15, label="Pita Sinyal Target (Resonansi Bearing 2.4 - 4.2 kHz)")
ax.axvspan(4800, 6000, color="orange", alpha=0.14, label="Pita Gangguan Tinggi (Derau Sensor > 4.8 kHz)")
ax.set_title("Spektrum FFT Sinyal Penuh CWRU (N = 32.000, fs = 12 kHz) & Identifikasi Pita Filter")
ax.set_xlabel("Frekuensi (Hz)")
ax.set_ylabel("Magnitudo Terkalibrasi (g)")
ax.set_xlim(0, 6000)
ax.legend(loc="upper right", fontsize=8.5)
ax.grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("figures/fig3c_full_spectrum_bands.png", dpi=200)
print("Grafik Bagian 3 tersimpan di figures/fig3a..3c.png\n")
