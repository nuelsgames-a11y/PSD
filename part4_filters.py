import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import firwin, buttord, butter, freqz

FS = 12000.0
NYQ = 0.5 * FS
N_FULL = 32000
FAULT_MAT = "data/130.mat"

os.makedirs("figures", exist_ok=True)
x = loadmat(FAULT_MAT)["X130_DE_time"].ravel().astype(np.float64)[:N_FULL]
x -= np.mean(x)
N = len(x)
t = np.arange(N) / FS

# Spesifikasi Band-Pass Filter berdasarkan analisis CWRU (fs = 12 kHz):
# Meloloskan pita resonansi tumbukan bearing [2400, 4200] Hz
# Meredam interferensi rendah (< 1800 Hz) dan derau tinggi (> 4800 Hz)
FP = [2400.0, 4200.0]
FS_STOP = [1800.0, 4800.0]
GPASS = 1.0   # dB ripple maksimal di passband
GSTOP = 40.0  # dB redaman minimal di stopband

# 1. Desain Koefisien FIR (Linear-Phase Hamming Window, 129 taps / orde 128)
NUMTAPS = 129
b_fir = firwin(NUMTAPS, cutoff=FP, pass_zero=False, window="hamming", fs=FS)
a_fir = np.array([1.0])

# 2. Desain Koefisien IIR (Butterworth Band-Pass)
order_iir, wn_iir = buttord([f / NYQ for f in FP], [f / NYQ for f in FS_STOP], gpass=GPASS, gstop=GSTOP)
b_iir, a_iir = butter(order_iir, wn_iir, btype="bandpass")

# 3. Implementasi Persamaan Beda Manual (Tanpa lfilter / filtfilt sesuai aturan Bagian 4.4)
def manual_filter(x_in, b, a):
    """
    Menerapkan persamaan beda IIR/FIR kausal secara langsung:
    y[n] = (1/a[0]) * (sum_{k=0}^{M} b[k]*x[n-k] - sum_{m=1}^{K} a[m]*y[n-m])
    """
    x_arr = np.asarray(x_in, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64) / a[0]
    a_arr = np.asarray(a, dtype=np.float64) / a[0]

    N_sig = len(x_arr)
    M = len(b_arr)
    K = len(a_arr)
    y_out = np.zeros(N_sig, dtype=np.float64)

    for n in range(N_sig):
        acc = 0.0
        k_max = min(M, n + 1)
        for k in range(k_max):
            acc += b_arr[k] * x_arr[n - k]
        m_max = min(K, n + 1)
        for m in range(1, m_max):
            acc -= a_arr[m] * y_out[n - m]
        y_out[n] = acc

    return y_out

print("=== BAGIAN 4: DESAIN & IMPLEMENTASI FILTER MANUAL (CWRU 130.mat, fs = 12 kHz) ===")
print(f"Spesifikasi Passband (Fp)  : {FP[0]:.0f} - {FP[1]:.0f} Hz (Ap = {GPASS} dB)")
print(f"Spesifikasi Stopband (Fs)  : < {FS_STOP[0]:.0f} Hz & > {FS_STOP[1]:.0f} Hz (As = {GSTOP} dB)")
print(f"Orde FIR (Hamming)         : {NUMTAPS - 1} ({NUMTAPS} koefisien)")
print(f"Orde IIR (Butterworth)     : {order_iir} ({len(b_iir)} koefisien b, {len(a_iir)} koefisien a)")

t0 = time.perf_counter()
y_fir = manual_filter(x, b_fir, a_fir)
t_fir = (time.perf_counter() - t0) * 1000.0

t0 = time.perf_counter()
y_iir = manual_filter(x, b_iir, a_iir)
t_iir = (time.perf_counter() - t0) * 1000.0

freqs = np.fft.rfftfreq(N, d=1.0 / FS)
mag_orig = (2.0 / N) * np.abs(np.fft.rfft(x))
mag_fir = (2.0 / N) * np.abs(np.fft.rfft(y_fir))
mag_iir = (2.0 / N) * np.abs(np.fft.rfft(y_iir))

def band_energy_ratio(mag):
    in_band = np.sum(mag[(freqs >= FP[0]) & (freqs <= FP[1])] ** 2)
    total = np.sum(mag ** 2) + 1e-12
    return 100.0 * in_band / total

print(f"\nWaktu Eksekusi Manual FIR  : {t_fir:.2f} ms")
print(f"Waktu Eksekusi Manual IIR  : {t_iir:.2f} ms")
print(f"Konsentrasi Energi Pita Target (Asli) : {band_energy_ratio(mag_orig):.2f}%")
print(f"Konsentrasi Energi Pita Target (FIR)  : {band_energy_ratio(mag_fir):.2f}%")
print(f"Konsentrasi Energi Pita Target (IIR)  : {band_energy_ratio(mag_iir):.2f}%")

# Plot 4a: Respon Frekuensi & Fasa Filter FIR vs IIR
w_fir, h_fir = freqz(b_fir, a_fir, worN=2048, fs=FS)
w_iir, h_iir = freqz(b_iir, a_iir, worN=2048, fs=FS)

fig, axes = plt.subplots(2, 1, figsize=(12, 7), dpi=200)
axes[0].plot(w_fir, 20 * np.log10(np.abs(h_fir) + 1e-12), color="#1f77b4", linewidth=1.6, label=f"FIR Hamming (Orde {NUMTAPS-1})")
axes[0].plot(w_iir, 20 * np.log10(np.abs(h_iir) + 1e-12), color="#d62728", linewidth=1.6, label=f"IIR Butterworth (Orde {order_iir})")
axes[0].axvspan(FP[0], FP[1], color="#2ca02c", alpha=0.15, label="Passband Target (2.4 - 4.2 kHz)")
axes[0].axhline(-GSTOP, color="black", linestyle="--", linewidth=1.0, label=f"Batas Redaman Stopband (-{GSTOP:.0f} dB)")
axes[0].set_title("Perbandingan Respon Magnitudo Filter FIR vs IIR (fs = 12 kHz)")
axes[0].set_xlabel("Frekuensi (Hz)")
axes[0].set_ylabel("Magnitudo (dB)")
axes[0].set_xlim(0, 6000)
axes[0].set_ylim(-90, 5)
axes[0].legend(loc="upper right")
axes[0].grid(True, linestyle=":", alpha=0.6)

axes[1].plot(w_fir, np.unwrap(np.angle(h_fir)), color="#1f77b4", linewidth=1.6, label="Fasa FIR (Linear-Phase)")
axes[1].plot(w_iir, np.unwrap(np.angle(h_iir)), color="#d62728", linewidth=1.6, label="Fasa IIR (Non-Linear Phase)")
axes[1].set_title("Perbandingan Respon Fasa Filter FIR vs IIR")
axes[1].set_xlabel("Frekuensi (Hz)")
axes[1].set_ylabel("Fasa Unwrapped (Radian)")
axes[1].set_xlim(0, 6000)
axes[1].legend(loc="upper right")
axes[1].grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("figures/fig4a_filter_responses.png", dpi=200)

# Plot 4b: Hasil Pemfilteran di Domain Waktu & Frekuensi
fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), dpi=200)
zoom_n = 480  # 40 ms pada fs = 12 kHz (~4.3 siklus impuls 107.36 Hz)
t_ms = t[:zoom_n] * 1000.0
axes[0].plot(t_ms, x[:zoom_n], color="gray", alpha=0.55, linewidth=0.8, label="Sinyal Mentah CWRU 130.mat (ORF 0.007\")")
axes[0].plot(t_ms, y_fir[:zoom_n], color="#1f77b4", linewidth=1.0, label="Hasil Filter FIR Manual")
axes[0].plot(t_ms, y_iir[:zoom_n], color="#d62728", linestyle="--", linewidth=1.0, label="Hasil Filter IIR Manual")
axes[0].set_title("Perbandingan Domain Waktu Sebelum vs Sesudah Pemfilteran (0 - 40 ms)")
axes[0].set_xlabel("Waktu (ms)")
axes[0].set_ylabel("Akselerasi (g)")
axes[0].legend(loc="upper right")
axes[0].grid(True, linestyle=":", alpha=0.6)

axes[1].plot(freqs, mag_orig, color="gray", alpha=0.55, linewidth=0.8, label="Spektrum Mentah")
axes[1].plot(freqs, mag_fir, color="#1f77b4", linewidth=1.0, label="Spektrum Setelah FIR Manual")
axes[1].plot(freqs, mag_iir, color="#d62728", linestyle="--", linewidth=1.0, label="Spektrum Setelah IIR Manual")
axes[1].set_title("Perbandingan Spektrum Frekuensi Sebelum vs Sesudah Pemfilteran (N = 32.000, fs = 12 kHz)")
axes[1].set_xlabel("Frekuensi (Hz)")
axes[1].set_ylabel("Magnitudo Terkalibrasi (g)")
axes[1].set_xlim(0, 6000)
axes[1].legend(loc="upper right")
axes[1].grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("figures/fig4b_filtered_results.png", dpi=200)
print("Grafik Bagian 4 tersimpan di figures/fig4a_filter_responses.png dan figures/fig4b_filtered_results.png.")
