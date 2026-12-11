import numpy as np
import matplotlib.pyplot as plt

FS = 32000.0
N_SEG = 1024
FAULT_FILE = "data/fault_or_025hp_072mm_1.txt"
NORMAL_FILE = "data/normal_025hp_sinal2_2.txt"
OUT_FIG = "figures/fig2_manual_dft.png"

def manual_dft(x):
    x = np.asarray(x, dtype=np.float64)
    N = x.shape[0]
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return np.dot(W, x)

x_fault_seg = np.loadtxt(FAULT_FILE)[:N_SEG]
x_fault_seg -= np.mean(x_fault_seg)
x_norm_seg = np.loadtxt(NORMAL_FILE)[:N_SEG]
x_norm_seg -= np.mean(x_norm_seg)

X_fault = manual_dft(x_fault_seg)
X_norm = manual_dft(x_norm_seg)

half_N = N_SEG // 2
freqs = np.arange(half_N) * (FS / N_SEG)
mag_fault = (2.0 / N_SEG) * np.abs(X_fault[:half_N])
mag_norm = (2.0 / N_SEG) * np.abs(X_norm[:half_N])
phase_fault = np.angle(X_fault[:half_N], deg=True)

top_k = np.argsort(mag_fault)[::-1][:5]
print("=== BAGIAN 2: HASIL DFT MANUAL (N = 1024) ===")
print(f"Resolusi Frekuensi Segmen (fs/N) : {FS / N_SEG:.2f} Hz")
for rank, idx in enumerate(top_k, 1):
    print(f"  {rank}. f = {freqs[idx]:7.2f} Hz | Magnitudo = {mag_fault[idx]:.5f} | Fasa = {phase_fault[idx]:7.2f} deg")

fig, axes = plt.subplots(2, 1, figsize=(12, 7), dpi=200)
axes[0].plot(freqs, mag_fault, color="#d62728", linewidth=1.0, label="OR Fault 0.72 mm (DFT Manual)")
axes[0].plot(freqs, mag_norm, color="#1f77b4", linewidth=0.9, alpha=0.8, label="Normal Baseline (DFT Manual)")
axes[0].scatter(freqs[top_k[:3]], mag_fault[top_k[:3]], color="black", zorder=5, label="3 Puncak Dominan Fault")
axes[0].set_title(f"Spektrum Magnitudo DFT Manual (N = {N_SEG}, df = {FS/N_SEG:.2f} Hz)")
axes[0].set_xlabel("Frekuensi (Hz)")
axes[0].set_ylabel("Magnitudo Terkalibrasi")
axes[0].legend(loc="upper right")
axes[0].grid(True, linestyle=":", alpha=0.6)

axes[1].plot(freqs, phase_fault, color="#2ca02c", linewidth=0.7)
axes[1].set_title("Spektrum Fasa DFT Manual - OR Fault 0.72 mm")
axes[1].set_xlabel("Frekuensi (Hz)")
axes[1].set_ylabel("Fasa (Derajat)")
axes[1].set_ylim(-190, 190)
axes[1].grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig(OUT_FIG, dpi=200)
print(f"Grafik tersimpan di: {OUT_FIG}")
