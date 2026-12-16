import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


def manual_dft(x: np.ndarray) -> np.ndarray:
    """Direct O(N^2) Discrete Fourier Transform from definition."""
    x = np.asarray(x, dtype=np.float64)
    n_samples = x.shape[0]
    n = np.arange(n_samples, dtype=np.float64)
    k = n.reshape((n_samples, 1))
    twiddle = np.exp(-2j * np.pi * k * n / n_samples)
    return twiddle @ x


def load_cwru_signal(mat_path: Path, var_suffix: str, max_samples: int = 32000) -> np.ndarray:
    mat = loadmat(mat_path)
    matches = [k for k in mat.keys() if not k.startswith("__") and k.endswith(var_suffix)]
    if not matches:
        raise KeyError(f"Variable ending with '{var_suffix}' not found in {mat_path}")
    sig = mat[matches[0]].ravel().astype(np.float64)[:max_samples]
    return sig - np.mean(sig)  # Remove DC offset


def main() -> None:
    fs = 12000.0
    n_full = 32000
    n_seg = 1024

    data_dir = Path("data")
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    sig_normal = load_cwru_signal(data_dir / "97.mat", "_DE_time", max_samples=n_full)
    sig_orf = load_cwru_signal(data_dir / "130.mat", "_DE_time", max_samples=n_full)

    # 1. Numerical Verification (N = 1024)
    seg_orf = sig_orf[:n_seg]
    X_dft = manual_dft(seg_orf)
    X_fft = np.fft.fft(seg_orf)
    diff = np.abs(X_dft - X_fft)
    max_err = float(np.max(diff))
    rms_err = float(np.sqrt(np.mean(diff**2)))

    print("=== VERIFIKASI NUMERIK DFT MANUAL VS FFT (N = 1024) ===")
    print(f"Max Absolute Error : {max_err:.4e}")
    print(f"RMS Error          : {rms_err:.4e}\n")

    # 2. Complexity Benchmark: O(N^2) vs O(N log2 N)
    sizes = [256, 512, 1024, 2048, 4096]
    dft_times_ms = []
    fft_times_ms = []

    # Warm-up
    _ = manual_dft(sig_orf[:64])
    _ = np.fft.fft(sig_orf[:64])

    print("=== BENCHMARK WAKTU KOMPUTASI ===")
    print(f"{'N':>6} | {'DFT Manual (ms)':>16} | {'FFT NumPy (ms)':>15} | {'Speedup':>10}")
    print("-" * 56)

    for n in sizes:
        x_sub = sig_orf[:n]

        t0 = time.perf_counter()
        _ = manual_dft(x_sub)
        t_dft = (time.perf_counter() - t0) * 1000.0

        # Average FFT over 200 runs for stable sub-millisecond timing
        n_runs = 200
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = np.fft.fft(x_sub)
        t_fft = ((time.perf_counter() - t0) / n_runs) * 1000.0

        dft_times_ms.append(t_dft)
        fft_times_ms.append(t_fft)
        print(f"{n:6d} | {t_dft:16.4f} | {t_fft:15.4f} | {t_dft / t_fft:9.1f}x")

    # Reference theoretical scaling curves anchored at N = 256
    sizes_arr = np.array(sizes, dtype=np.float64)
    theo_n2 = dft_times_ms[0] * (sizes_arr / sizes_arr[0]) ** 2
    theo_nlogn = fft_times_ms[0] * (sizes_arr * np.log2(sizes_arr)) / (sizes_arr[0] * np.log2(sizes_arr[0]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=300)

    ax1.plot(sizes_arr, dft_times_ms, "o-", color="#d62728", linewidth=2, label="DFT Manual (Terukur)")
    ax1.plot(sizes_arr, theo_n2, "--", color="#333333", linewidth=1.4, label=r"Teoretis $\mathcal{O}(N^2)$")
    ax1.plot(sizes_arr, fft_times_ms, "s-", color="#1f77b4", linewidth=2, label="FFT NumPy (Terukur)")
    ax1.set_title("Perbandingan Waktu Komputasi (Skala Linear)", fontweight="bold")
    ax1.set_xlabel("Panjang Data N (Sampel)")
    ax1.set_ylabel("Waktu Eksekusi (ms)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.loglog(sizes_arr, dft_times_ms, "o-", color="#d62728", linewidth=2, label="DFT Manual (Terukur)")
    ax2.loglog(sizes_arr, theo_n2, "--", color="#333333", linewidth=1.4, label=r"Teoretis $\mathcal{O}(N^2)$")
    ax2.loglog(sizes_arr, fft_times_ms, "s-", color="#1f77b4", linewidth=2, label="FFT NumPy (Terukur)")
    ax2.loglog(sizes_arr, theo_nlogn, ":", color="#2ca02c", linewidth=1.8, label=r"Teoretis $\mathcal{O}(N \log_2 N)$")
    ax2.set_title("Kompleksitas Asimtotik (Skala Log-Log)", fontweight="bold")
    ax2.set_xlabel("Panjang Data N (Sampel)")
    ax2.set_ylabel("Waktu Eksekusi (ms)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(fig_dir / "fig3a_dft_vs_fft_benchmark.png")
    plt.close(fig)

    # 3. Windowing & Zero-Padding Comparison (fig3b)
    windows = {
        "Window Rectangular": np.ones(n_seg),
        "Window Hann": np.hanning(n_seg),
        "Window Hamming": np.hamming(n_seg),
    }

    freqs_seg = np.fft.rfftfreq(n_seg, d=1.0 / fs)
    fig, (ax_win, ax_zp) = plt.subplots(2, 1, figsize=(12, 7.5), dpi=300)

    for label, win in windows.items():
        cg = np.mean(win)  # Coherent gain compensation
        spec = (2.0 / (n_seg * cg)) * np.abs(np.fft.rfft(seg_orf * win))
        spec_db = 20.0 * np.log10(np.maximum(spec, 1e-12))
        ax_win.plot(freqs_seg, spec_db, linewidth=1.0, alpha=0.9, label=label)

    ax_win.set_title("Perbandingan Windowing (N = 1024, fs = 12 kHz): Kebocoran Spektral & Lebar Main Lobe", fontweight="bold")
    ax_win.set_xlabel("Frekuensi (Hz)")
    ax_win.set_ylabel("Magnitudo (dB)")
    ax_win.set_xlim(0, fs / 2.0)
    ax_win.set_ylim(-100, 5)
    ax_win.grid(True, linestyle="--", alpha=0.4)
    ax_win.legend(loc="upper right")

    # Zero-padding on Hann-windowed segment (2400 - 4200 Hz zoom)
    win_hann = np.hanning(n_seg)
    cg_hann = np.mean(win_hann)
    x_win = seg_orf * win_hann

    def compute_zp_mag(n_fft: int) -> tuple[np.ndarray, np.ndarray]:
        f_axis = np.fft.rfftfreq(n_fft, d=1.0 / fs)
        mag = (2.0 / (n_seg * cg_hann)) * np.abs(np.fft.rfft(x_win, n=n_fft))
        mask = (f_axis >= 2400.0) & (f_axis <= 4200.0)
        return f_axis[mask], mag[mask]

    f_1024, m_1024 = compute_zp_mag(1024)
    f_4096, m_4096 = compute_zp_mag(4096)
    f_8192, m_8192 = compute_zp_mag(8192)

    # Layer order & zorder so N_FFT = 4096 (orange dashed + triangles) stands out cleanly over N_FFT = 8192
    ax_zp.plot(
        f_8192,
        m_8192,
        color="#2ca02c",
        linewidth=2.8,
        alpha=0.42,
        zorder=1,
        label="N_FFT = 8192 (df_plot = 1.46 Hz)",
    )
    ax_zp.plot(
        f_4096,
        m_4096,
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.4,
        marker="^",
        markersize=3.6,
        markevery=2,
        zorder=3,
        label="N_FFT = 4096 (df_plot = 2.93 Hz)",
    )
    ax_zp.plot(
        f_1024,
        m_1024,
        color="#1f77b4",
        linestyle="-",
        linewidth=1.0,
        marker="o",
        markersize=4.5,
        zorder=4,
        label="N_FFT = 1024 (df_plot = 11.72 Hz)",
    )

    ax_zp.set_title("Efek Zero-Padding (Zoom 2.400 - 4.200 Hz): Interpolasi Kurva Tanpa Menambah Resolusi", fontweight="bold")
    ax_zp.set_xlabel("Frekuensi (Hz)")
    ax_zp.set_ylabel("Magnitudo Terkalibrasi (g)")
    ax_zp.set_xlim(2400, 4200)
    ax_zp.grid(True, linestyle="--", alpha=0.4)
    ax_zp.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(fig_dir / "fig3b_window_and_zeropadding.png")
    plt.close(fig)

    # 4. Full Spectrum Analysis (N = 32000, df = 0.375 Hz) -> fig3c
    freqs_full = np.fft.rfftfreq(n_full, d=1.0 / fs)
    mag_orf_full = (2.0 / n_full) * np.abs(np.fft.rfft(sig_orf))
    mag_norm_full = (2.0 / n_full) * np.abs(np.fft.rfft(sig_normal))

    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=300)
    ax.plot(freqs_full, mag_orf_full, color="#d62728", linewidth=0.65, alpha=0.9, label='CWRU 130.mat ORF 0.007" (N=32.000)')
    ax.plot(freqs_full, mag_norm_full, color="#1f77b4", linewidth=0.65, alpha=0.85, label="CWRU 97.mat Normal (N=32.000)")

    ax.axvspan(0, 1800, color="#7f7f7f", alpha=0.16, label="Pita Gangguan Rendah (Harmonik Poros & Struktur < 1.8 kHz)")
    ax.axvspan(2400, 4200, color="#2ca02c", alpha=0.15, label="Pita Sinyal Target (Resonansi Bearing 2.4 - 4.2 kHz)")
    ax.axvspan(4800, 6000, color="#ffbb33", alpha=0.18, label="Pita Gangguan Tinggi (Derau Sensor > 4.8 kHz)")

    ax.set_title("Spektrum FFT Sinyal Penuh CWRU (N = 32.000, fs = 12 kHz) & Identifikasi Pita Filter", fontweight="bold")
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Magnitudo Terkalibrasi (g)")
    ax.set_xlim(0, fs / 2.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig3c_full_spectrum_bands.png")
    plt.close(fig)

    # Print top 7 full-spectrum peaks
    top_idx = np.argsort(mag_orf_full)[::-1][:7]
    print("\n=== TUJUH PUNCAK SPEKTRAL PENUH (N = 32.000, df = 0.375 Hz) ===")
    for rank, idx in enumerate(top_idx, start=1):
        print(f"{rank}. {freqs_full[idx]:8.2f} Hz | ORF: {mag_orf_full[idx]:.5f} g | Normal: {mag_norm_full[idx]:.5f} g")


if __name__ == "__main__":
    main()