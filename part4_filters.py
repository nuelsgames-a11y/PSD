import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, firwin, freqz


def load_cwru_signal(mat_path: Path, var_suffix: str, max_samples: int = 32000) -> np.ndarray:
    mat = loadmat(mat_path)
    matches = [k for k in mat.keys() if not k.startswith("__") and k.endswith(var_suffix)]
    if not matches:
        raise KeyError(f"Variable ending with '{var_suffix}' not found in {mat_path}")
    sig = mat[matches[0]].ravel().astype(np.float64)[:max_samples]
    return sig - np.mean(sig)


def causal_difference_equation(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Direct sample-by-sample causal difference equation implementation without lfilter/filtfilt."""
    b = np.asarray(b, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)

    a0 = a[0]
    b_norm = b / a0
    a_norm = a / a0

    n_samples = len(x)
    m_order = len(b_norm) - 1
    k_order = len(a_norm) - 1
    y = np.zeros(n_samples, dtype=np.float64)

    for n in range(n_samples):
        acc = 0.0
        max_k = min(n, m_order)
        for k in range(max_k + 1):
            acc += b_norm[k] * x[n - k]
        max_m = min(n, k_order)
        for m in range(1, max_m + 1):
            acc -= a_norm[m] * y[n - m]
        y[n] = acc

    return y


def band_energy_ratio(x: np.ndarray, fs: float, f_low: float = 2400.0, f_high: float = 4200.0) -> float:
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    mag2 = np.abs(np.fft.rfft(x)) ** 2
    total_energy = np.sum(mag2)
    if total_energy == 0.0:
        return 0.0
    in_band = np.sum(mag2[(freqs >= f_low) & (freqs <= f_high)])
    return float((in_band / total_energy) * 100.0)


def main() -> None:
    fs = 12000.0
    nyq = fs / 2.0
    n_full = 32000

    data_dir = Path("data")
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    sig_orf = load_cwru_signal(data_dir / "130.mat", "_DE_time", max_samples=n_full)

    fp_low, fp_high = 2400.0, 4200.0
    fir_order = 128
    iir_order = 9

    b_fir = firwin(numtaps=fir_order + 1, cutoff=[fp_low, fp_high], pass_zero=False, window="hamming", fs=fs)
    a_fir = np.array([1.0], dtype=np.float64)

    b_iir, a_iir = butter(N=iir_order, Wn=[fp_low / nyq, fp_high / nyq], btype="bandpass")

    # 1. Frequency & Phase Response (fig4a)
    w_fir, h_fir = freqz(b_fir, a_fir, worN=4096, fs=fs)
    w_iir, h_iir = freqz(b_iir, a_iir, worN=4096, fs=fs)

    mag_fir_db = 20.0 * np.log10(np.maximum(np.abs(h_fir), 1e-12))
    mag_iir_db = 20.0 * np.log10(np.maximum(np.abs(h_iir), 1e-12))
    phase_fir = np.unwrap(np.angle(h_fir))
    phase_iir = np.unwrap(np.angle(h_iir))

    fig, (ax_mag, ax_ph) = plt.subplots(2, 1, figsize=(12, 7.2), dpi=300)

    ax_mag.plot(w_fir, mag_fir_db, color="#1f77b4", linewidth=1.6, label="FIR Hamming (Orde 128)")
    ax_mag.plot(w_iir, mag_iir_db, color="#d62728", linewidth=1.6, label="IIR Butterworth (Orde 9)")
    ax_mag.axvspan(fp_low, fp_high, color="#2ca02c", alpha=0.15, label="Passband Target (2.4 - 4.2 kHz)")
    ax_mag.axhline(-40.0, color="#111111", linestyle="--", linewidth=1.1, label="Batas Redaman Stopband (-40 dB)")
    ax_mag.set_title("Perbandingan Respon Magnitudo Filter FIR vs IIR (fs = 12 kHz)", fontweight="bold")
    ax_mag.set_xlabel("Frekuensi (Hz)")
    ax_mag.set_ylabel("Magnitudo (dB)")
    ax_mag.set_xlim(0, nyq)
    ax_mag.set_ylim(-90, 5)
    ax_mag.grid(True, linestyle="--", alpha=0.4)
    ax_mag.legend(loc="upper right")

    ax_ph.plot(w_fir, phase_fir, color="#1f77b4", linewidth=1.6, label="Fasa FIR (Linear-Phase)")
    ax_ph.plot(w_iir, phase_iir, color="#d62728", linewidth=1.6, label="Fasa IIR (Non-Linear Phase)")
    ax_ph.set_title("Perbandingan Respon Fasa Filter FIR vs IIR", fontweight="bold")
    ax_ph.set_xlabel("Frekuensi (Hz)")
    ax_ph.set_ylabel("Fasa Unwrapped (Radian)")
    ax_ph.set_xlim(0, nyq)
    ax_ph.grid(True, linestyle="--", alpha=0.4)
    ax_ph.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(fig_dir / "fig4a_filter_responses.png")
    plt.close(fig)

    # 2. Causal Difference Equation Execution & Runtime Benchmark
    t0 = time.perf_counter()
    y_fir = causal_difference_equation(b_fir, a_fir, sig_orf)
    t_fir_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    y_iir = causal_difference_equation(b_iir, a_iir, sig_orf)
    t_iir_ms = (time.perf_counter() - t0) * 1000.0

    e_raw = band_energy_ratio(sig_orf, fs, fp_low, fp_high)
    e_fir = band_energy_ratio(y_fir, fs, fp_low, fp_high)
    e_iir = band_energy_ratio(y_iir, fs, fp_low, fp_high)

    print("=== PERBANDINGAN FILTER FIR VS IIR (N = 32.000) ===")
    print(f"Waktu Eksekusi FIR : {t_fir_ms:.2f} ms | Energi Pita Target: {e_fir:.2f}%")
    print(f"Waktu Eksekusi IIR : {t_iir_ms:.2f} ms | Energi Pita Target: {e_iir:.2f}%")
    print(f"Energi Mentah      : {e_raw:.2f}% | Speedup IIR vs FIR : {t_fir_ms / t_iir_ms:.2f}x")

    # 3. Filtered Time & Frequency Comparison (fig4b)
    dark_green = "#006400"
    t_ms = (np.arange(n_full) / fs) * 1000.0
    zoom_t = int(0.04 * fs)

    freqs_full = np.fft.rfftfreq(n_full, d=1.0 / fs)
    spec_raw = (2.0 / n_full) * np.abs(np.fft.rfft(sig_orf))
    spec_fir = (2.0 / n_full) * np.abs(np.fft.rfft(y_fir))
    spec_iir = (2.0 / n_full) * np.abs(np.fft.rfft(y_iir))

    fig, (ax_time, ax_spec_full, ax_spec_zoom) = plt.subplots(3, 1, figsize=(13, 10.8), dpi=300)

    # Panel 1: Time Domain (0 - 40 ms)
    ax_time.plot(
        t_ms[:zoom_t],
        sig_orf[:zoom_t],
        color=dark_green,
        linewidth=0.95,
        alpha=0.65,
        zorder=1,
        label='Sinyal Mentah CWRU 130.mat (ORF 0.007")',
    )
    ax_time.plot(
        t_ms[:zoom_t],
        y_fir[:zoom_t],
        color="#1f77b4",
        linewidth=1.1,
        alpha=0.9,
        zorder=2,
        label="Hasil Filter FIR Manual",
    )
    ax_time.plot(
        t_ms[:zoom_t],
        y_iir[:zoom_t],
        color="#d62728",
        linestyle="--",
        linewidth=1.05,
        alpha=0.9,
        zorder=3,
        label="Hasil Filter IIR Manual",
    )
    ax_time.set_title("Perbandingan Domain Waktu Sebelum vs Sesudah Pemfilteran (0 - 40 ms)", fontweight="bold")
    ax_time.set_xlabel("Waktu (ms)")
    ax_time.set_ylabel("Akselerasi (g)")
    ax_time.set_xlim(0, 40)
    ax_time.grid(True, linestyle="--", alpha=0.4)
    ax_time.legend(loc="upper right")

    # Panel 2: Full Frequency Spectrum (0 - 6000 Hz)
    ax_spec_full.plot(
        freqs_full,
        spec_raw,
        color=dark_green,
        linewidth=0.8,
        alpha=0.65,
        zorder=1,
        label="Spektrum Mentah",
    )
    ax_spec_full.plot(
        freqs_full,
        spec_fir,
        color="#1f77b4",
        linewidth=0.95,
        alpha=0.9,
        zorder=2,
        label="Spektrum Setelah FIR Manual",
    )
    ax_spec_full.plot(
        freqs_full,
        spec_iir,
        color="#d62728",
        linestyle="--",
        linewidth=0.95,
        alpha=0.9,
        zorder=3,
        label="Spektrum Setelah IIR Manual",
    )
    ax_spec_full.set_title("Perbandingan Spektrum Frekuensi Penuh Sebelum vs Sesudah Pemfilteran (N = 32.000, fs = 12 kHz)", fontweight="bold")
    ax_spec_full.set_xlabel("Frekuensi (Hz)")
    ax_spec_full.set_ylabel("Magnitudo Terkalibrasi (g)")
    ax_spec_full.set_xlim(0, nyq)
    ax_spec_full.grid(True, linestyle="--", alpha=0.4)
    ax_spec_full.legend(loc="upper right")

    # Panel 3: Close-Up on Lower Transition Band (2.100 - 2.550 Hz) where Raw, FIR, and IIR diverge clearly
    zoom_f_low, zoom_f_high = 2100.0, 2550.0
    mask_zoom = (freqs_full >= zoom_f_low) & (freqs_full <= zoom_f_high)
    f_z = freqs_full[mask_zoom]

    ax_spec_zoom.plot(
        f_z,
        spec_raw[mask_zoom],
        color=dark_green,
        linewidth=1.5,
        alpha=0.65,
        zorder=1,
        label="Spektrum Mentah (Hijau Gelap)",
    )
    ax_spec_zoom.plot(
        f_z,
        spec_fir[mask_zoom],
        color="#1f77b4",
        linestyle="-",
        linewidth=1.35,
        marker="o",
        markersize=2.8,
        markevery=3,
        zorder=2,
        label="Spektrum Setelah FIR Manual (Roll-off Tajam)",
    )
    ax_spec_zoom.plot(
        f_z,
        spec_iir[mask_zoom],
        color="#d62728",
        linestyle="--",
        linewidth=1.35,
        marker="^",
        markerfacecolor="none",
        markersize=3.8,
        markevery=3,
        zorder=3,
        label="Spektrum Setelah IIR Manual (Roll-off Landai)",
    )
    ax_spec_zoom.axvline(fp_low, color="#111111", linestyle=":", linewidth=1.3, label="Batas Passband Bawah (2.400 Hz)")
    ax_spec_zoom.set_title("Close-Up Daerah Transisi Bawah (2.100 - 2.550 Hz): Perbedaan Redaman Mentah, FIR, dan IIR", fontweight="bold")
    ax_spec_zoom.set_xlabel("Frekuensi (Hz)")
    ax_spec_zoom.set_ylabel("Magnitudo Terkalibrasi (g)")
    ax_spec_zoom.set_xlim(zoom_f_low, zoom_f_high)
    ax_spec_zoom.grid(True, linestyle="--", alpha=0.4)
    ax_spec_zoom.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(fig_dir / "fig4b_filtered_results.png")
    plt.close(fig)
    print(f"[OK] Grafik tersimpan di: {fig_dir / 'fig4b_filtered_results.png'}")


if __name__ == "__main__":
    main()