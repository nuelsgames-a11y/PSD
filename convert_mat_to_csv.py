import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat


def convert_mat_to_csv(mat_path: Path, csv_path: Path, fs: float = 12000.0, max_samples: int | None = None) -> pd.DataFrame:
    mat = loadmat(mat_path)
    data_keys = [k for k in mat.keys() if not k.startswith("__")]

    de_keys = [k for k in data_keys if k.endswith("_DE_time")]
    fe_keys = [k for k in data_keys if k.endswith("_FE_time")]
    rpm_keys = [k for k in data_keys if k.endswith("RPM")]

    if not de_keys:
        raise ValueError(f"Variabel *_DE_time tidak ditemukan di {mat_path}. Key tersedia: {data_keys}")

    de = mat[de_keys[0]].ravel().astype(np.float64)
    if max_samples is not None:
        de = de[:max_samples]

    n = len(de)
    columns: dict[str, np.ndarray | float] = {
        "sample": np.arange(n),
        "time_s": np.arange(n) / fs,
        "DE_time": de,
    }

    if fe_keys:
        fe = mat[fe_keys[0]].ravel().astype(np.float64)
        columns["FE_time"] = fe[:n]

    if rpm_keys:
        columns["RPM"] = float(mat[rpm_keys[0]].ravel()[0])

    df = pd.DataFrame(columns)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"[OK] {mat_path} -> {csv_path} ({len(df)} baris, kolom: {list(df.columns)})")
    return df


def plot_original_data(dfs: dict[str, pd.DataFrame], out_plot: Path, fs: float = 12000.0) -> None:
    if not dfs:
        print("[SKIP] Tidak ada data untuk di-plot.")
        return

    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), dpi=300)

    colors = {"97": "#1f77b4", "130": "#d62728"}
    labels = {
        "97": "CWRU 97 (Normal Baseline, 0 HP, 1797 RPM)",
        "130": "CWRU 130 (Outer Race Fault 0.007 in, 0 HP, 1797 RPM)",
    }

    for stem, df in dfs.items():
        axes[0].plot(
            df["time_s"],
            df["DE_time"],
            linewidth=0.5,
            alpha=0.85,
            color=colors.get(stem),
            label=labels.get(stem, f"CWRU {stem}"),
        )

    axes[0].set_title(
        f"Original Data Plot — Sinyal Getaran Mentah CWRU (fs = {fs/1000:.0f} kHz)",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel("Waktu (detik)")
    axes[0].set_ylabel("Akselerasi DE (g)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="upper right")

    zoom_samples = int(0.05 * fs)
    for stem, df in dfs.items():
        sub = df.iloc[:zoom_samples]
        axes[1].plot(
            sub["time_s"] * 1000.0,
            sub["DE_time"],
            linewidth=0.9,
            alpha=0.9,
            color=colors.get(stem),
            label=labels.get(stem, f"CWRU {stem}"),
        )

    axes[1].set_title("Original Data Plot — Zoom Segmen Awal (0 - 50 ms)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Waktu (ms)")
    axes[1].set_ylabel("Akselerasi DE (g)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(out_plot)
    plt.close(fig)
    print(f"[OK] Grafik original data tersimpan di: {out_plot}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Konversi berkas .mat CWRU menjadi .csv dan buat original data plot")
    parser.add_argument(
        "inputs",
        nargs="*",
        default=["data/97.mat", "data/130.mat"],
        help="Daftar berkas .mat input (default: data/97.mat data/130.mat)",
    )
    parser.add_argument("--fs", type=float, default=12000.0, help="Frekuensi sampling dalam Hz (default: 12000.0)")
    parser.add_argument("--max-samples", type=int, default=32000, help="Batas jumlah sampel (default: 32000)")
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Direktori tujuan CSV (default: data/)")
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("figures/original_data_plot.png"),
        help="Path output grafik original data (default: figures/original_data_plot.png)",
    )
    args = parser.parse_args()

    converted: dict[str, pd.DataFrame] = {}
    for item in args.inputs:
        mat_file = Path(item)
        if not mat_file.exists():
            print(f"[SKIP] Berkas tidak ditemukan: {mat_file}")
            continue
        out_csv = args.out_dir / f"{mat_file.stem}.csv"
        converted[mat_file.stem] = convert_mat_to_csv(mat_file, out_csv, fs=args.fs, max_samples=args.max_samples)

    plot_original_data(converted, args.plot_path, fs=args.fs)


if __name__ == "__main__":
    main()
