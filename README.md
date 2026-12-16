# Rolling Bearing Outer Race Fault Detection via Spectral Analysis & Causal FIR/IIR Digital Filtering

Digital Signal Processing (DSP) pipeline for diagnosing **Outer Race Faults (ORF)** in rolling bearings using the **Case Western Reserve University (CWRU) Bearing Dataset** (`0 HP`, `1,797 RPM`, $f_s = 12\text{ kHz}$, $N = 32{,}000$). All core transforms and digital filters are implemented from first principles in Python (`numpy`, `scipy`, `matplotlib`) and accompanied by a compiled IEEE-style LaTeX report (`PSD.pdf`).

---

## Project Objectives & Scope

1. **System & Time-Domain Characterization (`part1_acquisition.py`)**
   - Compares healthy baseline vibration (`97.mat` / `X097_DE_time`) against a `0.007"` Drive-End Outer Race Fault (`130.mat` / `X130_DE_time`) recorded on an SKF 6205-2RS JEM bearing.
   - Evaluates Nyquist frequency ($f_{\text{Nyquist}} = 6{,}000\text{ Hz}$), full-record frequency resolution ($\Delta f = 0.3750\text{ Hz}$), RMS amplitude jump ($0.0736\text{ g} \rightarrow 0.6621\text{ g}$, $\approx 9\times$), peak-to-peak growth ($0.5349\text{ g} \rightarrow 6.7601\text{ g}$), and periodic impact spikes every $\approx 9.3\text{ ms}$ ($1 / 107.36\text{ Hz} = 9.31\text{ ms}$).

2. **From-Scratch Discrete Fourier Transform (`part2_dft.py`)**
   - Computes the exact definition $X[k] = \sum_{n=0}^{N-1} x[n] e^{-j\frac{2\pi}{N}kn}$ after DC mean removal on a $N_{\text{seg}} = 1{,}024$ segment ($\Delta f_{\text{seg}} = 11.7188\text{ Hz}$) and verifies a $N = 5$ hand-worked numerical benchmark satisfying Parseval's theorem.
   - Maps dominant structural resonance energy to the $2.8\text{--}3.6\text{ kHz}$ band (peak $0.28644\text{ g}$ at $3{,}445.31\text{ Hz}$).

3. **FFT Verification, Windowing & Zero-Padding (`part3_fft_analysis.py`)**
   - Validates manual DFT output against `numpy.fft.fft` to double-precision accuracy ($\max |X_{\text{DFT}}[k] - X_{\text{FFT}}[k]| = 2.3707 \times 10^{-11}$, $\text{RMS error} = 3.2830 \times 10^{-12}$).
   - Benchmarks empirical execution time across $N \in \{256, 512, 1{,}024, 2{,}048, 4{,}096\}$ against $\mathcal{O}(N^2)$ and $\mathcal{O}(N \log_2 N)$, achieving a **$7{,}300.0\times$** speedup at $N = 4{,}096$.
   - Evaluates spectral leakage and main-lobe width across **Rectangular**, **Hann**, and **Hamming** windows (coherent-gain compensated) and demonstrates curve interpolation via zero-padding up to $N_{\text{FFT}} = 8{,}192$ ($\Delta f_{\text{plot}} = 1.46\text{ Hz}$).
   - Extracts full-record ($N = 32{,}000$) modulation sidebands spaced at $\approx 107.62\text{ Hz}$ around the $3{,}444.38\text{ Hz}$ carrier resonance, matching the theoretical ball-pass frequency outer race $f_{\text{BPFO}} = 107.36\text{ Hz}$ within one FFT bin.

4. **Causal Difference-Equation FIR vs. IIR Band-Pass Filtering (`part4_filters.py`)**
   - Designs and executes a **128th-order Hamming-windowed FIR** filter (129 taps) and a **9th-order Butterworth IIR** filter (19 $b$, 19 $a$ coefficients) over the target passband $F_p \in [2{,}400,\; 4{,}200]\text{ Hz}$ ($A_p \le 1.0\text{ dB}$, stopbands $< 1{,}800\text{ Hz}$ and $> 4{,}800\text{ Hz}$ with $A_s \ge 40.0\text{ dB}$) via an explicit causal difference-equation loop without `lfilter` or `filtfilt`.

---

## Key Experimental Results

### DFT vs. FFT Runtime Benchmark

| Length $N$ | Manual DFT (ms) | NumPy FFT (ms) | Speedup Ratio |
| :---: | :---: | :---: | :---: |
| 256 | 4.9904 | 0.0165 | $302.3\times$ |
| 512 | 18.0849 | 0.0222 | $815.1\times$ |
| 1,024 | 76.2169 | 0.0318 | $2{,}393.1\times$ |
| 2,048 | 226.5687 | 0.0497 | $4{,}557.6\times$ |
| 4,096 | 743.4141 | 0.1018 | $7{,}300.0\times$ |

### Causal Band-Pass Filter Comparison ($N = 32{,}000$)

| Metric | Raw Signal (`130.mat`) | Manual FIR (Order 128) | Manual IIR Butterworth (Order 9) |
| :--- | :---: | :---: | :---: |
| **Filter Structure** | — | 129 taps | 19 $b$, 19 $a$ coefficients |
| **Phase Response** | — | Linear (group delay $5.33\text{ ms}$) | Non-linear near band edges |
| **Execution Time** | — | $1{,}329.99\text{ ms}$ | **$401.53\text{ ms}$ ($3.31\times$ faster)** |
| **$2.4\text{--}4.2\text{ kHz}$ Band Energy** | $97.94\%$ | **$100.00\%$** | $99.96\%$ |

---

## Repository Structure

```text
psd_bearing_project/
├── data/                    # CWRU .mat vibration files (97.mat, 130.mat)
├── figures/                 # Generated high-DPI plots (fig1_*.png .. fig7_*.png)
├── report/                  # IEEEtran LaTeX source (main.tex) and compiled PDF
├── part1_acquisition.py     # CWRU dataset loader & time-domain impulse analysis
├── part2_dft.py             # From-scratch DFT implementation & N=5 verification
├── part3_fft_analysis.py    # FFT accuracy/runtime benchmark, windowing & zero-padding
├── part4_filters.py         # Causal difference-equation FIR & IIR band-pass filters
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

---

## Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/nuelsgames-a11y/psd_bearing_project.git
cd psd_bearing_project

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the four analysis modules in sequence
python3 part1_acquisition.py
python3 part2_dft.py
python3 part3_fft_analysis.py
python3 part4_filters.py
```

---

## Authors & Contributions

Program Studi Teknik Robotika dan Kecerdasan Buatan, Fakultas Teknologi Maju dan Multidisiplin, Universitas Airlangga:

- **Immanuel Simorangkir** (`163251063`) — Project Coordinator: CWRU dataset preprocessing, manual DFT & FFT numerical/runtime verification (`part2_dft.py`, `part3_fft_analysis.py`), and IEEE LaTeX report architecture.
- **Riannandra Raqheed Saka Agraputra Sucipto** (`163251058`) — Acquisition parameter characterization, time-domain impact analysis (`part1_acquisition.py`), and windowing/zero-padding evaluation.
- **Muhammad Farhan** (`163251022`) — Band-pass FIR/IIR specification design, causal difference-equation implementation (`part4_filters.py`), and frequency/phase/runtime comparison.

---

## References

1. Y. Chen, Q. Chen, and R. Wang, *"Bearing Fault Diagnosis Based on Vibration Envelope Spectral Characteristics,"* Applied Sciences, vol. 15, no. 4, p. 2240, Feb. 2025.
2. M. Alonso-González et al., *"Bearing Fault Diagnosis With Envelope Analysis and Machine Learning Approaches Using CWRU Dataset,"* IEEE Access, vol. 11, pp. 57796–57805, 2023.
3. Case Western Reserve University Bearing Data Center, [Seeded Fault Test Data](https://engineering.case.edu/bearingdatacenter/download-data-file).
