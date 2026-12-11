# Proyek UAS Pengolahan Sinyal Digital — Analisis Getaran Rolling Bearing

Analisis domain waktu dan frekuensi (DFT Manual, FFT, Windowing, Zero-Padding, serta Desain Filter FIR & IIR dari persamaan beda) pada sinyal getaran rolling bearing (`0.25 Hp`, `fs = 32 kHz`, `N = 32.000`).

## Struktur Direktori
- `data/` — Dataset sinyal terisolasi (`normal_025hp_sinal2_2.txt` dan `fault_or_025hp_072mm_1.txt`)
- `figures/` — Grafik hasil pemrosesan untuk laporan IEEE
- `part1_acquisition.py` — Bagian 1: Karakterisasi akuisisi & plot domain waktu
- `part2_dft.py` — Bagian 2: Implementasi DFT manual dari definisi (N = 1024)
- `part3_fft_analysis.py` — Bagian 3: Verifikasi FFT, benchmark O(N^2) vs O(N log N), windowing, zero-padding
- `part4_filters.py` — Bagian 4: Implementasi persamaan beda filter FIR & IIR manual

## Cara Menjalankan
```bash
python3 part1_acquisition.py
python3 part2_dft.py
python3 part3_fft_analysis.py
python3 part4_filters.py
