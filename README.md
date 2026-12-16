# Proyek UAS Pengolahan Sinyal Digital — Analisis Getaran Rolling Bearing (CWRU)

Analisis domain waktu dan frekuensi (DFT Manual, FFT, Windowing, Zero-Padding, serta desain dan implementasi persamaan beda filter FIR & IIR secara mandiri) untuk deteksi kerusakan outer race pada sinyal getaran rolling bearing (0 HP, 1.797 RPM, fs = 12 kHz, N = 32.000).

## Rujukan Akademik Utama
- Paper: Y. Chen, Q. Chen, dan R. Wang, "Bearing Fault Diagnosis Based on Vibration Envelope Spectral Characteristics," Applied Sciences, vol. 15, no. 4, p. 2240, Feb. 2025. DOI: 10.3390/app15042240
- Dataset: Case Western Reserve University (CWRU) Bearing Data Center (97.mat Normal Baseline & 130.mat Outer Race Fault 0.007")

## Struktur Direktori
- data/97.mat : CWRU Normal Baseline (0 HP, 1797 RPM, X097_DE_time)
- data/130.mat : CWRU Outer Race Fault 0.007" (0 HP, 1797 RPM, X130_DE_time)
- figures/ : Grafik hasil pemrosesan (fig1 sampai fig4b) untuk laporan IEEE
- part1_acquisition.py : Bagian 1 - Karakterisasi akuisisi data & plot domain waktu
- part2_dft.py : Bagian 2 - Implementasi DFT manual dari definisi (tanpa np.fft)
- part3_fft_analysis.py : Bagian 3 - Verifikasi FFT, benchmark waktu, windowing, zero-padding
- part4_filters.py : Bagian 4 - Implementasi persamaan beda filter FIR & IIR manual
- requirements.txt : Daftar dependensi Python

## Cara Menjalankan
1. pip install -r requirements.txt
2. python3 part1_acquisition.py
3. python3 part2_dft.py
4. python3 part3_fft_analysis.py
5. python3 part4_filters.py
