# Hasil Evaluasi Sistem Forensik Tesis (tesis-1.2)

Validasi silang stratified-group 5-fold diulang 50 kali (kelompok = foto sumber). Ambang T = 0.50 tetap (tidak dicari dari data). Prediksi akhir per citra = suara mayoritas dari 50 ulangan; kolom "rerata ± sd" = rerata akurasi per ulangan. Semua angka berasal dari fold uji (out-of-fold).


## Skenario A — data sampel apa adanya

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 40 | 50 | 0 | 10 | 90.0% | 100.0% | 80.0% | 88.9% | 90.0 ± 0.0% | 0.900 |
| ELA | 10 | 43 | 7 | 40 | 53.0% | 58.8% | 20.0% | 29.9% | 53.3 ± 2.3% | 0.652 |
| Local Noise Variance | 6 | 48 | 2 | 44 | 54.0% | 75.0% | 12.0% | 20.7% | 54.0 ± 0.9% | 0.466 |
| CNN MobileNetV2 | 24 | 43 | 7 | 26 | 67.0% | 77.4% | 48.0% | 59.3% | 66.8 ± 0.7% | 0.722 |
| Fusi 3 metode (Meta+Noise+CNN) | 48 | 47 | 3 | 2 | 95.0% | 94.1% | 96.0% | 95.0% | 94.6 ± 0.9% | 0.988 |
| Fusi 4 metode (+ELA, lama) | 47 | 47 | 3 | 3 | 94.0% | 94.0% | 94.0% | 94.0% | 94.7 ± 0.9% | 0.979 |
| Fusi Metadata+CNN | 47 | 47 | 3 | 3 | 94.0% | 94.0% | 94.0% | 94.0% | 93.5 ± 0.8% | 0.984 |
| Fusi Metadata+Noise | 43 | 49 | 1 | 7 | 92.0% | 97.7% | 86.0% | 91.5% | 91.7 ± 1.0% | 0.978 |
| Fusi Noise+CNN (piksel) | 26 | 41 | 9 | 24 | 67.0% | 74.3% | 52.0% | 61.2% | 66.8 ± 0.9% | 0.718 |
| Rata-rata berbobot linear (3) | 43 | 48 | 2 | 7 | 91.0% | 95.6% | 86.0% | 90.5% | 90.0 ± 1.6% | 0.958 |
| Aturan maksimum (3) | 49 | 41 | 9 | 1 | 90.0% | 84.5% | 98.0% | 90.7% | 89.5 ± 1.2% | 0.964 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 20/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 3/20 | 10/10 | 4/10 |
| Local Noise Variance | 19/20 | 20/20 | 1/20 | 0/20 | 9/10 | 5/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 4/20 | 13/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 8/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 7/10 |
| Fusi Metadata+CNN | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 20/20 | 20/20 | 20/20 | 20/20 | 9/10 | 3/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 8 | 3 | 0.2266 |
| ELA | 45 | 3 | 1.313e-10 |
| Local Noise Variance | 45 | 4 | 8.225e-10 |
| CNN MobileNetV2 | 28 | 0 | 7.451e-09 |
| Fusi 4 metode (+ELA, lama) | 2 | 1 | 1 |
| Fusi Metadata+CNN | 1 | 0 | 1 |
| Fusi Metadata+Noise | 6 | 3 | 0.5078 |
| Fusi Noise+CNN (piksel) | 28 | 0 | 7.451e-09 |

IK 95% bootstrap akurasi fusi 3 metode: 90.0%–99.0%

## Skenario B — face swap disimpan ulang sebagai JPEG q=92 (jejak PNG dihapus penyerang)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 20 | 50 | 0 | 30 | 70.0% | 100.0% | 40.0% | 57.1% | 70.0 ± 0.0% | 0.700 |
| ELA | 13 | 43 | 7 | 37 | 56.0% | 65.0% | 26.0% | 37.1% | 57.9 ± 2.4% | 0.686 |
| Local Noise Variance | 6 | 48 | 2 | 44 | 54.0% | 75.0% | 12.0% | 20.7% | 54.0 ± 0.9% | 0.466 |
| CNN MobileNetV2 | 24 | 43 | 7 | 26 | 67.0% | 77.4% | 48.0% | 59.3% | 66.8 ± 0.7% | 0.723 |
| Fusi 3 metode (Meta+Noise+CNN) | 40 | 47 | 3 | 10 | 87.0% | 93.0% | 80.0% | 86.0% | 86.9 ± 1.1% | 0.949 |
| Fusi 4 metode (+ELA, lama) | 40 | 47 | 3 | 10 | 87.0% | 93.0% | 80.0% | 86.0% | 87.5 ± 1.1% | 0.955 |
| Fusi Metadata+CNN | 40 | 47 | 3 | 10 | 87.0% | 93.0% | 80.0% | 86.0% | 86.5 ± 0.7% | 0.952 |
| Fusi Metadata+Noise | 23 | 49 | 1 | 27 | 72.0% | 95.8% | 46.0% | 62.2% | 71.7 ± 1.0% | 0.797 |
| Fusi Noise+CNN (piksel) | 26 | 41 | 9 | 24 | 67.0% | 74.3% | 52.0% | 61.2% | 66.9 ± 1.0% | 0.718 |
| Rata-rata berbobot linear (3) | 37 | 48 | 2 | 13 | 85.0% | 94.9% | 74.0% | 83.1% | 83.5 ± 1.6% | 0.923 |
| Aturan maksimum (3) | 42 | 41 | 9 | 8 | 83.0% | 82.4% | 84.0% | 83.2% | 82.5 ± 1.1% | 0.861 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 6/20 | 10/10 | 4/10 |
| Local Noise Variance | 19/20 | 20/20 | 1/20 | 0/20 | 9/10 | 5/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 4/20 | 13/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 17/20 | 20/20 | 12/20 | 10/10 | 8/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 17/20 | 20/20 | 13/20 | 10/10 | 7/10 |
| Fusi Metadata+CNN | 20/20 | 17/20 | 20/20 | 13/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 20/20 | 20/20 | 20/20 | 0/20 | 9/10 | 3/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 20 | 3 | 0.0004883 |
| ELA | 36 | 5 | 7.842e-07 |
| Local Noise Variance | 37 | 4 | 1.026e-07 |
| CNN MobileNetV2 | 21 | 1 | 1.097e-05 |
| Fusi 4 metode (+ELA, lama) | 2 | 2 | 1 |
| Fusi Metadata+CNN | 1 | 1 | 1 |
| Fusi Metadata+Noise | 18 | 3 | 0.00149 |
| Fusi Noise+CNN (piksel) | 22 | 2 | 3.588e-05 |

IK 95% bootstrap akurasi fusi 3 metode: 80.0%–93.0%

## Skenario W — seluruh citra melalui simulasi WhatsApp (1600 px, JPEG q=92, EXIF terhapus; G3 menjadi asli)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 0 | 70 | 0 | 30 | 70.0% | 0.0% | 0.0% | 0.0% | 70.0 ± 0.0% | 0.500 |
| ELA | 8 | 57 | 13 | 22 | 65.0% | 38.1% | 26.7% | 31.4% | 66.5 ± 2.7% | 0.687 |
| Local Noise Variance | 6 | 65 | 5 | 24 | 71.0% | 54.5% | 20.0% | 29.3% | 70.8 ± 1.5% | 0.530 |
| CNN MobileNetV2 | 19 | 59 | 11 | 11 | 78.0% | 63.3% | 63.3% | 63.3% | 77.8 ± 1.8% | 0.845 |
| Fusi 3 metode (Meta+Noise+CNN) | 20 | 60 | 10 | 10 | 80.0% | 66.7% | 66.7% | 66.7% | 78.5 ± 1.8% | 0.848 |
| Fusi 4 metode (+ELA, lama) | 23 | 61 | 9 | 7 | 84.0% | 71.9% | 76.7% | 74.2% | 82.5 ± 1.8% | 0.857 |
| Fusi Metadata+CNN | 19 | 58 | 12 | 11 | 77.0% | 61.3% | 63.3% | 62.3% | 77.3 ± 1.7% | 0.842 |
| Fusi Metadata+Noise | 3 | 69 | 1 | 27 | 72.0% | 75.0% | 10.0% | 17.6% | 70.2 ± 2.1% | 0.522 |
| Fusi Noise+CNN (piksel) | 23 | 55 | 15 | 7 | 78.0% | 60.5% | 76.7% | 67.6% | 77.3 ± 1.2% | 0.847 |
| Rata-rata berbobot linear (3) | 19 | 62 | 8 | 11 | 81.0% | 70.4% | 63.3% | 66.7% | 79.0 ± 1.9% | 0.846 |
| Aturan maksimum (3) | 21 | 54 | 16 | 9 | 75.0% | 56.8% | 70.0% | 62.7% | 75.4 ± 2.5% | 0.791 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 16/20 | 15/20 | 16/20 | 3/20 | 10/10 | 5/10 |
| Local Noise Variance | 18/20 | 20/20 | 18/20 | 0/20 | 9/10 | 6/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 16/20 | 12/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 16/20 | 18/20 | 16/20 | 11/20 | 10/10 | 9/10 |
| Fusi 4 metode (+ELA, lama) | 17/20 | 17/20 | 17/20 | 14/20 | 10/10 | 9/10 |
| Fusi Metadata+CNN | 16/20 | 16/20 | 16/20 | 12/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 20/20 | 20/20 | 20/20 | 0/20 | 9/10 | 3/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 20 | 10 | 0.09874 |
| ELA | 24 | 9 | 0.01353 |
| Local Noise Variance | 20 | 11 | 0.1496 |
| CNN MobileNetV2 | 5 | 3 | 0.7266 |
| Fusi 4 metode (+ELA, lama) | 3 | 7 | 0.3438 |
| Fusi Metadata+CNN | 6 | 3 | 0.5078 |
| Fusi Metadata+Noise | 19 | 11 | 0.2005 |
| Fusi Noise+CNN (piksel) | 5 | 3 | 0.7266 |

IK 95% bootstrap akurasi fusi 3 metode: 72.0%–88.0%

## Metode piksel dinilai dengan label piksel (Skenario A tanpa G3, n = 80)

G3 hanya diubah metadatanya; pikselnya identik dengan G1, sehingga ELA/noise/CNN memang tidak mungkin mendeteksinya.

| Metode | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| ELA | 7 | 43 | 7 | 23 | 62.5% | 50.0% | 23.3% | 31.8% | 0.713 |
| Local Noise Variance | 5 | 48 | 2 | 25 | 66.2% | 71.4% | 16.7% | 27.0% | 0.506 |
| CNN MobileNetV2 | 20 | 43 | 7 | 10 | 78.8% | 74.1% | 66.7% | 70.2% | 0.845 |
| Fusi Noise+CNN (piksel) | 22 | 41 | 9 | 8 | 78.8% | 71.0% | 73.3% | 72.1% | 0.841 |

## Bobot fusi (log-odds) rerata ± sd dari 250 fold

* Metadata: 1.857 ± 0.039
* Local Noise Variance: 0.882 ± 0.232
* CNN MobileNetV2: 1.066 ± 0.025
* b0: 0.511 ± 0.139
