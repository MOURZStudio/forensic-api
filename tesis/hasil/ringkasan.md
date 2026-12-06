# Hasil Evaluasi Sistem Forensik Tesis (tesis-1.1)

Validasi silang stratified-group 5-fold diulang 50 kali (kelompok = foto sumber). Ambang T = 0.50 tetap (tidak dicari dari data). Prediksi akhir per citra = suara mayoritas dari 50 ulangan; kolom "rerata ± sd" = rerata akurasi per ulangan. Semua angka berasal dari fold uji (out-of-fold).


## Skenario A — data sampel apa adanya

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 40 | 50 | 0 | 10 | 90.0% | 100.0% | 80.0% | 88.9% | 90.0 ± 0.0% | 0.900 |
| ELA | 10 | 43 | 7 | 40 | 53.0% | 58.8% | 20.0% | 29.9% | 53.3 ± 2.3% | 0.652 |
| Local Noise Variance | 22 | 46 | 4 | 28 | 68.0% | 84.6% | 44.0% | 57.9% | 66.9 ± 2.8% | 0.714 |
| CNN MobileNetV2 | 17 | 45 | 5 | 33 | 62.0% | 77.3% | 34.0% | 47.2% | 61.8 ± 0.7% | 0.668 |
| Fusi 3 metode (Meta+Noise+CNN) | 47 | 48 | 2 | 3 | 95.0% | 95.9% | 94.0% | 94.9% | 93.6 ± 1.2% | 0.982 |
| Fusi 4 metode (+ELA, lama) | 47 | 48 | 2 | 3 | 95.0% | 95.9% | 94.0% | 94.9% | 93.4 ± 1.2% | 0.980 |
| Fusi Metadata+CNN | 48 | 47 | 3 | 2 | 95.0% | 94.1% | 96.0% | 95.0% | 94.8 ± 0.7% | 0.988 |
| Fusi Metadata+Noise | 44 | 48 | 2 | 6 | 92.0% | 95.7% | 88.0% | 91.7% | 91.1 ± 1.1% | 0.952 |
| Fusi Noise+CNN (piksel) | 25 | 42 | 8 | 25 | 67.0% | 75.8% | 50.0% | 60.2% | 67.5 ± 1.5% | 0.743 |
| Rata-rata berbobot linear (3) | 36 | 48 | 2 | 14 | 84.0% | 94.7% | 72.0% | 81.8% | 85.0 ± 2.0% | 0.961 |
| Aturan maksimum (3) | 49 | 43 | 7 | 1 | 92.0% | 87.5% | 98.0% | 92.5% | 91.2 ± 1.2% | 0.984 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 20/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 3/20 | 10/10 | 4/10 |
| Local Noise Variance | 18/20 | 19/20 | 2/20 | 16/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 18/20 | 17/20 | 2/20 | 7/20 | 10/10 | 8/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 18/20 | 20/20 | 20/20 | 10/10 | 7/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 18/20 | 20/20 | 20/20 | 10/10 | 7/10 |
| Fusi Metadata+CNN | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 8/10 |
| Fusi Metadata+Noise | 20/20 | 19/20 | 20/20 | 20/20 | 9/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 7 | 2 | 0.1797 |
| ELA | 44 | 2 | 3.075e-11 |
| Local Noise Variance | 28 | 1 | 1.118e-07 |
| CNN MobileNetV2 | 35 | 2 | 1.024e-08 |
| Fusi 4 metode (+ELA, lama) | 0 | 0 | 1 |
| Fusi Metadata+CNN | 2 | 2 | 1 |
| Fusi Metadata+Noise | 4 | 1 | 0.375 |
| Fusi Noise+CNN (piksel) | 28 | 0 | 7.451e-09 |

IK 95% bootstrap akurasi fusi 3 metode: 90.0%–99.0%

## Skenario B — face swap disimpan ulang sebagai JPEG q=92 (jejak PNG dihapus penyerang)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 20 | 50 | 0 | 30 | 70.0% | 100.0% | 40.0% | 57.1% | 70.0 ± 0.0% | 0.700 |
| ELA | 13 | 43 | 7 | 37 | 56.0% | 65.0% | 26.0% | 37.1% | 57.9 ± 2.4% | 0.686 |
| Local Noise Variance | 22 | 46 | 4 | 28 | 68.0% | 84.6% | 44.0% | 57.9% | 66.9 ± 2.8% | 0.714 |
| CNN MobileNetV2 | 17 | 45 | 5 | 33 | 62.0% | 77.3% | 34.0% | 47.2% | 61.8 ± 0.8% | 0.671 |
| Fusi 3 metode (Meta+Noise+CNN) | 41 | 48 | 2 | 9 | 89.0% | 95.3% | 82.0% | 88.2% | 87.7 ± 1.4% | 0.954 |
| Fusi 4 metode (+ELA, lama) | 41 | 48 | 2 | 9 | 89.0% | 95.3% | 82.0% | 88.2% | 87.4 ± 1.5% | 0.954 |
| Fusi Metadata+CNN | 35 | 47 | 3 | 15 | 82.0% | 92.1% | 70.0% | 79.5% | 81.9 ± 0.8% | 0.920 |
| Fusi Metadata+Noise | 40 | 48 | 2 | 10 | 88.0% | 95.2% | 80.0% | 87.0% | 87.3 ± 2.9% | 0.936 |
| Fusi Noise+CNN (piksel) | 25 | 42 | 8 | 25 | 67.0% | 75.8% | 50.0% | 60.2% | 67.6 ± 1.5% | 0.744 |
| Rata-rata berbobot linear (3) | 28 | 48 | 2 | 22 | 76.0% | 93.3% | 56.0% | 70.0% | 77.6 ± 1.9% | 0.942 |
| Aturan maksimum (3) | 45 | 43 | 7 | 5 | 88.0% | 86.5% | 90.0% | 88.2% | 87.4 ± 2.6% | 0.942 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 6/20 | 10/10 | 4/10 |
| Local Noise Variance | 18/20 | 19/20 | 2/20 | 16/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 18/20 | 17/20 | 2/20 | 7/20 | 10/10 | 8/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 18/20 | 20/20 | 14/20 | 10/10 | 7/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 18/20 | 20/20 | 14/20 | 10/10 | 7/10 |
| Fusi Metadata+CNN | 20/20 | 17/20 | 20/20 | 7/20 | 10/10 | 8/10 |
| Fusi Metadata+Noise | 20/20 | 19/20 | 20/20 | 16/20 | 9/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 21 | 2 | 6.604e-05 |
| ELA | 37 | 4 | 1.026e-07 |
| Local Noise Variance | 25 | 4 | 0.0001037 |
| CNN MobileNetV2 | 29 | 2 | 4.629e-07 |
| Fusi 4 metode (+ELA, lama) | 0 | 0 | 1 |
| Fusi Metadata+CNN | 9 | 2 | 0.06543 |
| Fusi Metadata+Noise | 5 | 4 | 1 |
| Fusi Noise+CNN (piksel) | 23 | 1 | 2.98e-06 |

IK 95% bootstrap akurasi fusi 3 metode: 83.0%–95.0%

## Skenario W — seluruh citra melalui simulasi WhatsApp (1600 px, JPEG q=92, EXIF terhapus; G3 menjadi asli)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 0 | 70 | 0 | 30 | 70.0% | 0.0% | 0.0% | 0.0% | 70.0 ± 0.0% | 0.500 |
| ELA | 8 | 57 | 13 | 22 | 65.0% | 38.1% | 26.7% | 31.4% | 66.5 ± 2.7% | 0.687 |
| Local Noise Variance | 10 | 64 | 6 | 20 | 74.0% | 62.5% | 33.3% | 43.5% | 72.4 ± 2.1% | 0.748 |
| CNN MobileNetV2 | 14 | 61 | 9 | 16 | 75.0% | 60.9% | 46.7% | 52.8% | 75.8 ± 1.3% | 0.757 |
| Fusi 3 metode (Meta+Noise+CNN) | 17 | 61 | 9 | 13 | 78.0% | 65.4% | 56.7% | 60.7% | 76.8 ± 2.2% | 0.840 |
| Fusi 4 metode (+ELA, lama) | 17 | 61 | 9 | 13 | 78.0% | 65.4% | 56.7% | 60.7% | 76.2 ± 2.5% | 0.837 |
| Fusi Metadata+CNN | 14 | 61 | 9 | 16 | 75.0% | 60.9% | 46.7% | 52.8% | 75.9 ± 1.4% | 0.756 |
| Fusi Metadata+Noise | 10 | 64 | 6 | 20 | 74.0% | 62.5% | 33.3% | 43.5% | 71.8 ± 2.4% | 0.747 |
| Fusi Noise+CNN (piksel) | 22 | 57 | 13 | 8 | 79.0% | 62.9% | 73.3% | 67.7% | 77.8 ± 2.1% | 0.832 |
| Rata-rata berbobot linear (3) | 11 | 61 | 9 | 19 | 72.0% | 55.0% | 36.7% | 44.0% | 71.2 ± 2.8% | 0.849 |
| Aturan maksimum (3) | 19 | 58 | 12 | 11 | 77.0% | 61.3% | 63.3% | 62.3% | 76.3 ± 2.4% | 0.831 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 16/20 | 15/20 | 16/20 | 3/20 | 10/10 | 5/10 |
| Local Noise Variance | 18/20 | 19/20 | 18/20 | 6/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 17/20 | 17/20 | 17/20 | 6/20 | 10/10 | 8/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 17/20 | 18/20 | 17/20 | 11/20 | 9/10 | 6/10 |
| Fusi 4 metode (+ELA, lama) | 17/20 | 18/20 | 17/20 | 11/20 | 9/10 | 6/10 |
| Fusi Metadata+CNN | 17/20 | 17/20 | 17/20 | 6/20 | 10/10 | 8/10 |
| Fusi Metadata+Noise | 18/20 | 19/20 | 18/20 | 6/20 | 9/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 17 | 9 | 0.1686 |
| ELA | 18 | 5 | 0.01062 |
| Local Noise Variance | 7 | 3 | 0.3438 |
| CNN MobileNetV2 | 9 | 6 | 0.6072 |
| Fusi 4 metode (+ELA, lama) | 0 | 0 | 1 |
| Fusi Metadata+CNN | 9 | 6 | 0.6072 |
| Fusi Metadata+Noise | 7 | 3 | 0.3438 |
| Fusi Noise+CNN (piksel) | 4 | 5 | 1 |

IK 95% bootstrap akurasi fusi 3 metode: 69.0%–86.0%

## Metode piksel dinilai dengan label piksel (Skenario A tanpa G3, n = 80)

G3 hanya diubah metadatanya; pikselnya identik dengan G1, sehingga ELA/noise/CNN memang tidak mungkin mendeteksinya.

| Metode | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| ELA | 7 | 43 | 7 | 23 | 62.5% | 50.0% | 23.3% | 31.8% | 0.713 |
| Local Noise Variance | 20 | 46 | 4 | 10 | 82.5% | 83.3% | 66.7% | 74.1% | 0.825 |
| CNN MobileNetV2 | 15 | 45 | 5 | 15 | 75.0% | 75.0% | 50.0% | 60.0% | 0.763 |
| Fusi Noise+CNN (piksel) | 22 | 42 | 8 | 8 | 80.0% | 73.3% | 73.3% | 73.3% | 0.873 |

## Bobot fusi (log-odds) rerata ± sd dari 250 fold

* Metadata: 1.796 ± 0.073
* Local Noise Variance: 1.061 ± 0.141
* CNN MobileNetV2: 0.992 ± 0.114
* b0: 0.578 ± 0.186
