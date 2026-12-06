# Hasil Evaluasi Sistem Forensik Tesis (tesis-1.1)

Validasi silang stratified-group 5-fold diulang 50 kali (kelompok = foto sumber). Ambang T = 0.50 tetap (tidak dicari dari data). Prediksi akhir per citra = suara mayoritas dari 50 ulangan; kolom "rerata ± sd" = rerata akurasi per ulangan. Semua angka berasal dari fold uji (out-of-fold).


## Skenario A — data sampel apa adanya

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 40 | 50 | 0 | 10 | 90.0% | 100.0% | 80.0% | 88.9% | 90.0 ± 0.0% | 0.900 |
| ELA | 10 | 43 | 7 | 40 | 53.0% | 58.8% | 20.0% | 29.9% | 53.3 ± 2.3% | 0.652 |
| Local Noise Variance | 22 | 46 | 4 | 28 | 68.0% | 84.6% | 44.0% | 57.9% | 66.9 ± 2.8% | 0.714 |
| CNN MobileNetV2 | 13 | 47 | 3 | 37 | 60.0% | 81.2% | 26.0% | 39.4% | 60.2 ± 1.1% | 0.648 |
| Fusi 3 metode (Meta+Noise+CNN) | 46 | 45 | 5 | 4 | 91.0% | 90.2% | 92.0% | 91.1% | 92.5 ± 1.5% | 0.982 |
| Fusi 4 metode (+ELA, lama) | 46 | 46 | 4 | 4 | 92.0% | 92.0% | 92.0% | 92.0% | 92.6 ± 1.7% | 0.982 |
| Fusi Metadata+CNN | 49 | 47 | 3 | 1 | 96.0% | 94.2% | 98.0% | 96.1% | 95.9 ± 1.0% | 0.990 |
| Fusi Metadata+Noise | 44 | 48 | 2 | 6 | 92.0% | 95.7% | 88.0% | 91.7% | 91.1 ± 1.1% | 0.952 |
| Fusi Noise+CNN (piksel) | 27 | 42 | 8 | 23 | 69.0% | 77.1% | 54.0% | 63.5% | 67.9 ± 1.5% | 0.706 |
| Rata-rata berbobot linear (3) | 35 | 49 | 1 | 15 | 84.0% | 97.2% | 70.0% | 81.4% | 85.1 ± 2.0% | 0.967 |
| Aturan maksimum (3) | 49 | 43 | 7 | 1 | 92.0% | 87.5% | 98.0% | 92.5% | 90.7 ± 1.2% | 0.984 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 20/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 3/20 | 10/10 | 4/10 |
| Local Noise Variance | 18/20 | 19/20 | 2/20 | 16/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 20/20 | 19/20 | 0/20 | 4/20 | 8/10 | 9/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 16/20 | 20/20 | 20/20 | 9/10 | 6/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 16/20 | 20/20 | 20/20 | 10/10 | 6/10 |
| Fusi Metadata+CNN | 20/20 | 19/20 | 20/20 | 20/20 | 8/10 | 9/10 |
| Fusi Metadata+Noise | 20/20 | 19/20 | 20/20 | 20/20 | 9/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 6 | 5 | 1 |
| ELA | 42 | 4 | 5.1e-09 |
| Local Noise Variance | 26 | 3 | 1.524e-05 |
| CNN MobileNetV2 | 39 | 8 | 5.54e-06 |
| Fusi 4 metode (+ELA, lama) | 0 | 1 | 1 |
| Fusi Metadata+CNN | 3 | 8 | 0.2266 |
| Fusi Metadata+Noise | 2 | 3 | 1 |
| Fusi Noise+CNN (piksel) | 23 | 1 | 2.98e-06 |

IK 95% bootstrap akurasi fusi 3 metode: 85.0%–96.0%

## Skenario B — face swap disimpan ulang sebagai JPEG q=92 (jejak PNG dihapus penyerang)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 20 | 50 | 0 | 30 | 70.0% | 100.0% | 40.0% | 57.1% | 70.0 ± 0.0% | 0.700 |
| ELA | 13 | 43 | 7 | 37 | 56.0% | 65.0% | 26.0% | 37.1% | 57.9 ± 2.4% | 0.686 |
| Local Noise Variance | 22 | 46 | 4 | 28 | 68.0% | 84.6% | 44.0% | 57.9% | 66.9 ± 2.8% | 0.714 |
| CNN MobileNetV2 | 13 | 47 | 3 | 37 | 60.0% | 81.2% | 26.0% | 39.4% | 60.2 ± 1.1% | 0.650 |
| Fusi 3 metode (Meta+Noise+CNN) | 41 | 45 | 5 | 9 | 86.0% | 89.1% | 82.0% | 85.4% | 87.8 ± 1.9% | 0.941 |
| Fusi 4 metode (+ELA, lama) | 42 | 46 | 4 | 8 | 88.0% | 91.3% | 84.0% | 87.5% | 88.3 ± 2.0% | 0.940 |
| Fusi Metadata+CNN | 33 | 47 | 3 | 17 | 80.0% | 91.7% | 66.0% | 76.7% | 80.0 ± 1.2% | 0.908 |
| Fusi Metadata+Noise | 40 | 48 | 2 | 10 | 88.0% | 95.2% | 80.0% | 87.0% | 87.3 ± 2.9% | 0.936 |
| Fusi Noise+CNN (piksel) | 27 | 42 | 8 | 23 | 69.0% | 77.1% | 54.0% | 63.5% | 67.9 ± 1.5% | 0.706 |
| Rata-rata berbobot linear (3) | 32 | 49 | 1 | 18 | 81.0% | 97.0% | 64.0% | 77.1% | 80.8 ± 1.9% | 0.935 |
| Aturan maksimum (3) | 45 | 43 | 7 | 5 | 88.0% | 86.5% | 90.0% | 88.2% | 87.1 ± 2.3% | 0.950 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 6/20 | 10/10 | 4/10 |
| Local Noise Variance | 18/20 | 19/20 | 2/20 | 16/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 20/20 | 19/20 | 0/20 | 4/20 | 8/10 | 9/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 16/20 | 20/20 | 15/20 | 9/10 | 6/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 16/20 | 20/20 | 16/20 | 10/10 | 6/10 |
| Fusi Metadata+CNN | 20/20 | 19/20 | 20/20 | 4/20 | 8/10 | 9/10 |
| Fusi Metadata+Noise | 20/20 | 19/20 | 20/20 | 16/20 | 9/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 21 | 5 | 0.002494 |
| ELA | 35 | 5 | 1.383e-06 |
| Local Noise Variance | 22 | 4 | 0.0005335 |
| CNN MobileNetV2 | 34 | 8 | 6.877e-05 |
| Fusi 4 metode (+ELA, lama) | 0 | 2 | 0.5 |
| Fusi Metadata+CNN | 14 | 8 | 0.2863 |
| Fusi Metadata+Noise | 2 | 4 | 0.6875 |
| Fusi Noise+CNN (piksel) | 20 | 3 | 0.0004883 |

IK 95% bootstrap akurasi fusi 3 metode: 79.0%–93.0%

## Skenario W — seluruh citra melalui simulasi WhatsApp (1600 px, JPEG q=92, EXIF terhapus; G3 menjadi asli)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 0 | 70 | 0 | 30 | 70.0% | 0.0% | 0.0% | 0.0% | 70.0 ± 0.0% | 0.500 |
| ELA | 8 | 57 | 13 | 22 | 65.0% | 38.1% | 26.7% | 31.4% | 66.5 ± 2.7% | 0.687 |
| Local Noise Variance | 10 | 64 | 6 | 20 | 74.0% | 62.5% | 33.3% | 43.5% | 72.4 ± 2.1% | 0.748 |
| CNN MobileNetV2 | 12 | 65 | 5 | 18 | 77.0% | 70.6% | 40.0% | 51.1% | 77.9 ± 2.1% | 0.758 |
| Fusi 3 metode (Meta+Noise+CNN) | 17 | 61 | 9 | 13 | 78.0% | 65.4% | 56.7% | 60.7% | 77.9 ± 3.7% | 0.773 |
| Fusi 4 metode (+ELA, lama) | 17 | 59 | 11 | 13 | 76.0% | 60.7% | 56.7% | 58.6% | 75.4 ± 3.5% | 0.756 |
| Fusi Metadata+CNN | 12 | 65 | 5 | 18 | 77.0% | 70.6% | 40.0% | 51.1% | 77.5 ± 2.3% | 0.755 |
| Fusi Metadata+Noise | 10 | 64 | 6 | 20 | 74.0% | 62.5% | 33.3% | 43.5% | 71.8 ± 2.4% | 0.747 |
| Fusi Noise+CNN (piksel) | 22 | 52 | 18 | 8 | 74.0% | 55.0% | 73.3% | 62.9% | 75.0 ± 2.2% | 0.757 |
| Rata-rata berbobot linear (3) | 10 | 64 | 6 | 20 | 74.0% | 62.5% | 33.3% | 43.5% | 74.3 ± 1.8% | 0.775 |
| Aturan maksimum (3) | 15 | 59 | 11 | 15 | 74.0% | 57.7% | 50.0% | 53.6% | 73.4 ± 2.8% | 0.785 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 16/20 | 15/20 | 16/20 | 3/20 | 10/10 | 5/10 |
| Local Noise Variance | 18/20 | 19/20 | 18/20 | 6/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 19/20 | 19/20 | 19/20 | 4/20 | 8/10 | 8/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 18/20 | 16/20 | 18/20 | 11/20 | 9/10 | 6/10 |
| Fusi 4 metode (+ELA, lama) | 17/20 | 16/20 | 17/20 | 11/20 | 9/10 | 6/10 |
| Fusi Metadata+CNN | 19/20 | 19/20 | 19/20 | 4/20 | 8/10 | 8/10 |
| Fusi Metadata+Noise | 18/20 | 19/20 | 18/20 | 6/20 | 9/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 17 | 9 | 0.1686 |
| ELA | 16 | 3 | 0.004425 |
| Local Noise Variance | 8 | 4 | 0.3877 |
| CNN MobileNetV2 | 12 | 11 | 1 |
| Fusi 4 metode (+ELA, lama) | 2 | 0 | 0.5 |
| Fusi Metadata+CNN | 12 | 11 | 1 |
| Fusi Metadata+Noise | 8 | 4 | 0.3877 |
| Fusi Noise+CNN (piksel) | 9 | 5 | 0.424 |

IK 95% bootstrap akurasi fusi 3 metode: 70.0%–86.0%

## Metode piksel dinilai dengan label piksel (Skenario A tanpa G3, n = 80)

G3 hanya diubah metadatanya; pikselnya identik dengan G1, sehingga ELA/noise/CNN memang tidak mungkin mendeteksinya.

| Metode | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| ELA | 7 | 43 | 7 | 23 | 62.5% | 50.0% | 23.3% | 31.8% | 0.713 |
| Local Noise Variance | 20 | 46 | 4 | 10 | 82.5% | 83.3% | 66.7% | 74.1% | 0.825 |
| CNN MobileNetV2 | 13 | 47 | 3 | 17 | 75.0% | 81.2% | 43.3% | 56.5% | 0.754 |
| Fusi Noise+CNN (piksel) | 24 | 42 | 8 | 6 | 82.5% | 75.0% | 80.0% | 77.4% | 0.831 |

## Bobot fusi (log-odds) rerata ± sd dari 250 fold

* Metadata: 1.825 ± 0.183
* Local Noise Variance: 1.139 ± 0.156
* CNN MobileNetV2: 0.978 ± 0.166
* b0: 0.608 ± 0.153
