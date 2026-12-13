# Hasil Evaluasi Sistem Forensik Tesis (tesis-1.2)

Validasi silang stratified-group 5-fold diulang 50 kali (kelompok = foto sumber). Ambang T = 0.50 tetap (tidak dicari dari data). Prediksi akhir per citra = suara mayoritas dari 50 ulangan; kolom "rerata ± sd" = rerata akurasi per ulangan. Semua angka berasal dari fold uji (out-of-fold).


## Skenario A — data sampel apa adanya

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 40 | 50 | 0 | 10 | 90.0% | 100.0% | 80.0% | 88.9% | 90.0 ± 0.0% | 0.900 |
| ELA | 10 | 43 | 7 | 40 | 53.0% | 58.8% | 20.0% | 29.9% | 53.3 ± 2.3% | 0.652 |
| Local Noise Variance | 0 | 50 | 0 | 50 | 50.0% | 0.0% | 0.0% | 0.0% | 49.8 ± 0.5% | 0.452 |
| CNN MobileNetV2 | 24 | 43 | 7 | 26 | 67.0% | 77.4% | 48.0% | 59.3% | 66.8 ± 0.7% | 0.722 |
| Fusi 3 metode (Meta+Noise+CNN) | 47 | 47 | 3 | 3 | 94.0% | 94.0% | 94.0% | 94.0% | 93.4 ± 0.7% | 0.984 |
| Fusi 4 metode (+ELA, lama) | 48 | 47 | 3 | 2 | 95.0% | 94.1% | 96.0% | 95.0% | 94.7 ± 0.8% | 0.979 |
| Fusi Metadata+CNN | 47 | 47 | 3 | 3 | 94.0% | 94.0% | 94.0% | 94.0% | 93.5 ± 0.8% | 0.984 |
| Fusi Metadata+Noise | 40 | 50 | 0 | 10 | 90.0% | 100.0% | 80.0% | 88.9% | 89.8 ± 0.5% | 0.894 |
| Fusi Noise+CNN (piksel) | 28 | 40 | 10 | 22 | 68.0% | 73.7% | 56.0% | 63.6% | 67.5 ± 0.7% | 0.720 |
| Rata-rata berbobot linear (3) | 47 | 47 | 3 | 3 | 94.0% | 94.0% | 94.0% | 94.0% | 92.2 ± 1.7% | 0.953 |
| Aturan maksimum (3) | 47 | 43 | 7 | 3 | 90.0% | 87.0% | 94.0% | 90.4% | 89.6 ± 0.9% | 0.918 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 20/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 3/20 | 10/10 | 4/10 |
| Local Noise Variance | 20/20 | 20/20 | 0/20 | 0/20 | 10/10 | 0/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 4/20 | 13/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 7/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 8/10 |
| Fusi Metadata+CNN | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 20/20 | 20/20 | 20/20 | 20/20 | 10/10 | 0/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 7 | 3 | 0.3438 |
| ELA | 45 | 4 | 8.225e-10 |
| Local Noise Variance | 47 | 3 | 3.708e-11 |
| CNN MobileNetV2 | 27 | 0 | 1.49e-08 |
| Fusi 4 metode (+ELA, lama) | 1 | 2 | 1 |
| Fusi Metadata+CNN | 0 | 0 | 1 |
| Fusi Metadata+Noise | 7 | 3 | 0.3438 |
| Fusi Noise+CNN (piksel) | 26 | 0 | 2.98e-08 |

IK 95% bootstrap akurasi fusi 3 metode: 89.0%–98.0%

## Skenario B — face swap disimpan ulang sebagai JPEG q=92 (jejak PNG dihapus penyerang)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 20 | 50 | 0 | 30 | 70.0% | 100.0% | 40.0% | 57.1% | 70.0 ± 0.0% | 0.700 |
| ELA | 13 | 43 | 7 | 37 | 56.0% | 65.0% | 26.0% | 37.1% | 57.9 ± 2.4% | 0.686 |
| Local Noise Variance | 0 | 50 | 0 | 50 | 50.0% | 0.0% | 0.0% | 0.0% | 49.8 ± 0.5% | 0.452 |
| CNN MobileNetV2 | 24 | 43 | 7 | 26 | 67.0% | 77.4% | 48.0% | 59.3% | 66.8 ± 0.7% | 0.723 |
| Fusi 3 metode (Meta+Noise+CNN) | 40 | 47 | 3 | 10 | 87.0% | 93.0% | 80.0% | 86.0% | 86.5 ± 0.8% | 0.952 |
| Fusi 4 metode (+ELA, lama) | 41 | 47 | 3 | 9 | 88.0% | 93.2% | 82.0% | 87.2% | 88.3 ± 1.0% | 0.958 |
| Fusi Metadata+CNN | 40 | 47 | 3 | 10 | 87.0% | 93.0% | 80.0% | 86.0% | 86.5 ± 0.7% | 0.952 |
| Fusi Metadata+Noise | 20 | 50 | 0 | 30 | 70.0% | 100.0% | 40.0% | 57.1% | 69.9 ± 0.4% | 0.780 |
| Fusi Noise+CNN (piksel) | 28 | 40 | 10 | 22 | 68.0% | 73.7% | 56.0% | 63.6% | 67.5 ± 0.7% | 0.721 |
| Rata-rata berbobot linear (3) | 40 | 47 | 3 | 10 | 87.0% | 93.0% | 80.0% | 86.0% | 85.8 ± 1.3% | 0.923 |
| Aturan maksimum (3) | 40 | 43 | 7 | 10 | 83.0% | 85.1% | 80.0% | 82.5% | 82.6 ± 0.8% | 0.869 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 6/20 | 10/10 | 4/10 |
| Local Noise Variance | 20/20 | 20/20 | 0/20 | 0/20 | 10/10 | 0/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 4/20 | 13/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 17/20 | 20/20 | 13/20 | 10/10 | 7/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 17/20 | 20/20 | 13/20 | 10/10 | 8/10 |
| Fusi Metadata+CNN | 20/20 | 17/20 | 20/20 | 13/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 20 | 3 | 0.0004883 |
| ELA | 37 | 6 | 1.636e-06 |
| Local Noise Variance | 40 | 3 | 3.021e-09 |
| CNN MobileNetV2 | 20 | 0 | 1.907e-06 |
| Fusi 4 metode (+ELA, lama) | 1 | 2 | 1 |
| Fusi Metadata+CNN | 0 | 0 | 1 |
| Fusi Metadata+Noise | 20 | 3 | 0.0004883 |
| Fusi Noise+CNN (piksel) | 22 | 3 | 0.0001565 |

IK 95% bootstrap akurasi fusi 3 metode: 80.0%–93.0%

## Skenario W — seluruh citra melalui simulasi WhatsApp (1600 px, JPEG q=92, EXIF terhapus; G3 menjadi asli)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 0 | 70 | 0 | 30 | 70.0% | 0.0% | 0.0% | 0.0% | 70.0 ± 0.0% | 0.500 |
| ELA | 8 | 57 | 13 | 22 | 65.0% | 38.1% | 26.7% | 31.4% | 66.5 ± 2.7% | 0.687 |
| Local Noise Variance | 0 | 70 | 0 | 30 | 70.0% | 0.0% | 0.0% | 0.0% | 69.7 ± 1.1% | 0.428 |
| CNN MobileNetV2 | 19 | 59 | 11 | 11 | 78.0% | 63.3% | 63.3% | 63.3% | 77.8 ± 1.8% | 0.845 |
| Fusi 3 metode (Meta+Noise+CNN) | 19 | 58 | 12 | 11 | 77.0% | 61.3% | 63.3% | 62.3% | 77.3 ± 1.7% | 0.836 |
| Fusi 4 metode (+ELA, lama) | 22 | 61 | 9 | 8 | 83.0% | 71.0% | 73.3% | 72.1% | 82.7 ± 1.6% | 0.856 |
| Fusi Metadata+CNN | 19 | 58 | 12 | 11 | 77.0% | 61.3% | 63.3% | 62.3% | 77.3 ± 1.7% | 0.842 |
| Fusi Metadata+Noise | 0 | 70 | 0 | 30 | 70.0% | 0.0% | 0.0% | 0.0% | 69.7 ± 1.1% | 0.410 |
| Fusi Noise+CNN (piksel) | 22 | 55 | 15 | 8 | 77.0% | 59.5% | 73.3% | 65.7% | 77.0 ± 1.7% | 0.842 |
| Rata-rata berbobot linear (3) | 19 | 59 | 11 | 11 | 78.0% | 63.3% | 63.3% | 63.3% | 78.0 ± 1.8% | 0.844 |
| Aturan maksimum (3) | 19 | 59 | 11 | 11 | 78.0% | 63.3% | 63.3% | 63.3% | 77.6 ± 1.8% | 0.811 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 16/20 | 15/20 | 16/20 | 3/20 | 10/10 | 5/10 |
| Local Noise Variance | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 16/20 | 12/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 16/20 | 16/20 | 16/20 | 12/20 | 10/10 | 7/10 |
| Fusi 4 metode (+ELA, lama) | 17/20 | 17/20 | 17/20 | 13/20 | 10/10 | 9/10 |
| Fusi Metadata+CNN | 16/20 | 16/20 | 16/20 | 12/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 19 | 12 | 0.281 |
| ELA | 25 | 13 | 0.07295 |
| Local Noise Variance | 19 | 12 | 0.281 |
| CNN MobileNetV2 | 0 | 1 | 1 |
| Fusi 4 metode (+ELA, lama) | 3 | 9 | 0.146 |
| Fusi Metadata+CNN | 0 | 0 | 1 |
| Fusi Metadata+Noise | 19 | 12 | 0.281 |
| Fusi Noise+CNN (piksel) | 3 | 3 | 1 |

IK 95% bootstrap akurasi fusi 3 metode: 69.0%–85.0%

## Metode piksel dinilai dengan label piksel (Skenario A tanpa G3, n = 80)

G3 hanya diubah metadatanya; pikselnya identik dengan G1, sehingga ELA/noise/CNN memang tidak mungkin mendeteksinya.

| Metode | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| ELA | 7 | 43 | 7 | 23 | 62.5% | 50.0% | 23.3% | 31.8% | 0.713 |
| Local Noise Variance | 0 | 50 | 0 | 30 | 62.5% | 0.0% | 0.0% | 0.0% | 0.409 |
| CNN MobileNetV2 | 20 | 43 | 7 | 10 | 78.8% | 74.1% | 66.7% | 70.2% | 0.845 |
| Fusi Noise+CNN (piksel) | 23 | 40 | 10 | 7 | 78.8% | 69.7% | 76.7% | 73.0% | 0.841 |

## Bobot fusi (log-odds) rerata ± sd dari 250 fold

* Metadata: 1.779 ± 0.044
* Local Noise Variance: -0.110 ± 0.317
* CNN MobileNetV2: 1.045 ± 0.028
* b0: 0.007 ± 0.164
