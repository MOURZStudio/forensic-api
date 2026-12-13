# Hasil Evaluasi Sistem Forensik Tesis (tesis-1.2)

Validasi silang stratified-group 5-fold diulang 50 kali (kelompok = foto sumber). Ambang T = 0.50 tetap (tidak dicari dari data). Prediksi akhir per citra = suara mayoritas dari 50 ulangan; kolom "rerata ± sd" = rerata akurasi per ulangan. Semua angka berasal dari fold uji (out-of-fold).


## Skenario A — data sampel apa adanya

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 40 | 50 | 0 | 10 | 90.0% | 100.0% | 80.0% | 88.9% | 90.0 ± 0.0% | 0.900 |
| ELA | 10 | 43 | 7 | 40 | 53.0% | 58.8% | 20.0% | 29.9% | 53.3 ± 2.3% | 0.652 |
| Local Noise Variance | 9 | 44 | 6 | 41 | 53.0% | 60.0% | 18.0% | 27.7% | 55.0 ± 2.8% | 0.625 |
| CNN MobileNetV2 | 24 | 43 | 7 | 26 | 67.0% | 77.4% | 48.0% | 59.3% | 66.8 ± 0.7% | 0.722 |
| Fusi 3 metode (Meta+Noise+CNN) | 48 | 47 | 3 | 2 | 95.0% | 94.1% | 96.0% | 95.0% | 94.1 ± 0.8% | 0.985 |
| Fusi 4 metode (+ELA, lama) | 47 | 47 | 3 | 3 | 94.0% | 94.0% | 94.0% | 94.0% | 94.2 ± 1.0% | 0.980 |
| Fusi Metadata+CNN | 47 | 47 | 3 | 3 | 94.0% | 94.0% | 94.0% | 94.0% | 93.5 ± 0.8% | 0.984 |
| Fusi Metadata+Noise | 44 | 45 | 5 | 6 | 89.0% | 89.8% | 88.0% | 88.9% | 89.6 ± 0.9% | 0.957 |
| Fusi Noise+CNN (piksel) | 26 | 41 | 9 | 24 | 67.0% | 74.3% | 52.0% | 61.2% | 66.8 ± 0.8% | 0.720 |
| Rata-rata berbobot linear (3) | 36 | 48 | 2 | 14 | 84.0% | 94.7% | 72.0% | 81.8% | 84.6 ± 1.2% | 0.956 |
| Aturan maksimum (3) | 49 | 39 | 11 | 1 | 88.0% | 81.7% | 98.0% | 89.1% | 87.9 ± 1.1% | 0.962 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 20/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 3/20 | 10/10 | 4/10 |
| Local Noise Variance | 19/20 | 19/20 | 1/20 | 4/20 | 6/10 | 4/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 4/20 | 13/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 8/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 7/10 |
| Fusi Metadata+CNN | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 20/20 | 19/20 | 20/20 | 20/20 | 6/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 8 | 3 | 0.2266 |
| ELA | 45 | 3 | 1.313e-10 |
| Local Noise Variance | 45 | 3 | 1.313e-10 |
| CNN MobileNetV2 | 28 | 0 | 7.451e-09 |
| Fusi 4 metode (+ELA, lama) | 2 | 1 | 1 |
| Fusi Metadata+CNN | 1 | 0 | 1 |
| Fusi Metadata+Noise | 9 | 3 | 0.146 |
| Fusi Noise+CNN (piksel) | 28 | 0 | 7.451e-09 |

IK 95% bootstrap akurasi fusi 3 metode: 90.0%–99.0%

## Skenario B — face swap disimpan ulang sebagai JPEG q=92 (jejak PNG dihapus penyerang)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 20 | 50 | 0 | 30 | 70.0% | 100.0% | 40.0% | 57.1% | 70.0 ± 0.0% | 0.700 |
| ELA | 13 | 43 | 7 | 37 | 56.0% | 65.0% | 26.0% | 37.1% | 57.9 ± 2.4% | 0.686 |
| Local Noise Variance | 9 | 44 | 6 | 41 | 53.0% | 60.0% | 18.0% | 27.7% | 55.0 ± 2.8% | 0.625 |
| CNN MobileNetV2 | 24 | 43 | 7 | 26 | 67.0% | 77.4% | 48.0% | 59.3% | 66.8 ± 0.7% | 0.723 |
| Fusi 3 metode (Meta+Noise+CNN) | 41 | 47 | 3 | 9 | 88.0% | 93.2% | 82.0% | 87.2% | 87.2 ± 0.9% | 0.950 |
| Fusi 4 metode (+ELA, lama) | 40 | 47 | 3 | 10 | 87.0% | 93.0% | 80.0% | 86.0% | 87.6 ± 1.3% | 0.956 |
| Fusi Metadata+CNN | 40 | 47 | 3 | 10 | 87.0% | 93.0% | 80.0% | 86.0% | 86.5 ± 0.7% | 0.952 |
| Fusi Metadata+Noise | 28 | 45 | 5 | 22 | 73.0% | 84.8% | 56.0% | 67.5% | 74.8 ± 2.7% | 0.891 |
| Fusi Noise+CNN (piksel) | 26 | 41 | 9 | 24 | 67.0% | 74.3% | 52.0% | 61.2% | 66.9 ± 0.8% | 0.721 |
| Rata-rata berbobot linear (3) | 30 | 48 | 2 | 20 | 78.0% | 93.8% | 60.0% | 73.2% | 78.4 ± 1.3% | 0.919 |
| Aturan maksimum (3) | 42 | 39 | 11 | 8 | 81.0% | 79.2% | 84.0% | 81.6% | 81.1 ± 1.0% | 0.891 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 6/20 | 10/10 | 4/10 |
| Local Noise Variance | 19/20 | 19/20 | 1/20 | 4/20 | 6/10 | 4/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 4/20 | 13/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 17/20 | 20/20 | 13/20 | 10/10 | 8/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 17/20 | 20/20 | 13/20 | 10/10 | 7/10 |
| Fusi Metadata+CNN | 20/20 | 17/20 | 20/20 | 13/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 20/20 | 19/20 | 20/20 | 4/20 | 6/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 21 | 3 | 0.0002772 |
| ELA | 37 | 5 | 4.434e-07 |
| Local Noise Variance | 38 | 3 | 1.048e-08 |
| CNN MobileNetV2 | 22 | 1 | 5.722e-06 |
| Fusi 4 metode (+ELA, lama) | 2 | 1 | 1 |
| Fusi Metadata+CNN | 2 | 1 | 1 |
| Fusi Metadata+Noise | 18 | 3 | 0.00149 |
| Fusi Noise+CNN (piksel) | 22 | 1 | 5.722e-06 |

IK 95% bootstrap akurasi fusi 3 metode: 81.0%–94.0%

## Skenario W — seluruh citra melalui simulasi WhatsApp (1600 px, JPEG q=92, EXIF terhapus; G3 menjadi asli)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 0 | 70 | 0 | 30 | 70.0% | 0.0% | 0.0% | 0.0% | 70.0 ± 0.0% | 0.500 |
| ELA | 8 | 57 | 13 | 22 | 65.0% | 38.1% | 26.7% | 31.4% | 66.5 ± 2.7% | 0.687 |
| Local Noise Variance | 10 | 62 | 8 | 20 | 72.0% | 55.6% | 33.3% | 41.7% | 70.9 ± 1.7% | 0.726 |
| CNN MobileNetV2 | 19 | 59 | 11 | 11 | 78.0% | 63.3% | 63.3% | 63.3% | 77.8 ± 1.8% | 0.845 |
| Fusi 3 metode (Meta+Noise+CNN) | 21 | 56 | 14 | 9 | 77.0% | 60.0% | 70.0% | 64.6% | 77.9 ± 1.3% | 0.869 |
| Fusi 4 metode (+ELA, lama) | 22 | 59 | 11 | 8 | 81.0% | 66.7% | 73.3% | 69.8% | 81.2 ± 2.2% | 0.867 |
| Fusi Metadata+CNN | 19 | 58 | 12 | 11 | 77.0% | 61.3% | 63.3% | 62.3% | 77.3 ± 1.7% | 0.842 |
| Fusi Metadata+Noise | 10 | 62 | 8 | 20 | 72.0% | 55.6% | 33.3% | 41.7% | 71.0 ± 1.8% | 0.724 |
| Fusi Noise+CNN (piksel) | 28 | 56 | 14 | 2 | 84.0% | 66.7% | 93.3% | 77.8% | 80.9 ± 2.4% | 0.868 |
| Rata-rata berbobot linear (3) | 18 | 62 | 8 | 12 | 80.0% | 69.2% | 60.0% | 64.3% | 77.9 ± 2.1% | 0.863 |
| Aturan maksimum (3) | 23 | 54 | 16 | 7 | 77.0% | 59.0% | 76.7% | 66.7% | 75.6 ± 2.3% | 0.832 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 16/20 | 15/20 | 16/20 | 3/20 | 10/10 | 5/10 |
| Local Noise Variance | 18/20 | 19/20 | 18/20 | 6/20 | 7/10 | 4/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 16/20 | 12/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 15/20 | 16/20 | 15/20 | 12/20 | 10/10 | 9/10 |
| Fusi 4 metode (+ELA, lama) | 16/20 | 17/20 | 16/20 | 14/20 | 10/10 | 8/10 |
| Fusi Metadata+CNN | 16/20 | 16/20 | 16/20 | 12/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 18/20 | 19/20 | 18/20 | 6/20 | 7/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 21 | 14 | 0.3105 |
| ELA | 23 | 11 | 0.05761 |
| Local Noise Variance | 15 | 10 | 0.4244 |
| CNN MobileNetV2 | 3 | 4 | 1 |
| Fusi 4 metode (+ELA, lama) | 2 | 6 | 0.2891 |
| Fusi Metadata+CNN | 3 | 3 | 1 |
| Fusi Metadata+Noise | 15 | 10 | 0.4244 |
| Fusi Noise+CNN (piksel) | 0 | 7 | 0.01562 |

IK 95% bootstrap akurasi fusi 3 metode: 68.0%–85.0%

## Metode piksel dinilai dengan label piksel (Skenario A tanpa G3, n = 80)

G3 hanya diubah metadatanya; pikselnya identik dengan G1, sehingga ELA/noise/CNN memang tidak mungkin mendeteksinya.

| Metode | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| ELA | 7 | 43 | 7 | 23 | 62.5% | 50.0% | 23.3% | 31.8% | 0.713 |
| Local Noise Variance | 8 | 44 | 6 | 22 | 65.0% | 57.1% | 26.7% | 36.4% | 0.715 |
| CNN MobileNetV2 | 20 | 43 | 7 | 10 | 78.8% | 74.1% | 66.7% | 70.2% | 0.845 |
| Fusi Noise+CNN (piksel) | 22 | 41 | 9 | 8 | 78.8% | 71.0% | 73.3% | 72.1% | 0.855 |

## Bobot fusi (log-odds) rerata ± sd dari 250 fold

* Metadata: 1.901 ± 0.044
* Local Noise Variance: 0.836 ± 0.122
* CNN MobileNetV2: 0.986 ± 0.036
* b0: 0.358 ± 0.117
