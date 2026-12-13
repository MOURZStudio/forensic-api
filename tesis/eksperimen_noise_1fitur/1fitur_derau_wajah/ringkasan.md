# Hasil Evaluasi Sistem Forensik Tesis (tesis-1.2)

Validasi silang stratified-group 5-fold diulang 50 kali (kelompok = foto sumber). Ambang T = 0.50 tetap (tidak dicari dari data). Prediksi akhir per citra = suara mayoritas dari 50 ulangan; kolom "rerata ± sd" = rerata akurasi per ulangan. Semua angka berasal dari fold uji (out-of-fold).


## Skenario A — data sampel apa adanya

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 40 | 50 | 0 | 10 | 90.0% | 100.0% | 80.0% | 88.9% | 90.0 ± 0.0% | 0.900 |
| ELA | 10 | 43 | 7 | 40 | 53.0% | 58.8% | 20.0% | 29.9% | 53.3 ± 2.3% | 0.652 |
| Local Noise Variance | 13 | 48 | 2 | 37 | 61.0% | 86.7% | 26.0% | 40.0% | 59.2 ± 2.5% | 0.624 |
| CNN MobileNetV2 | 24 | 43 | 7 | 26 | 67.0% | 77.4% | 48.0% | 59.3% | 66.8 ± 0.7% | 0.722 |
| Fusi 3 metode (Meta+Noise+CNN) | 46 | 47 | 3 | 4 | 93.0% | 93.9% | 92.0% | 92.9% | 93.0 ± 0.7% | 0.978 |
| Fusi 4 metode (+ELA, lama) | 47 | 47 | 3 | 3 | 94.0% | 94.0% | 94.0% | 94.0% | 93.8 ± 1.0% | 0.977 |
| Fusi Metadata+CNN | 47 | 47 | 3 | 3 | 94.0% | 94.0% | 94.0% | 94.0% | 93.5 ± 0.8% | 0.984 |
| Fusi Metadata+Noise | 40 | 49 | 1 | 10 | 89.0% | 97.6% | 80.0% | 87.9% | 88.6 ± 1.0% | 0.903 |
| Fusi Noise+CNN (piksel) | 29 | 40 | 10 | 21 | 69.0% | 74.4% | 58.0% | 65.2% | 68.8 ± 0.8% | 0.734 |
| Rata-rata berbobot linear (3) | 44 | 47 | 3 | 6 | 91.0% | 93.6% | 88.0% | 90.7% | 90.4 ± 2.0% | 0.950 |
| Aturan maksimum (3) | 47 | 43 | 7 | 3 | 90.0% | 87.0% | 94.0% | 90.4% | 89.6 ± 0.9% | 0.923 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 20/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 3/20 | 10/10 | 4/10 |
| Local Noise Variance | 19/20 | 19/20 | 1/20 | 12/20 | 10/10 | 0/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 4/20 | 13/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 6/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 7/10 |
| Fusi Metadata+CNN | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 20/20 | 19/20 | 20/20 | 20/20 | 10/10 | 0/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 6 | 3 | 0.5078 |
| ELA | 45 | 5 | 4.21e-09 |
| Local Noise Variance | 34 | 2 | 1.941e-08 |
| CNN MobileNetV2 | 27 | 1 | 2.161e-07 |
| Fusi 4 metode (+ELA, lama) | 1 | 2 | 1 |
| Fusi Metadata+CNN | 0 | 1 | 1 |
| Fusi Metadata+Noise | 6 | 2 | 0.2891 |
| Fusi Noise+CNN (piksel) | 24 | 0 | 1.192e-07 |

IK 95% bootstrap akurasi fusi 3 metode: 88.0%–97.0%

## Skenario B — face swap disimpan ulang sebagai JPEG q=92 (jejak PNG dihapus penyerang)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 20 | 50 | 0 | 30 | 70.0% | 100.0% | 40.0% | 57.1% | 70.0 ± 0.0% | 0.700 |
| ELA | 13 | 43 | 7 | 37 | 56.0% | 65.0% | 26.0% | 37.1% | 57.9 ± 2.4% | 0.686 |
| Local Noise Variance | 13 | 48 | 2 | 37 | 61.0% | 86.7% | 26.0% | 40.0% | 59.2 ± 2.5% | 0.624 |
| CNN MobileNetV2 | 24 | 43 | 7 | 26 | 67.0% | 77.4% | 48.0% | 59.3% | 66.8 ± 0.7% | 0.723 |
| Fusi 3 metode (Meta+Noise+CNN) | 41 | 47 | 3 | 9 | 88.0% | 93.2% | 82.0% | 87.2% | 88.2 ± 0.9% | 0.954 |
| Fusi 4 metode (+ELA, lama) | 40 | 47 | 3 | 10 | 87.0% | 93.0% | 80.0% | 86.0% | 87.7 ± 1.0% | 0.959 |
| Fusi Metadata+CNN | 40 | 47 | 3 | 10 | 87.0% | 93.0% | 80.0% | 86.0% | 86.5 ± 0.7% | 0.952 |
| Fusi Metadata+Noise | 33 | 49 | 1 | 17 | 82.0% | 97.1% | 66.0% | 78.6% | 79.7 ± 2.7% | 0.880 |
| Fusi Noise+CNN (piksel) | 29 | 40 | 10 | 21 | 69.0% | 74.4% | 58.0% | 65.2% | 68.8 ± 0.8% | 0.736 |
| Rata-rata berbobot linear (3) | 37 | 47 | 3 | 13 | 84.0% | 92.5% | 74.0% | 82.2% | 83.9 ± 1.6% | 0.925 |
| Aturan maksimum (3) | 45 | 43 | 7 | 5 | 88.0% | 86.5% | 90.0% | 88.2% | 86.9 ± 2.0% | 0.896 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 6/20 | 10/10 | 4/10 |
| Local Noise Variance | 19/20 | 19/20 | 1/20 | 12/20 | 10/10 | 0/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 4/20 | 13/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 17/20 | 20/20 | 15/20 | 10/10 | 6/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 17/20 | 20/20 | 13/20 | 10/10 | 7/10 |
| Fusi Metadata+CNN | 20/20 | 17/20 | 20/20 | 13/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 20/20 | 19/20 | 20/20 | 13/20 | 10/10 | 0/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 21 | 3 | 0.0002772 |
| ELA | 39 | 7 | 1.832e-06 |
| Local Noise Variance | 33 | 6 | 1.43e-05 |
| CNN MobileNetV2 | 22 | 1 | 5.722e-06 |
| Fusi 4 metode (+ELA, lama) | 3 | 2 | 1 |
| Fusi Metadata+CNN | 2 | 1 | 1 |
| Fusi Metadata+Noise | 12 | 6 | 0.2379 |
| Fusi Noise+CNN (piksel) | 22 | 3 | 0.0001565 |

IK 95% bootstrap akurasi fusi 3 metode: 81.0%–94.0%

## Skenario W — seluruh citra melalui simulasi WhatsApp (1600 px, JPEG q=92, EXIF terhapus; G3 menjadi asli)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 0 | 70 | 0 | 30 | 70.0% | 0.0% | 0.0% | 0.0% | 70.0 ± 0.0% | 0.500 |
| ELA | 8 | 57 | 13 | 22 | 65.0% | 38.1% | 26.7% | 31.4% | 66.5 ± 2.7% | 0.687 |
| Local Noise Variance | 4 | 67 | 3 | 26 | 71.0% | 57.1% | 13.3% | 21.6% | 70.1 ± 2.0% | 0.557 |
| CNN MobileNetV2 | 19 | 59 | 11 | 11 | 78.0% | 63.3% | 63.3% | 63.3% | 77.8 ± 1.8% | 0.845 |
| Fusi 3 metode (Meta+Noise+CNN) | 19 | 59 | 11 | 11 | 78.0% | 63.3% | 63.3% | 63.3% | 77.9 ± 1.3% | 0.837 |
| Fusi 4 metode (+ELA, lama) | 21 | 61 | 9 | 9 | 82.0% | 70.0% | 70.0% | 70.0% | 82.1 ± 1.9% | 0.861 |
| Fusi Metadata+CNN | 19 | 58 | 12 | 11 | 77.0% | 61.3% | 63.3% | 62.3% | 77.3 ± 1.7% | 0.842 |
| Fusi Metadata+Noise | 4 | 67 | 3 | 26 | 71.0% | 57.1% | 13.3% | 21.6% | 70.1 ± 2.2% | 0.557 |
| Fusi Noise+CNN (piksel) | 23 | 55 | 15 | 7 | 78.0% | 60.5% | 76.7% | 67.6% | 76.7 ± 1.7% | 0.827 |
| Rata-rata berbobot linear (3) | 19 | 62 | 8 | 11 | 81.0% | 70.4% | 63.3% | 66.7% | 79.5 ± 1.5% | 0.843 |
| Aturan maksimum (3) | 21 | 59 | 11 | 9 | 80.0% | 65.6% | 70.0% | 67.7% | 79.0 ± 2.3% | 0.822 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 16/20 | 15/20 | 16/20 | 3/20 | 10/10 | 5/10 |
| Local Noise Variance | 19/20 | 19/20 | 19/20 | 4/20 | 10/10 | 0/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 16/20 | 12/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 16/20 | 17/20 | 16/20 | 13/20 | 10/10 | 6/10 |
| Fusi 4 metode (+ELA, lama) | 17/20 | 17/20 | 17/20 | 13/20 | 10/10 | 8/10 |
| Fusi Metadata+CNN | 16/20 | 16/20 | 16/20 | 12/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 19/20 | 19/20 | 19/20 | 4/20 | 10/10 | 0/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 19 | 11 | 0.2005 |
| ELA | 26 | 13 | 0.05325 |
| Local Noise Variance | 17 | 10 | 0.2478 |
| CNN MobileNetV2 | 1 | 1 | 1 |
| Fusi 4 metode (+ELA, lama) | 3 | 7 | 0.3438 |
| Fusi Metadata+CNN | 2 | 1 | 1 |
| Fusi Metadata+Noise | 17 | 10 | 0.2478 |
| Fusi Noise+CNN (piksel) | 4 | 4 | 1 |

IK 95% bootstrap akurasi fusi 3 metode: 70.0%–86.0%

## Metode piksel dinilai dengan label piksel (Skenario A tanpa G3, n = 80)

G3 hanya diubah metadatanya; pikselnya identik dengan G1, sehingga ELA/noise/CNN memang tidak mungkin mendeteksinya.

| Metode | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| ELA | 7 | 43 | 7 | 23 | 62.5% | 50.0% | 23.3% | 31.8% | 0.713 |
| Local Noise Variance | 12 | 48 | 2 | 18 | 75.0% | 85.7% | 40.0% | 54.5% | 0.649 |
| CNN MobileNetV2 | 20 | 43 | 7 | 10 | 78.8% | 74.1% | 66.7% | 70.2% | 0.845 |
| Fusi Noise+CNN (piksel) | 24 | 40 | 10 | 6 | 80.0% | 70.6% | 80.0% | 75.0% | 0.845 |

## Bobot fusi (log-odds) rerata ± sd dari 250 fold

* Metadata: 1.722 ± 0.056
* Local Noise Variance: 0.754 ± 0.265
* CNN MobileNetV2: 1.027 ± 0.035
* b0: 0.422 ± 0.140
