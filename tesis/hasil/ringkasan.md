# Hasil Evaluasi Sistem Forensik Tesis (tesis-1.1)

Validasi silang stratified-group 5-fold diulang 50 kali (kelompok = foto sumber). Ambang T = 0.50 tetap (tidak dicari dari data). Prediksi akhir per citra = suara mayoritas dari 50 ulangan; kolom "rerata ± sd" = rerata akurasi per ulangan. Semua angka berasal dari fold uji (out-of-fold).


## Skenario A — data sampel apa adanya

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 40 | 50 | 0 | 10 | 90.0% | 100.0% | 80.0% | 88.9% | 90.0 ± 0.0% | 0.900 |
| ELA | 10 | 43 | 7 | 40 | 53.0% | 58.8% | 20.0% | 29.9% | 53.3 ± 2.3% | 0.652 |
| Local Noise Variance | 22 | 46 | 4 | 28 | 68.0% | 84.6% | 44.0% | 57.9% | 66.9 ± 2.8% | 0.714 |
| CNN MobileNetV2 | 13 | 45 | 5 | 37 | 58.0% | 72.2% | 26.0% | 38.2% | 57.2 ± 0.9% | 0.522 |
| Fusi 3 metode (Meta+Noise+CNN) | 46 | 48 | 2 | 4 | 94.0% | 95.8% | 92.0% | 93.9% | 92.9 ± 1.3% | 0.974 |
| Fusi 4 metode (+ELA, lama) | 46 | 47 | 3 | 4 | 93.0% | 93.9% | 92.0% | 92.9% | 92.9 ± 1.3% | 0.970 |
| Fusi Metadata+CNN | 50 | 47 | 3 | 0 | 97.0% | 94.3% | 100.0% | 97.1% | 96.0 ± 0.9% | 0.995 |
| Fusi Metadata+Noise | 44 | 48 | 2 | 6 | 92.0% | 95.7% | 88.0% | 91.7% | 91.1 ± 1.1% | 0.952 |
| Fusi Noise+CNN (piksel) | 28 | 41 | 9 | 22 | 69.0% | 75.7% | 56.0% | 64.4% | 68.6 ± 1.8% | 0.730 |
| Rata-rata berbobot linear (3) | 43 | 48 | 2 | 7 | 91.0% | 95.6% | 86.0% | 90.5% | 90.3 ± 1.2% | 0.945 |
| Aturan maksimum (3) | 50 | 43 | 7 | 0 | 93.0% | 87.7% | 100.0% | 93.5% | 91.8 ± 1.1% | 0.989 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 20/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 3/20 | 10/10 | 4/10 |
| Local Noise Variance | 18/20 | 19/20 | 2/20 | 16/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 18/20 | 18/20 | 2/20 | 1/20 | 9/10 | 10/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 19/20 | 20/20 | 20/20 | 9/10 | 6/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 18/20 | 20/20 | 20/20 | 9/10 | 6/10 |
| Fusi Metadata+CNN | 20/20 | 18/20 | 20/20 | 20/20 | 9/10 | 10/10 |
| Fusi Metadata+Noise | 20/20 | 19/20 | 20/20 | 20/20 | 9/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 6 | 2 | 0.2891 |
| ELA | 43 | 2 | 5.889e-11 |
| Local Noise Variance | 26 | 0 | 2.98e-08 |
| CNN MobileNetV2 | 41 | 5 | 4.406e-08 |
| Fusi 4 metode (+ELA, lama) | 1 | 0 | 1 |
| Fusi Metadata+CNN | 2 | 5 | 0.4531 |
| Fusi Metadata+Noise | 2 | 0 | 0.5 |
| Fusi Noise+CNN (piksel) | 25 | 0 | 5.96e-08 |

IK 95% bootstrap akurasi fusi 3 metode: 89.0%–98.0%

## Skenario B — face swap disimpan ulang sebagai JPEG q=92 (jejak PNG dihapus penyerang)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 20 | 50 | 0 | 30 | 70.0% | 100.0% | 40.0% | 57.1% | 70.0 ± 0.0% | 0.700 |
| ELA | 13 | 43 | 7 | 37 | 56.0% | 65.0% | 26.0% | 37.1% | 57.9 ± 2.4% | 0.686 |
| Local Noise Variance | 22 | 46 | 4 | 28 | 68.0% | 84.6% | 44.0% | 57.9% | 66.9 ± 2.8% | 0.714 |
| CNN MobileNetV2 | 13 | 45 | 5 | 37 | 58.0% | 72.2% | 26.0% | 38.2% | 57.2 ± 0.9% | 0.524 |
| Fusi 3 metode (Meta+Noise+CNN) | 39 | 48 | 2 | 11 | 87.0% | 95.1% | 78.0% | 85.7% | 86.3 ± 1.9% | 0.953 |
| Fusi 4 metode (+ELA, lama) | 39 | 47 | 3 | 11 | 86.0% | 92.9% | 78.0% | 84.8% | 86.4 ± 1.8% | 0.954 |
| Fusi Metadata+CNN | 31 | 47 | 3 | 19 | 78.0% | 91.2% | 62.0% | 73.8% | 77.0 ± 0.8% | 0.836 |
| Fusi Metadata+Noise | 40 | 48 | 2 | 10 | 88.0% | 95.2% | 80.0% | 87.0% | 87.3 ± 2.9% | 0.936 |
| Fusi Noise+CNN (piksel) | 28 | 41 | 9 | 22 | 69.0% | 75.7% | 56.0% | 64.4% | 68.6 ± 1.9% | 0.731 |
| Rata-rata berbobot linear (3) | 34 | 48 | 2 | 16 | 82.0% | 94.4% | 68.0% | 79.1% | 81.7 ± 2.3% | 0.938 |
| Aturan maksimum (3) | 46 | 43 | 7 | 4 | 89.0% | 86.8% | 92.0% | 89.3% | 87.6 ± 2.6% | 0.956 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 6/20 | 10/10 | 4/10 |
| Local Noise Variance | 18/20 | 19/20 | 2/20 | 16/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 18/20 | 18/20 | 2/20 | 1/20 | 9/10 | 10/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 19/20 | 20/20 | 13/20 | 9/10 | 6/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 18/20 | 20/20 | 13/20 | 9/10 | 6/10 |
| Fusi Metadata+CNN | 20/20 | 18/20 | 20/20 | 1/20 | 9/10 | 10/10 |
| Fusi Metadata+Noise | 20/20 | 19/20 | 20/20 | 16/20 | 9/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 19 | 2 | 0.0002213 |
| ELA | 35 | 4 | 3.353e-07 |
| Local Noise Variance | 22 | 3 | 0.0001565 |
| CNN MobileNetV2 | 34 | 5 | 2.43e-06 |
| Fusi 4 metode (+ELA, lama) | 1 | 0 | 1 |
| Fusi Metadata+CNN | 14 | 5 | 0.06357 |
| Fusi Metadata+Noise | 2 | 3 | 1 |
| Fusi Noise+CNN (piksel) | 24 | 6 | 0.001431 |

IK 95% bootstrap akurasi fusi 3 metode: 81.0%–93.0%

## Skenario W — seluruh citra melalui simulasi WhatsApp (1600 px, JPEG q=92, EXIF terhapus; G3 menjadi asli)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 0 | 70 | 0 | 30 | 70.0% | 0.0% | 0.0% | 0.0% | 70.0 ± 0.0% | 0.500 |
| ELA | 8 | 57 | 13 | 22 | 65.0% | 38.1% | 26.7% | 31.4% | 66.5 ± 2.7% | 0.687 |
| Local Noise Variance | 10 | 64 | 6 | 20 | 74.0% | 62.5% | 33.3% | 43.5% | 72.4 ± 2.1% | 0.748 |
| CNN MobileNetV2 | 11 | 62 | 8 | 19 | 73.0% | 57.9% | 36.7% | 44.9% | 73.2 ± 1.0% | 0.562 |
| Fusi 3 metode (Meta+Noise+CNN) | 12 | 64 | 6 | 18 | 76.0% | 66.7% | 40.0% | 50.0% | 74.0 ± 2.5% | 0.771 |
| Fusi 4 metode (+ELA, lama) | 11 | 61 | 9 | 19 | 72.0% | 55.0% | 36.7% | 44.0% | 71.7 ± 2.5% | 0.764 |
| Fusi Metadata+CNN | 11 | 63 | 7 | 19 | 74.0% | 61.1% | 36.7% | 45.8% | 73.2 ± 1.0% | 0.562 |
| Fusi Metadata+Noise | 10 | 64 | 6 | 20 | 74.0% | 62.5% | 33.3% | 43.5% | 71.8 ± 2.4% | 0.747 |
| Fusi Noise+CNN (piksel) | 15 | 57 | 13 | 15 | 72.0% | 53.6% | 50.0% | 51.7% | 71.4 ± 2.5% | 0.774 |
| Rata-rata berbobot linear (3) | 10 | 64 | 6 | 20 | 74.0% | 62.5% | 33.3% | 43.5% | 72.5 ± 1.5% | 0.772 |
| Aturan maksimum (3) | 16 | 59 | 11 | 14 | 75.0% | 59.3% | 53.3% | 56.1% | 73.7 ± 2.0% | 0.779 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 16/20 | 15/20 | 16/20 | 3/20 | 10/10 | 5/10 |
| Local Noise Variance | 18/20 | 19/20 | 18/20 | 6/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 18/20 | 18/20 | 18/20 | 1/20 | 8/10 | 10/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 18/20 | 19/20 | 18/20 | 6/20 | 9/10 | 6/10 |
| Fusi 4 metode (+ELA, lama) | 17/20 | 18/20 | 17/20 | 5/20 | 9/10 | 6/10 |
| Fusi Metadata+CNN | 18/20 | 18/20 | 18/20 | 1/20 | 9/10 | 10/10 |
| Fusi Metadata+Noise | 18/20 | 19/20 | 18/20 | 6/20 | 9/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 12 | 6 | 0.2379 |
| ELA | 12 | 1 | 0.003418 |
| Local Noise Variance | 2 | 0 | 0.5 |
| CNN MobileNetV2 | 10 | 7 | 0.6291 |
| Fusi 4 metode (+ELA, lama) | 4 | 0 | 0.125 |
| Fusi Metadata+CNN | 9 | 7 | 0.8036 |
| Fusi Metadata+Noise | 2 | 0 | 0.5 |
| Fusi Noise+CNN (piksel) | 7 | 3 | 0.3438 |

IK 95% bootstrap akurasi fusi 3 metode: 68.0%–84.0%

## Metode piksel dinilai dengan label piksel (Skenario A tanpa G3, n = 80)

G3 hanya diubah metadatanya; pikselnya identik dengan G1, sehingga ELA/noise/CNN memang tidak mungkin mendeteksinya.

| Metode | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| ELA | 7 | 43 | 7 | 23 | 62.5% | 50.0% | 23.3% | 31.8% | 0.713 |
| Local Noise Variance | 20 | 46 | 4 | 10 | 82.5% | 83.3% | 66.7% | 74.1% | 0.825 |
| CNN MobileNetV2 | 11 | 45 | 5 | 19 | 70.0% | 68.8% | 36.7% | 47.8% | 0.559 |
| Fusi Noise+CNN (piksel) | 25 | 41 | 9 | 5 | 82.5% | 73.5% | 83.3% | 78.1% | 0.865 |

## Bobot fusi (log-odds) rerata ± sd dari 250 fold

* Metadata: 1.704 ± 0.053
* Local Noise Variance: 1.174 ± 0.142
* CNN MobileNetV2: 1.252 ± 0.286
* b0: 0.798 ± 0.245
