# Hasil Evaluasi Sistem Forensik Tesis (tesis-1.0)

Validasi silang stratified-group 5-fold diulang 50 kali (kelompok = foto sumber). Ambang T = 0.50 tetap (tidak dicari dari data). Prediksi akhir per citra = suara mayoritas dari 50 ulangan; kolom "rerata ± sd" = rerata akurasi per ulangan. Semua angka berasal dari fold uji (out-of-fold).


## Skenario A — data sampel apa adanya

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 40 | 50 | 0 | 10 | 90.0% | 100.0% | 80.0% | 88.9% | 90.0 ± 0.0% | 0.900 |
| ELA | 10 | 43 | 7 | 40 | 53.0% | 58.8% | 20.0% | 29.9% | 53.3 ± 2.3% | 0.652 |
| Local Noise Variance | 22 | 46 | 4 | 28 | 68.0% | 84.6% | 44.0% | 57.9% | 66.9 ± 2.8% | 0.714 |
| CNN MobileNetV2 | 13 | 47 | 3 | 37 | 60.0% | 81.2% | 26.0% | 39.4% | 60.2 ± 1.1% | 0.648 |
| Fusi 4 metode | 46 | 46 | 4 | 4 | 92.0% | 92.0% | 92.0% | 92.0% | 92.6 ± 1.7% | 0.982 |
| Fusi tanpa Noise | 44 | 47 | 3 | 6 | 91.0% | 93.6% | 88.0% | 90.7% | 91.3 ± 1.8% | 0.978 |
| Fusi tanpa ELA | 46 | 45 | 5 | 4 | 91.0% | 90.2% | 92.0% | 91.1% | 92.5 ± 1.5% | 0.982 |
| Fusi Metadata+CNN | 49 | 47 | 3 | 1 | 96.0% | 94.2% | 98.0% | 96.1% | 95.9 ± 1.0% | 0.990 |
| Fusi tanpa CNN | 44 | 47 | 3 | 6 | 91.0% | 93.6% | 88.0% | 90.7% | 90.7 ± 1.1% | 0.953 |
| Fusi 3 metode piksel | 27 | 42 | 8 | 23 | 69.0% | 77.1% | 54.0% | 63.5% | 67.7 ± 1.5% | 0.709 |
| Rata-rata berbobot linear (4) | 35 | 48 | 2 | 15 | 83.0% | 94.6% | 70.0% | 80.5% | 82.5 ± 1.8% | 0.962 |
| Aturan maksimum (4) | 49 | 39 | 11 | 1 | 88.0% | 81.7% | 98.0% | 89.1% | 86.7 ± 1.4% | 0.958 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 20/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 3/20 | 10/10 | 4/10 |
| Local Noise Variance | 18/20 | 19/20 | 2/20 | 16/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 20/20 | 19/20 | 0/20 | 4/20 | 8/10 | 9/10 |
| Fusi 4 metode | 20/20 | 16/20 | 20/20 | 20/20 | 10/10 | 6/10 |
| Fusi tanpa ELA | 20/20 | 16/20 | 20/20 | 20/20 | 9/10 | 6/10 |
| Fusi tanpa Noise | 20/20 | 17/20 | 20/20 | 17/20 | 10/10 | 7/10 |
| Fusi Metadata+CNN | 20/20 | 19/20 | 20/20 | 20/20 | 8/10 | 9/10 |

Uji McNemar eksak (fusi 4 metode vs pembanding):

| Pembanding | fusi benar & pembanding salah | fusi salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 6 | 4 | 0.7539 |
| ELA | 42 | 3 | 8.655e-10 |
| Local Noise Variance | 27 | 3 | 8.43e-06 |
| CNN MobileNetV2 | 39 | 7 | 1.832e-06 |
| Fusi tanpa Noise | 4 | 3 | 1 |
| Fusi tanpa ELA | 1 | 0 | 1 |
| Fusi Metadata+CNN | 3 | 7 | 0.3438 |
| Fusi tanpa CNN | 3 | 2 | 1 |
| Fusi 3 metode piksel | 24 | 1 | 1.55e-06 |

IK 95% bootstrap akurasi fusi 4 metode: 86.0%–97.0%

## Skenario B — face swap disimpan ulang sebagai JPEG q=92 (jejak PNG dihapus penyerang)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 20 | 50 | 0 | 30 | 70.0% | 100.0% | 40.0% | 57.1% | 70.0 ± 0.0% | 0.700 |
| ELA | 13 | 43 | 7 | 37 | 56.0% | 65.0% | 26.0% | 37.1% | 57.9 ± 2.4% | 0.686 |
| Local Noise Variance | 22 | 46 | 4 | 28 | 68.0% | 84.6% | 44.0% | 57.9% | 66.9 ± 2.8% | 0.714 |
| CNN MobileNetV2 | 13 | 47 | 3 | 37 | 60.0% | 81.2% | 26.0% | 39.4% | 60.2 ± 1.1% | 0.650 |
| Fusi 4 metode | 42 | 46 | 4 | 8 | 88.0% | 91.3% | 84.0% | 87.5% | 88.3 ± 2.0% | 0.940 |
| Fusi tanpa Noise | 41 | 47 | 3 | 9 | 88.0% | 93.2% | 82.0% | 87.2% | 85.3 ± 2.1% | 0.919 |
| Fusi tanpa ELA | 41 | 45 | 5 | 9 | 86.0% | 89.1% | 82.0% | 85.4% | 87.8 ± 1.9% | 0.941 |
| Fusi Metadata+CNN | 33 | 47 | 3 | 17 | 80.0% | 91.7% | 66.0% | 76.7% | 80.0 ± 1.2% | 0.908 |
| Fusi tanpa CNN | 42 | 47 | 3 | 8 | 89.0% | 93.3% | 84.0% | 88.4% | 87.0 ± 2.0% | 0.935 |
| Fusi 3 metode piksel | 27 | 42 | 8 | 23 | 69.0% | 77.1% | 54.0% | 63.5% | 67.7 ± 1.7% | 0.704 |
| Rata-rata berbobot linear (4) | 32 | 48 | 2 | 18 | 80.0% | 94.1% | 64.0% | 76.2% | 78.3 ± 2.1% | 0.932 |
| Aturan maksimum (4) | 45 | 39 | 11 | 5 | 84.0% | 80.4% | 90.0% | 84.9% | 84.1 ± 2.2% | 0.922 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 6/20 | 10/10 | 4/10 |
| Local Noise Variance | 18/20 | 19/20 | 2/20 | 16/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 20/20 | 19/20 | 0/20 | 4/20 | 8/10 | 9/10 |
| Fusi 4 metode | 20/20 | 16/20 | 20/20 | 16/20 | 10/10 | 6/10 |
| Fusi tanpa ELA | 20/20 | 16/20 | 20/20 | 15/20 | 9/10 | 6/10 |
| Fusi tanpa Noise | 20/20 | 17/20 | 20/20 | 14/20 | 10/10 | 7/10 |
| Fusi Metadata+CNN | 20/20 | 19/20 | 20/20 | 4/20 | 8/10 | 9/10 |

Uji McNemar eksak (fusi 4 metode vs pembanding):

| Pembanding | fusi benar & pembanding salah | fusi salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 22 | 4 | 0.0005335 |
| ELA | 35 | 3 | 6.678e-08 |
| Local Noise Variance | 23 | 3 | 8.798e-05 |
| CNN MobileNetV2 | 35 | 7 | 1.51e-05 |
| Fusi tanpa Noise | 3 | 3 | 1 |
| Fusi tanpa ELA | 2 | 0 | 0.5 |
| Fusi Metadata+CNN | 15 | 7 | 0.1338 |
| Fusi tanpa CNN | 3 | 4 | 1 |
| Fusi 3 metode piksel | 21 | 2 | 6.604e-05 |

IK 95% bootstrap akurasi fusi 4 metode: 81.0%–94.0%

## Skenario W — seluruh citra melalui simulasi WhatsApp (1600 px, JPEG q=92, EXIF terhapus; G3 menjadi asli)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 0 | 70 | 0 | 30 | 70.0% | 0.0% | 0.0% | 0.0% | 70.0 ± 0.0% | 0.500 |
| ELA | 8 | 57 | 13 | 22 | 65.0% | 38.1% | 26.7% | 31.4% | 66.5 ± 2.7% | 0.687 |
| Local Noise Variance | 10 | 64 | 6 | 20 | 74.0% | 62.5% | 33.3% | 43.5% | 72.4 ± 2.1% | 0.748 |
| CNN MobileNetV2 | 12 | 65 | 5 | 18 | 77.0% | 70.6% | 40.0% | 51.1% | 77.9 ± 2.1% | 0.758 |
| Fusi 4 metode | 17 | 59 | 11 | 13 | 76.0% | 60.7% | 56.7% | 58.6% | 75.4 ± 3.5% | 0.756 |
| Fusi tanpa Noise | 17 | 57 | 13 | 13 | 74.0% | 56.7% | 56.7% | 56.7% | 72.5 ± 2.8% | 0.721 |
| Fusi tanpa ELA | 17 | 61 | 9 | 13 | 78.0% | 65.4% | 56.7% | 60.7% | 77.9 ± 3.7% | 0.773 |
| Fusi Metadata+CNN | 12 | 65 | 5 | 18 | 77.0% | 70.6% | 40.0% | 51.1% | 77.5 ± 2.3% | 0.755 |
| Fusi tanpa CNN | 9 | 59 | 11 | 21 | 68.0% | 45.0% | 30.0% | 36.0% | 69.2 ± 2.4% | 0.743 |
| Fusi 3 metode piksel | 21 | 53 | 17 | 9 | 74.0% | 55.3% | 70.0% | 61.8% | 75.1 ± 2.5% | 0.749 |
| Rata-rata berbobot linear (4) | 10 | 63 | 7 | 20 | 73.0% | 58.8% | 33.3% | 42.6% | 73.3 ± 2.3% | 0.762 |
| Aturan maksimum (4) | 15 | 51 | 19 | 15 | 66.0% | 44.1% | 50.0% | 46.9% | 68.1 ± 3.4% | 0.765 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 16/20 | 15/20 | 16/20 | 3/20 | 10/10 | 5/10 |
| Local Noise Variance | 18/20 | 19/20 | 18/20 | 6/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 19/20 | 19/20 | 19/20 | 4/20 | 8/10 | 8/10 |
| Fusi 4 metode | 17/20 | 16/20 | 17/20 | 11/20 | 9/10 | 6/10 |
| Fusi tanpa ELA | 18/20 | 16/20 | 18/20 | 11/20 | 9/10 | 6/10 |
| Fusi tanpa Noise | 16/20 | 17/20 | 16/20 | 9/20 | 8/10 | 8/10 |
| Fusi Metadata+CNN | 19/20 | 19/20 | 19/20 | 4/20 | 8/10 | 8/10 |

Uji McNemar eksak (fusi 4 metode vs pembanding):

| Pembanding | fusi benar & pembanding salah | fusi salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 17 | 11 | 0.3449 |
| ELA | 14 | 3 | 0.01273 |
| Local Noise Variance | 8 | 6 | 0.7905 |
| CNN MobileNetV2 | 12 | 13 | 1 |
| Fusi tanpa Noise | 10 | 8 | 0.8145 |
| Fusi tanpa ELA | 0 | 2 | 0.5 |
| Fusi Metadata+CNN | 12 | 13 | 1 |
| Fusi tanpa CNN | 10 | 2 | 0.03857 |
| Fusi 3 metode piksel | 6 | 4 | 0.7539 |

IK 95% bootstrap akurasi fusi 4 metode: 68.0%–84.0%

## Metode piksel dinilai dengan label piksel (Skenario A tanpa G3, n = 80)

G3 hanya diubah metadatanya; pikselnya identik dengan G1, sehingga ELA/noise/CNN memang tidak mungkin mendeteksinya.

| Metode | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| ELA | 7 | 43 | 7 | 23 | 62.5% | 50.0% | 23.3% | 31.8% | 0.713 |
| Local Noise Variance | 20 | 46 | 4 | 10 | 82.5% | 83.3% | 66.7% | 74.1% | 0.825 |
| CNN MobileNetV2 | 13 | 47 | 3 | 17 | 75.0% | 81.2% | 43.3% | 56.5% | 0.754 |
| Fusi 3 metode piksel | 24 | 42 | 8 | 6 | 82.5% | 75.0% | 80.0% | 77.4% | 0.835 |

## Bobot fusi (log-odds) rerata ± sd dari 250 fold

* Metadata: 1.836 ± 0.175
* ELA: 0.102 ± 0.226
* Local Noise Variance: 1.086 ± 0.223
* CNN MobileNetV2: 0.958 ± 0.176
* b0: 0.612 ± 0.151
