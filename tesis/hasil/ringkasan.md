# Hasil Evaluasi Sistem Forensik Tesis (tesis-1.1)

Validasi silang stratified-group 5-fold diulang 50 kali (kelompok = foto sumber). Ambang T = 0.50 tetap (tidak dicari dari data). Prediksi akhir per citra = suara mayoritas dari 50 ulangan; kolom "rerata ± sd" = rerata akurasi per ulangan. Semua angka berasal dari fold uji (out-of-fold).


## Skenario A — data sampel apa adanya

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 40 | 50 | 0 | 10 | 90.0% | 100.0% | 80.0% | 88.9% | 90.0 ± 0.0% | 0.900 |
| ELA | 10 | 43 | 7 | 40 | 53.0% | 58.8% | 20.0% | 29.9% | 53.3 ± 2.3% | 0.652 |
| Local Noise Variance | 22 | 46 | 4 | 28 | 68.0% | 84.6% | 44.0% | 57.9% | 66.9 ± 2.8% | 0.714 |
| CNN MobileNetV2 | 24 | 43 | 7 | 26 | 67.0% | 77.4% | 48.0% | 59.3% | 66.8 ± 0.7% | 0.722 |
| Fusi 3 metode (Meta+Noise+CNN) | 46 | 47 | 3 | 4 | 93.0% | 93.9% | 92.0% | 92.9% | 93.6 ± 0.7% | 0.983 |
| Fusi 4 metode (+ELA, lama) | 46 | 47 | 3 | 4 | 93.0% | 93.9% | 92.0% | 92.9% | 93.4 ± 0.7% | 0.982 |
| Fusi Metadata+CNN | 47 | 47 | 3 | 3 | 94.0% | 94.0% | 94.0% | 94.0% | 93.5 ± 0.8% | 0.984 |
| Fusi Metadata+Noise | 44 | 48 | 2 | 6 | 92.0% | 95.7% | 88.0% | 91.7% | 91.1 ± 1.1% | 0.952 |
| Fusi Noise+CNN (piksel) | 30 | 41 | 9 | 20 | 71.0% | 76.9% | 60.0% | 67.4% | 70.9 ± 1.3% | 0.763 |
| Rata-rata berbobot linear (3) | 37 | 48 | 2 | 13 | 85.0% | 94.9% | 74.0% | 83.1% | 83.5 ± 1.6% | 0.957 |
| Aturan maksimum (3) | 49 | 41 | 9 | 1 | 90.0% | 84.5% | 98.0% | 90.7% | 89.2 ± 1.2% | 0.962 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 20/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 3/20 | 10/10 | 4/10 |
| Local Noise Variance | 18/20 | 19/20 | 2/20 | 16/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 4/20 | 13/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 6/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 6/10 |
| Fusi Metadata+CNN | 20/20 | 17/20 | 20/20 | 20/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 20/20 | 19/20 | 20/20 | 20/20 | 9/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 6 | 3 | 0.5078 |
| ELA | 43 | 3 | 4.622e-10 |
| Local Noise Variance | 28 | 3 | 4.649e-06 |
| CNN MobileNetV2 | 28 | 2 | 8.68e-07 |
| Fusi 4 metode (+ELA, lama) | 0 | 0 | 1 |
| Fusi Metadata+CNN | 1 | 2 | 1 |
| Fusi Metadata+Noise | 4 | 3 | 1 |
| Fusi Noise+CNN (piksel) | 23 | 1 | 2.98e-06 |

IK 95% bootstrap akurasi fusi 3 metode: 88.0%–97.0%

## Skenario B — face swap disimpan ulang sebagai JPEG q=92 (jejak PNG dihapus penyerang)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 20 | 50 | 0 | 30 | 70.0% | 100.0% | 40.0% | 57.1% | 70.0 ± 0.0% | 0.700 |
| ELA | 13 | 43 | 7 | 37 | 56.0% | 65.0% | 26.0% | 37.1% | 57.9 ± 2.4% | 0.686 |
| Local Noise Variance | 22 | 46 | 4 | 28 | 68.0% | 84.6% | 44.0% | 57.9% | 66.9 ± 2.8% | 0.714 |
| CNN MobileNetV2 | 24 | 43 | 7 | 26 | 67.0% | 77.4% | 48.0% | 59.3% | 66.8 ± 0.7% | 0.723 |
| Fusi 3 metode (Meta+Noise+CNN) | 42 | 47 | 3 | 8 | 89.0% | 93.3% | 84.0% | 88.4% | 89.4 ± 0.9% | 0.964 |
| Fusi 4 metode (+ELA, lama) | 42 | 47 | 3 | 8 | 89.0% | 93.3% | 84.0% | 88.4% | 89.1 ± 0.8% | 0.963 |
| Fusi Metadata+CNN | 40 | 47 | 3 | 10 | 87.0% | 93.0% | 80.0% | 86.0% | 86.5 ± 0.7% | 0.952 |
| Fusi Metadata+Noise | 40 | 48 | 2 | 10 | 88.0% | 95.2% | 80.0% | 87.0% | 87.3 ± 2.9% | 0.936 |
| Fusi Noise+CNN (piksel) | 30 | 41 | 9 | 20 | 71.0% | 76.9% | 60.0% | 67.4% | 71.1 ± 1.3% | 0.766 |
| Rata-rata berbobot linear (3) | 31 | 48 | 2 | 19 | 79.0% | 93.9% | 62.0% | 74.7% | 78.0 ± 1.4% | 0.946 |
| Aturan maksimum (3) | 47 | 41 | 9 | 3 | 88.0% | 83.9% | 94.0% | 88.7% | 86.6 ± 2.0% | 0.930 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 17/20 | 16/20 | 3/20 | 6/20 | 10/10 | 4/10 |
| Local Noise Variance | 18/20 | 19/20 | 2/20 | 16/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 4/20 | 13/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 20/20 | 17/20 | 20/20 | 16/20 | 10/10 | 6/10 |
| Fusi 4 metode (+ELA, lama) | 20/20 | 17/20 | 20/20 | 16/20 | 10/10 | 6/10 |
| Fusi Metadata+CNN | 20/20 | 17/20 | 20/20 | 13/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 20/20 | 19/20 | 20/20 | 16/20 | 9/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 22 | 3 | 0.0001565 |
| ELA | 38 | 5 | 2.5e-07 |
| Local Noise Variance | 27 | 6 | 0.0003241 |
| CNN MobileNetV2 | 24 | 2 | 1.049e-05 |
| Fusi 4 metode (+ELA, lama) | 0 | 0 | 1 |
| Fusi Metadata+CNN | 4 | 2 | 0.6875 |
| Fusi Metadata+Noise | 7 | 6 | 1 |
| Fusi Noise+CNN (piksel) | 21 | 3 | 0.0002772 |

IK 95% bootstrap akurasi fusi 3 metode: 83.0%–95.0%

## Skenario W — seluruh citra melalui simulasi WhatsApp (1600 px, JPEG q=92, EXIF terhapus; G3 menjadi asli)

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Metadata | 0 | 70 | 0 | 30 | 70.0% | 0.0% | 0.0% | 0.0% | 70.0 ± 0.0% | 0.500 |
| ELA | 8 | 57 | 13 | 22 | 65.0% | 38.1% | 26.7% | 31.4% | 66.5 ± 2.7% | 0.687 |
| Local Noise Variance | 10 | 64 | 6 | 20 | 74.0% | 62.5% | 33.3% | 43.5% | 72.4 ± 2.1% | 0.748 |
| CNN MobileNetV2 | 19 | 59 | 11 | 11 | 78.0% | 63.3% | 63.3% | 63.3% | 77.8 ± 1.8% | 0.845 |
| Fusi 3 metode (Meta+Noise+CNN) | 21 | 61 | 9 | 9 | 82.0% | 70.0% | 70.0% | 70.0% | 80.9 ± 2.0% | 0.880 |
| Fusi 4 metode (+ELA, lama) | 21 | 61 | 9 | 9 | 82.0% | 70.0% | 70.0% | 70.0% | 80.4 ± 2.1% | 0.875 |
| Fusi Metadata+CNN | 19 | 58 | 12 | 11 | 77.0% | 61.3% | 63.3% | 62.3% | 77.3 ± 1.7% | 0.842 |
| Fusi Metadata+Noise | 10 | 64 | 6 | 20 | 74.0% | 62.5% | 33.3% | 43.5% | 71.8 ± 2.4% | 0.747 |
| Fusi Noise+CNN (piksel) | 26 | 57 | 13 | 4 | 83.0% | 66.7% | 86.7% | 75.4% | 81.9 ± 2.2% | 0.875 |
| Rata-rata berbobot linear (3) | 16 | 62 | 8 | 14 | 78.0% | 66.7% | 53.3% | 59.3% | 77.5 ± 2.5% | 0.875 |
| Aturan maksimum (3) | 23 | 56 | 14 | 7 | 79.0% | 62.2% | 76.7% | 68.7% | 77.2 ± 2.7% | 0.837 |

Benar per kelompok (prediksi mayoritas):

| Metode | G1 Asli kamera ponsel | G2 Asli via WhatsApp | G3 Edit metadata (piksel asli) | G4 Face swap | G5 Kaggle real | G6 Kaggle fake (StyleGAN) |
|---|---|---|---|---|---|---|
| Metadata | 20/20 | 20/20 | 20/20 | 0/20 | 10/10 | 0/10 |
| ELA | 16/20 | 15/20 | 16/20 | 3/20 | 10/10 | 5/10 |
| Local Noise Variance | 18/20 | 19/20 | 18/20 | 6/20 | 9/10 | 4/10 |
| CNN MobileNetV2 | 16/20 | 17/20 | 16/20 | 12/20 | 10/10 | 7/10 |
| Fusi 3 metode (Meta+Noise+CNN) | 17/20 | 17/20 | 17/20 | 14/20 | 10/10 | 7/10 |
| Fusi 4 metode (+ELA, lama) | 17/20 | 17/20 | 17/20 | 14/20 | 10/10 | 7/10 |
| Fusi Metadata+CNN | 16/20 | 16/20 | 16/20 | 12/20 | 10/10 | 7/10 |
| Fusi Metadata+Noise | 18/20 | 19/20 | 18/20 | 6/20 | 9/10 | 4/10 |

Uji McNemar eksak (fusi 3 metode vs pembanding):

| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |
|---|---|---|---|
| Metadata | 21 | 9 | 0.04277 |
| ELA | 22 | 5 | 0.001514 |
| Local Noise Variance | 12 | 4 | 0.07681 |
| CNN MobileNetV2 | 8 | 4 | 0.3877 |
| Fusi 4 metode (+ELA, lama) | 0 | 0 | 1 |
| Fusi Metadata+CNN | 9 | 4 | 0.2668 |
| Fusi Metadata+Noise | 12 | 4 | 0.07681 |
| Fusi Noise+CNN (piksel) | 4 | 5 | 1 |

IK 95% bootstrap akurasi fusi 3 metode: 74.0%–89.0%

## Metode piksel dinilai dengan label piksel (Skenario A tanpa G3, n = 80)

G3 hanya diubah metadatanya; pikselnya identik dengan G1, sehingga ELA/noise/CNN memang tidak mungkin mendeteksinya.

| Metode | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| ELA | 7 | 43 | 7 | 23 | 62.5% | 50.0% | 23.3% | 31.8% | 0.713 |
| Local Noise Variance | 20 | 46 | 4 | 10 | 82.5% | 83.3% | 66.7% | 74.1% | 0.825 |
| CNN MobileNetV2 | 20 | 43 | 7 | 10 | 78.8% | 74.1% | 66.7% | 70.2% | 0.845 |
| Fusi Noise+CNN (piksel) | 25 | 41 | 9 | 5 | 82.5% | 73.5% | 83.3% | 78.1% | 0.904 |

## Bobot fusi (log-odds) rerata ± sd dari 250 fold

* Metadata: 1.853 ± 0.080
* Local Noise Variance: 0.991 ± 0.139
* CNN MobileNetV2: 1.043 ± 0.076
* b0: 0.496 ± 0.165
