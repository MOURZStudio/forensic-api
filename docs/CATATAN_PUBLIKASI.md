# Catatan: Versi Publikasi vs Versi Tesis

> **Status: DIBEKUKAN.** `app_publikasi.py`, `evaluate_publikasi.py`, `requirements_publikasi.txt`,
> model `.tflite`, dan layanan Render publikasi **tidak boleh diubah**. Semuanya sudah dipakai
> untuk naskah publikasi (JISKa) dan disediakan sebagai baseline pembanding tesis.
> `app_v2.py` (versi lama 4 metode) juga tidak diubah. Semua perbaikan tesis ada di folder `tesis/`.

## 1. Ringkasan publikasi (2 metode: Metadata EXIF + CNN MobileNetV2)

- Rumus: S_m = min(1; 0,16c + 0,25a + 0,15b); S_c = 1 − p_asli; S = 0,40 S_m + 0,60 S_c; manipulasi bila S > 0,50.
- Hasil pada 100 citra (4 Des 2026), dikutip dari catatan penulis:

| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| Metadata | 43 | 20 | 30 | 7 | 63% | 58,90% | 86% | 69,92% |
| CNN | 22 | 42 | 8 | 28 | 64% | 73,33% | 44% | 55,00% |
| Gabungan | 26 | 37 | 13 | 24 | 63% | 66,67% | 52% | 58,43% |

- McNemar gabungan vs metode tunggal: p = 1,00. **Hipotesis "gabungan lebih baik" tidak terbukti.**

## 2. Penyebab hasil publikasi tidak sesuai hipotesis

### Metadata
1. Skor hampir biner: EXIF kosong langsung S_m = 1, sehingga foto asli tanpa EXIF (WhatsApp, Kaggle real) selalu dianggap manipulasi (G2 dan G5 = 0 benar).
2. "EXIF hilang" disamakan dengan "EXIF palsu", padahal hilang = tidak ada bukti, palsu = bukti manipulasi.
3. Validasi kamera lemah: model fiktif (iPhone 0/2/20) dan merek di luar daftar (Nokia Flip 3500, Ericsson, Samsul) lolos.
4. Bobot 0,16/0,25/0,15 ditentukan manual tanpa data validasi.

### CNN
1. Dilatih hanya pada wajah StyleGAN (Kaggle 140k, 10.000 citra, val acc 78,6%), lemah pada *face swap*.
2. Kesenjangan domain antara wajah Kaggle (crop rapi 256 px) dan foto ponsel.
3. Keluaran tidak terkalibrasi (banyak foto asli di 0,4–0,55).

### Fusi
1. W_m (0,40) < T (0,50): metadata sendirian tidak pernah bisa memutuskan manipulasi. G3 edit metadata: metadata benar 13/20, gabungan 0/20.
2. EXIF kosong menurunkan ambang CNN menjadi 0,167, sehingga foto asli tanpa EXIF mudah menjadi *false positive*.
3. Label kelompok edit metadata adalah "manipulasi" padahal pikselnya asli, sehingga CNN tidak mungkin mendeteksinya.

### Temuan tambahan pada `app_v2.py` (versi lama 4 metode)
1. Skor CNN terbalik: model mengeluarkan p(asli) (label alfabetis fake = 0, real = 1), tetapi dipakai langsung sebagai skor manipulasi. Diperbaiki hanya di publikasi (commit 4e32e0c).
2. CNN menerima citra utuh, bukan crop wajah.
3. ELA dihitung setelah citra diperkecil ke 600 px, sehingga jejak kompresi JPEG asli hilang.
4. "Noise variance" adalah variansi piksel mentah per blok 8×8 (mengukur tekstur, bukan derau).
5. Bobot 30/25/20/25 dan bonus +10%/+8% ditetapkan manual.
6. Hasil uji ulang `app_v2.py` pada 100 citra yang sama: ELA 49%, Metadata 50%, CNN 43%, Noise 49%, Gabungan 50% (lihat `tesis/hasil/baseline_app_v2_per_citra.csv`).

## 3. Pelajaran yang diterapkan di versi tesis
Lihat `tesis/README.md`.
