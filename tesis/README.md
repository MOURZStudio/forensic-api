# Sistem Forensik Citra — Versi Tesis

Maulana Ahmad Nugroho (25917001), Magister Informatika UII.
Integrasi **Metadata Analysis, Error Level Analysis (ELA), Local Noise Variance, dan CNN MobileNetV2**
untuk deteksi manipulasi citra wajah pada *digital onboarding* perbankan.

> Versi publikasi (`app_publikasi.py`) dan `app_v2.py` **tidak diubah**. Lihat `docs/CATATAN_PUBLIKASI.md`.
> Status: **analisis/eksperimen**. Naskah tesis belum ditulis ulang.

## Isi folder

| Berkas | Fungsi |
|---|---|
| `forensik_tesis.py` | Inti 4 metode + fusi (dipakai API dan evaluasi, hasil identik) |
| `app_tesis.py` | API Flask (`POST /analyze`) |
| `evaluate_tesis.py` | Evaluasi validasi silang, ablasi, McNemar, uji ketahanan |
| `build_camera_db.py` | Membangun `data/database_kamera.xlsx` |
| `data/database_kamera.xlsx` | Database merek/model kamera (bisa ditambah manual) |
| `params_tesis.json` | Parameter API (dilatih pada seluruh 100 citra; **bukan** untuk pelaporan) |
| `hasil/ringkasan.md` | Hasil evaluasi lengkap (angka resmi) |
| `hasil/hasil_per_citra.csv` | Skor dan prediksi per citra |

## Rancangan metode

### 1. Metadata Analysis (tiga status)
- **wajar**: EXIF kamera ada dan konsisten → skor 0.
- **tidak wajar**: ada bukti pemalsuan → skor noisy-OR dari indikator anomali:
  struktur berkas (ekstensi ≠ isi, bobot 0,90), merek tidak dikenal (0,90), model tidak valid untuk merek (0,90),
  *software* editing/AI (0,90), *software* bukan firmware (0,60), timestamp tidak konsisten (0,60).
  Bobot ini aturan pakar yang ditetapkan sebelum pengujian, tidak dilatih.
- **tidak tersedia**: EXIF kamera tidak ada → **bukan** bukti manipulasi; tidak ikut fusi (kontribusi 0).
- Validasi merek/model memakai `database_kamera.xlsx`: 48.446 model Android dari daftar resmi
  Google Play Supported Devices (kolom Model = tag EXIF Model), 51 model iPhone beserta rentang versi iOS,
  pola kamera digital, pola firmware, dan 48 kata kunci aplikasi editing. Firmware Samsung harus berawalan kode model;
  versi iOS harus dalam rentang model.

### 2. ELA (resolusi asli, wajah vs latar)
Rekompresi JPEG q = 90 pada resolusi asli (tanpa resize) di jendela 3× wajah. Fitur: rasio log galat wajah/latar r,
r², level galat wajah dan latar. Skor = regresi logistik terstandardisasi yang dilatih pada fold latih.
Rujukan: Krawetz (2007); Farid (2009) untuk *JPEG ghost* (diuji, tidak menambah daya pisah).

### 3. Local Noise Variance (residu high-pass, wajah vs latar)
Derau lokal diestimasi dengan kernel Laplacian Immerkær (1996) |I∗M|·√(π/2)/6, lalu median di area wajah
dibandingkan dengan latar (prinsip inkonsistensi derau: Mahdian & Saic, 2009; Lyu dkk., 2014; Gardella dkk., 2021).
Fitur dan kalibrasi sama dengan ELA. Wajah hasil *face swap* biasanya dibuat pada resolusi rendah lalu diperbesar,
sehingga derau wajah jauh lebih rendah daripada latar.

### 4. CNN MobileNetV2 (crop wajah)
Model yang sama dengan publikasi (Sandler dkk., 2018; dilatih 10.000 wajah Kaggle StyleGAN). Masukan = crop wajah YuNet
(Wu dkk., 2023), sisi 2× kotak wajah, 224×224. Skor mentah = 1 − p(asli), lalu dikalibrasi (Platt, 1999).
YuNet mendeteksi wajah pada **100/100** citra uji (keyakinan 0,889–0,953), sehingga detektor tidak perlu diganti.

### 5. Fusi (weighted scoring pada ruang log-odds)
WS = σ(b₀ + Σ wᵢ·logit(sᵢ)); metode yang tidak tersedia menyumbang 0. Manipulasi bila WS ≥ 0,50.
Bobot wᵢ dilatih dengan regresi logistik pada fold latih (*score-level fusion*: Kittler dkk., 1998; Ross & Jain, 2003),
dengan augmentasi simulasi WhatsApp dan *face swap* yang disimpan ulang sebagai JPEG, supaya fusi tidak bergantung
pada satu jejak yang mudah dihapus.

## Desain evaluasi
- 100 citra: G1 asli kamera (20), G2 asli via WhatsApp (20), G3 edit metadata (20, piksel identik G1),
  G4 *face swap* (20, berkas PNG berekstensi .jpg), G5 Kaggle real (10), G6 Kaggle fake StyleGAN (10).
- Validasi silang *stratified-group* 5-fold diulang 50 kali. Kelompok = foto sumber (dipetakan dari isi gambar),
  sehingga foto asli, versi WhatsApp, versi edit, dan *face swap* dari foto yang sama tidak terpisah antara latih dan uji
  (menghindari bias: Varma & Simon, 2006).
- Ambang T = 0,50 tetap. Uji McNemar eksak (Dietterich, 1998), IK 95% *bootstrap*.
- Tiga skenario: **A** data apa adanya; **B** *face swap* disimpan ulang JPEG (penyerang menghapus jejak PNG);
  **W** seluruh citra melalui simulasi WhatsApp (1600 px, JPEG q=92, sesuai tabel kuantisasi WA yang teramati).

## Ringkasan hasil (detail: `hasil/ringkasan.md`)

| Sistem | Akurasi | F1 | Catatan |
|---|---|---|---|
| Publikasi, gabungan (2 metode) | 63% | 58,4% | baseline publikasi |
| `app_v2.py`, gabungan (4 metode lama) | 50% | 61,5% | diuji ulang pada 100 citra yang sama |
| **Tesis A, fusi 4 metode** | **92%** | **92,0%** | vs Metadata 90% (p = 0,75), ELA 53%, Noise 68%, CNN 60% (p < 0,001) |
| **Tesis B, fusi 4 metode** | **88%** | **87,5%** | vs Metadata 70% (p = 0,0005), Noise 68%, CNN 60%, ELA 56% (p < 0,001) |
| Tesis W, fusi 4 metode | 76% | 58,6% | setara CNN 77%; jejak piksel melemah setelah kompresi WA |

Bobot fusi (log-odds, rerata ± sd dari 250 fold): Metadata 1,84 ± 0,18; Noise 1,09 ± 0,22; CNN 0,96 ± 0,18; **ELA 0,10 ± 0,23**.

## Temuan penting
1. Hipotesis "integrasi menurunkan kesalahan dibanding metode tunggal" **didukung**: kesalahan fusi lebih rendah dari
   setiap metode tunggal di skenario A dan B, dan signifikan terhadap semua metode tunggal di skenario B.
   Di skenario A selisih terhadap metadata (90% → 92%) tidak signifikan, karena metadata sudah menangkap semua
   *face swap* lewat jejak PNG berekstensi .jpg (artefak dataset).
2. **Local Noise Variance** adalah metode piksel terkuat (label piksel: akurasi 82,5%, AUC 0,825) dan satu-satunya
   yang mendeteksi *face swap* tanpa metadata (16/20 di skenario B). Bobotnya stabil (1,09 ± 0,22). **Direkomendasikan dipertahankan.**
3. **ELA** tidak berkontribusi: bobot ≈ 0 dan menghapusnya tidak menurunkan kinerja (A 91%, B 86%, W 78%; McNemar p ≥ 0,5).
   Pada data ini ELA terutama mengukur tekstur, yang sudah ditangkap lebih baik oleh analisis noise.
4. CNN kuat pada StyleGAN (G6 9/10) tetapi lemah pada *face swap* (4/20). Perbaikan butuh data latih *face swap*
   (mis. FaceForensics++, Rössler dkk., 2019) atau *self-blended images* (Shiohara & Yamasaki, 2022).
5. Keterbatasan: 100 citra dari sedikit perangkat (Samsung S22/S10+, iPhone XS), 20 *face swap* dari sedikit foto sumber,
   edit metadata yang kasar. Perlu data uji independen sebelum angka difinalkan.

## Cara menjalankan
```
pip install -r requirements_tesis.txt
python tesis/evaluate_tesis.py "/path/Analisa Foto Sample" tesis/hasil   # evaluasi + params_tesis.json
python tesis/app_tesis.py                                                 # API lokal port 5002
python tesis/build_camera_db.py supported_devices.csv                     # bangun ulang database kamera
```
`supported_devices.csv`: https://storage.googleapis.com/play_public/supported_devices.csv

## Referensi (diverifikasi melalui OpenAlex/DOI)
- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation*, 10(7). https://doi.org/10.1162/089976698300017197
- Farid, H. (2009). Exposing digital forgeries from JPEG ghosts. *IEEE TIFS*, 4(1). https://doi.org/10.1109/TIFS.2008.2012215
- Gardella, M., Musé, P., Morel, J.-M., & Colom, M. (2021). Forgery detection in digital images by multi-scale noise estimation. *Journal of Imaging*, 7(7), 119. https://doi.org/10.3390/jimaging7070119
- Immerkær, J. (1996). Fast noise variance estimation. *Computer Vision and Image Understanding*, 64(2), 300–302. https://doi.org/10.1006/cviu.1996.0060
- Kittler, J., Hatef, M., Duin, R. P. W., & Matas, J. (1998). On combining classifiers. *IEEE TPAMI*, 20(3). https://doi.org/10.1109/34.667881
- Krawetz, N. (2007). *A picture's worth: Digital image analysis and forensics*. Black Hat Briefings (bukan jurnal; tidak terindeks OpenAlex).
- Lyu, S., Pan, X., & Zhang, X. (2014). Exposing region splicing forgeries with blind local noise estimation. *IJCV*, 110. https://doi.org/10.1007/s11263-013-0688-y
- Mahdian, B., & Saic, S. (2009). Using noise inconsistencies for blind image forensics. *Image and Vision Computing*, 27(10). https://doi.org/10.1016/j.imavis.2009.02.001
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*. MIT Press.
- Ross, A., & Jain, A. (2003). Information fusion in biometrics. *Pattern Recognition Letters*, 24(13). https://doi.org/10.1016/S0167-8655(03)00079-5
- Rössler, A., dkk. (2019). FaceForensics++: Learning to detect manipulated facial images. *ICCV*. https://doi.org/10.1109/ICCV.2019.00009
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *CVPR*. https://doi.org/10.1109/CVPR.2018.00474
- Shiohara, K., & Yamasaki, T. (2022). Detecting deepfakes with self-blended images. *CVPR*. https://doi.org/10.1109/CVPR52688.2022.01816
- Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91. https://doi.org/10.1186/1471-2105-7-91
- Wu, W., Peng, H., & Yu, S. (2023). YuNet: A tiny millisecond-level face detector. *Machine Intelligence Research*, 20. https://doi.org/10.1007/s11633-023-1423-y
- Google. Google Play Supported Devices (diunduh 6 Des 2026). https://storage.googleapis.com/play_public/supported_devices.csv
