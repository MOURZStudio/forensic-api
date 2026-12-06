# Sistem Forensik Citra — Versi Tesis

Maulana Ahmad Nugroho (25917001), Magister Informatika UII.
Integrasi **Metadata Analysis, Local Noise Variance, dan CNN MobileNetV2** (ELA dikeluarkan setelah uji ablasi)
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
| `web/forensik-citra-tesis.html` | Halaman web tesis (tempel ke widget HTML Elementor, halaman baru) |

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

### 2. ELA (resolusi asli, wajah vs latar) — DIKELUARKAN, hanya untuk ablasi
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

## Keputusan: ELA dikeluarkan (6 Des 2026)
Berdasarkan ablasi, ELA tidak menambah akurasi (bobot fusi 0,10 ± 0,23, menghapusnya tidak mengubah hasil secara
signifikan, McNemar p ≥ 0,5). Sistem utama tesis menjadi **3 metode: Metadata, Local Noise Variance, CNN MobileNetV2**.
ELA tetap dihitung di `evaluate_tesis.py` hanya sebagai pembanding ablasi. Judul tesis perlu direvisi.

## CNN dilatih ulang (6 Des 2026)
MobileNetV2 dilatih ulang (`train_cnn_tesis.py`) pada 26.000 wajah: dataset Kaggle "Deepfake and real images"
(wajah in-the-wild, palsu = penukaran wajah hasil blending; turunan OpenForensics) dan subset 8020 dari
"140k Real and Fake Faces" (StyleGAN). 100 foto uji tesis tidak dipakai. Hasil pada split uji dataset latih
(3.000 wajah): akurasi 87,0%, AUC 0,949 (model publikasi: akurasi validasi 78,6% hanya StyleGAN).
Pada 100 foto tesis: StyleGAN G6 10/10 (lama 9/10), tetapi face swap G4 tetap tidak terdeteksi (1/20; lama 9/20 tanpa kalibrasi)
karena face swap pada data uji (resolusi tinggi, blending halus) berbeda dengan face swap pada data latih (kesenjangan domain).
Model publikasi tidak diubah; model tesis ada di `model/cnn_mobilenetv2_tesis.tflite`.

### Fine-tune lanjutan dengan foto Pixnova (CNN v2 dan v3)
Model v1 di-fine-tune 3 epoch lagi (`finetune_cnn_tambahan.py`) dengan foto dari folder peneliti "CNN Train" yang dicampur
dengan 26.000 wajah sebelumnya. Face swap PNG dikompres ulang ke JPEG agar CNN tidak belajar perbedaan format.
Wajah pada foto tambahan berbeda dari subjek 100 foto uji.
- v2: 12 asli + 20 face swap Pixnova. Face swap uji G4 (CNN saja): 7/20.
- **v3 (dipakai)**: 46 asli + 70 face swap Pixnova (5 crop bukan wajah dibuang). G4: **16/20** sebelum kalibrasi;
  uji dataset latih 86,3%. v1 dan v2 disimpan di `model/`.

## Ringkasan hasil (detail: `hasil/ringkasan.md`, CNN v3)

| Sistem | A: data apa adanya | B: swap disimpan JPEG | W: simulasi WhatsApp |
|---|---|---|---|
| Publikasi, gabungan 2 metode | 63% | – | – |
| `app_v2.py`, gabungan 4 metode lama | 50% | – | – |
| Metadata saja | 90% | 70% | 70% |
| Local Noise Variance saja | 68% | 68% | 74% |
| CNN v3 saja | 67% | 67% | 78% |
| **Fusi 3 metode (utama, CNN v3)** | **93%** | **89%** | **82%** |
| Fusi 3 metode, CNN v2 | 95% | 89% | 78% |
| Fusi 3 metode, CNN v1 | 94% | 87% | 76% |
| Fusi 3 metode, CNN publikasi | 91% | 86% | 78% |

McNemar fusi 3 metode vs metode tunggal: skenario B Metadata p = 0,0002, Noise p = 0,0003, CNN p < 0,001;
skenario W Metadata p = 0,043, Noise p = 0,077, CNN p = 0,39; skenario A vs Metadata p = 0,51.
AUC fusi skenario W 0,880 (Noise 0,748, CNN 0,845). Label piksel: CNN v3 78,8% (AUC 0,845), Noise 82,5% (AUC 0,825).
Bobot fusi (log-odds, 250 fold): Metadata 1,85 ± 0,08; Noise 0,99 ± 0,14; CNN 1,04 ± 0,08.

## Temuan penting
1. Hipotesis "integrasi menurunkan kesalahan dibanding metode tunggal" **didukung**, terutama pada skenario realistis B.
2. **Local Noise Variance** adalah metode piksel terkuat (label piksel: akurasi 82,5%, AUC 0,825) dan satu-satunya
   yang mendeteksi face swap tanpa metadata (16/20 di skenario B). Dipertahankan.
3. **ELA** tidak berkontribusi dan dikeluarkan.
4. Setelah dilatih dengan 70 contoh face swap Pixnova, CNN v3 menjadi metode piksel yang setara dengan Noise
   (AUC 0,845 vs 0,825) dan paling tahan kompresi WhatsApp (G4 12/20 vs Noise 6/20). Noise dan CNN saling melengkapi:
   pada simulasi WhatsApp fusi mencapai 82% (AUC 0,880). Kekurangannya, positif palsu CNN pada foto asli naik
   (G1 4/20 salah), dan kontribusi tiap metode piksel dalam fusi masih belum signifikan pada n = 100.
5. Keterbatasan: 100 citra dari sedikit perangkat, 20 face swap dari sedikit foto sumber, edit metadata yang kasar.

## Halaman web tesis (6 Des 2026)
`web/forensik-citra-tesis.html` adalah tampilan WordPress untuk sistem tesis (halaman baru, misalnya `/forensik-citra-tesis/`;
halaman publikasi dan skripsi tidak diubah). ELA tidak lagi dihitung di API (`with_ela=False`); hasil fusi identik
karena ELA memang tidak ikut fusi. Setiap angka di halaman berasal dari JSON `POST /analyze`:
- Ringkasan & Fusi: skor tiap metode, ambang, keputusan tunggal, logit, bobot, kontribusi wᵢ·logit(sᵢ), b₀, z, WS, T.
- Metadata: status tiga kategori, merek/model/nama perangkat dari database, software, timestamp, indikator anomali + bobot, noisy-OR.
- Local Noise Variance: area wajah vs latar, peta residu, n_wajah, n_latar, r, perhitungan regresi logistik per fitur.
- CNN: crop 224×224, p(asli), skor mentah, kalibrasi Platt.
- Berkas & Bukti: nama, ukuran, SHA-256, dimensi, deteksi wajah, waktu proses, versi, model.
Tombol "Unduh JSON" menyimpan angka tanpa pembulatan sebagai bukti. Uji lokal: `python tesis/app_tesis.py`, lalu buka
halaman dengan `?api=http://localhost:5002`. Alamat API produksi diatur di variabel `DEFAULT_API`.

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
