# Eksperimen: Local Noise Variance dengan 1 fitur (13 Des 2026)

**Status: EKSPERIMEN. Tidak diterapkan ke sistem utama.** Versi stabil tetap utuh di branch `claude/project-thread-o3f0wx`
(commit `ab06f7f`). `tesis/hasil/`, `tesis/params_tesis.json`, API, dan web tidak diubah.
Mode default `TESIS_NOISE_MODE=4fitur` memberi hasil identik dengan `tesis/hasil/ringkasan.md` (sudah dicek ulang).

## Tujuan
Menyederhanakan skor Noise menjadi satu rumus kalibrasi Platt (1999) yang sama dengan CNN:
skor = 1 / (1 + e^−(a·x + b)), dengan x satu angka.

## Varian yang diuji (protokol sama: stratified-group 5-fold ×50, T = 0,50, skenario A, B, W)
| Mode | Fitur Noise |
|---|---|
| `4fitur` (lama) | r, r², ln n_wajah, ln n_latar |
| `1fitur` | r saja |
| `1fitur_abs` | \|r\| saja |
| `1fitur_wajah` | ln n_wajah saja |
| `2fitur` | r, r² |

r = ln((n_wajah+0,05)/(n_latar+0,05)).

## Hasil (akurasi / AUC)
| | Lama 4 fitur | 1 fitur r | 1 fitur \|r\| | 1 fitur derau wajah | 2 fitur r, r² |
|---|---|---|---|---|---|
| Noise saja, A | **68% / 0,714** | 50% / 0,452 | 54% / 0,466 | 61% / 0,624 | 53% / 0,625 |
| Noise saja, label piksel | **82,5% / 0,825** | 62,5% / 0,409 | 66% / 0,506 | 75% / 0,649 | 65% / 0,715 |
| Fusi 3 metode, A | 93% / 0,983 | 94% / 0,984 | 95% / 0,988 | 93% / 0,978 | 95% / 0,985 |
| Fusi 3 metode, B | **89% / 0,964** | 87% / 0,952 | 87% / 0,949 | 88% / 0,954 | 88% / 0,950 |
| Fusi 3 metode, W | **82% / 0,880** | 77% / 0,836 | 80% / 0,848 | 78% / 0,837 | 77% / 0,869 |
| Fusi Metadata+Noise, B | **88% / 0,936** | 70% / 0,780 | 72% / 0,797 | 82% / 0,880 | 73% / 0,891 |
| Face swap G4 terdeteksi Noise (A/B) | **16/20** | 0/20 | 0/20 | 12/20 | 4/20 |
| Bobot Noise di fusi | **0,99 ± 0,14** | −0,11 ± 0,32 | 0,88 ± 0,23 | 0,75 ± 0,27 | 0,84 ± 0,12 |

## Mengapa 1 fitur r gagal
Rasio r bergerak dua arah: face swap (G4) punya wajah lebih halus dari latar (median r = −0,30),
sedangkan wajah StyleGAN (G6) lebih kasar dari latar (median r = +1,31), dan foto asli di tengah (+0,3).
Rumus σ(a·r + b) hanya bisa naik ke satu arah, sehingga tidak bisa menangkap keduanya; bobot fusi Noise jatuh ke ≈ 0
dan Noise praktis tidak berkontribusi. Varian satu angka lain (|r|, derau wajah) juga kehilangan sebagian besar daya pisah.
Level derau absolut wajah dan latar dibutuhkan agar face swap yang disimpan ulang JPEG tetap terdeteksi.

## Rekomendasi
Pertahankan model 4 fitur (hitungan tidak diubah). Sederhanakan **penyajian**: Noise dan CNN sama-sama
skor = σ(z), yaitu regresi logistik (kalibrasi Platt adalah regresi logistik dengan satu masukan).
CNN: z = a·x + b. Noise: z = b + a₁x₁ + a₂x₂ + a₃x₃ + a₄x₄. Tabel μ, σ, koefisien dipindah ke lampiran.

## Menjalankan ulang
```
cp tesis/hasil/fitur_per_citra.json /tmp/out/
TESIS_NOISE_MODE=1fitur python tesis/eksperimen_noise_1fitur/jalankan_dari_cache.py /tmp/out
git checkout tesis/params_tesis.json
python tesis/eksperimen_noise_1fitur/bandingkan.py
```
