"""
forensik_tesis.py — inti sistem forensik citra TESIS (3 metode utama + fusi).

Keputusan 6 Des 2026: ELA dikeluarkan dari fusi (ablasi: tidak menambah akurasi);
fitur ELA masih dihitung hanya untuk perbandingan di evaluate_tesis.py.

Maulana Ahmad Nugroho — 25917001 — Magister Informatika UII.

Modul ini TERPISAH dari app_publikasi.py (baseline publikasi, dibekukan) dan
app_v2.py (versi lama). Keduanya tidak diubah.

Perbaikan terhadap app_v2 / publikasi (lihat docs/CATATAN_PUBLIKASI.md):
  1. Metadata tiga status: wajar / tidak wajar / tidak tersedia. EXIF yang hilang
     BUKAN bukti manipulasi (publikasi: G2 WhatsApp & G5 Kaggle real selalu salah).
     Validasi merek-model memakai database_kamera.xlsx (Google Play + Apple).
  2. ELA dihitung pada resolusi asli (app_v2 meresize ke 600 px lebih dulu sehingga
     jejak kompresi JPEG hilang) dan dibandingkan antara area wajah dan latar.
  3. Local Noise Variance memakai residu high-pass (estimator Immerkaer, 1996),
     bukan variansi piksel mentah (yang mengukur tekstur, bukan derau), dan
     dibandingkan antara area wajah dan latar (Mahdian & Saic, 2009; Gardella dkk., 2021).
  4. CNN MobileNetV2 menerima crop wajah (YuNet) dan arah skor benar:
     model mengeluarkan p(asli) (label alfabetis fake=0, real=1) -> s_cnn = 1 - p(asli).
     app_v2 memakai p(asli) langsung sebagai skor manipulasi (terbalik) pada citra utuh.
  5. Fusi: skor tiap metode dikalibrasi (regresi logistik / Platt scaling) lalu
     digabung dengan pembobotan pada ruang log-odds (score-level fusion). Metode yang
     tidak tersedia (EXIF hilang) menyumbang 0 (netral), sehingga tidak menurunkan
     ambang metode lain (publikasi: EXIF kosong menurunkan ambang CNN ke 0,167).
     Bobot dilatih dengan validasi silang dan augmentasi (simulasi WhatsApp, face swap
     disimpan JPEG) agar fusi tidak bergantung pada satu jejak yang mudah dihapus.

Fungsi `extract_features()` dipakai bersama oleh API (app_tesis.py) dan uji batch
(evaluate_tesis.py) sehingga hasil web dan hasil uji identik.
"""
import datetime as dt
import io
import json
import math
import os
import re
import threading

import cv2
import numpy as np
from PIL import Image, ImageOps, ExifTags

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CAMERA_DB_PATH = os.path.join(HERE, 'data', 'database_kamera.xlsx')
PARAMS_PATH = os.path.join(HERE, 'params_tesis.json')
FACE_MODEL_PATH = os.path.join(ROOT, 'face_detection_yunet_2023mar.onnx')
# CNN tesis: MobileNetV2 dilatih ulang (OpenForensics-style face swap + Kaggle 140k StyleGAN), lihat train_cnn_tesis.py.
# Model publikasi (cnn_mobilenetv2_forensik.*) TIDAK diubah; dipakai hanya bila model tesis tidak ada.
CNN_TFLITE_PATH = os.environ.get('CNN_TFLITE', os.path.join(HERE, 'model', 'cnn_mobilenetv2_tesis.tflite'))
CNN_H5_PATH = os.path.join(ROOT, 'cnn_mobilenetv2_forensik.h5')
if not os.path.exists(CNN_TFLITE_PATH):
    CNN_TFLITE_PATH = os.path.join(ROOT, 'cnn_mobilenetv2_forensik.tflite')

VERSION = 'tesis-1.2'
METHODS = ('meta', 'noise', 'cnn')   # metode utama tesis (ELA dikeluarkan)
# Eksperimen: TESIS_NOISE_MODE=1fitur -> Noise hanya memakai r (kalibrasi Platt 1 langkah)
NOISE_MODE = os.environ.get('TESIS_NOISE_MODE', '4fitur')

# ---------------------------------------------------------------- parameter tetap
FACE_DETECT_MAX = 1280   # sisi terpanjang saat deteksi wajah
FACE_SCORE_MIN = 0.60    # ambang keyakinan YuNet (sama dengan publikasi)
CNN_MARGIN = 2.0         # crop CNN = 2 x sisi kotak wajah (sama dengan publikasi)
ELA_QUALITY = 90         # kualitas rekompresi ELA (Krawetz, 2007; Bisri & Marzuki, 2023)
EPS_ELA = 0.05
EPS_NOISE = 0.05
# kernel Immerkaer (1996) "Fast Noise Variance Estimation", CVIU 64(2):300-302
IMMERKAER_K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
IMMERKAER_C = math.sqrt(math.pi / 2.0) / 6.0

# bobot bukti metadata (aturan pakar, ditetapkan SEBELUM pengujian; tidak dilatih)
META_EVIDENCE = {
    'struktur_berkas': 0.90,   # ekstensi tidak sesuai isi berkas
    'merek_tidak_dikenal': 0.90,
    'model_tidak_valid': 0.90,
    'software_editing': 0.90,
    'software_tidak_wajar': 0.60,
    'timestamp_tidak_wajar': 0.60,
}

SIGNATURES = [
    (b'\xff\xd8\xff', 'JPEG'), (b'\x89PNG\r\n\x1a\n', 'PNG'), (b'GIF8', 'GIF'),
    (b'RIFF', 'WEBP'), (b'BM', 'BMP'), (b'II*\x00', 'TIFF'), (b'MM\x00*', 'TIFF'),
]
EXT_FORMAT = {'.jpg': 'JPEG', '.jpeg': 'JPEG', '.jpe': 'JPEG', '.png': 'PNG', '.gif': 'GIF',
              '.webp': 'WEBP', '.bmp': 'BMP', '.tif': 'TIFF', '.tiff': 'TIFF'}


# =============================================================================
# Database kamera
# =============================================================================
class CameraDB:
    def __init__(self, path=CAMERA_DB_PATH):
        import pandas as pd
        x = pd.read_excel(path, sheet_name=None, dtype=str)
        self.brands = {}
        for _, r in x['Merek'].fillna('').iterrows():
            rb = [s.strip().lower() for s in r['retail_branding_google_play'].split(';') if s.strip()]
            self.brands[r['make_exif'].strip().lower()] = (r['merek'], rb)
        and_ = x['Model_Android'].fillna('')
        self.android = {}
        for rb, md, mn in zip(and_['retail_branding'], and_['model'], and_['marketing_name']):
            self.android.setdefault(md.strip().lower(), []).append((rb.strip().lower(), mn))
        ap = x['Model_Apple'].fillna('')
        self.apple = {}
        for _, r in ap.iterrows():
            self.apple[r['model'].strip().lower()] = (
                int(float(r['tahun_rilis'])), int(float(r['ios_rilis'])),
                int(float(r['ios_maks'])) if r['ios_maks'] else None)
        self.cam_patterns = [(r['merek'], re.compile(r['pola_model_regex'], re.I))
                             for _, r in x['Pola_Kamera'].fillna('').iterrows()]
        self.sw_patterns = [(r['merek'], r['pola_software_regex'])
                            for _, r in x['Pola_Software'].fillna('').iterrows()]
        self.editing = [r['kata_kunci'].strip().lower()
                        for _, r in x['Software_Editing'].fillna('').iterrows() if r['kata_kunci'].strip()]

    def brand(self, make):
        return self.brands.get((make or '').strip().lower())

    def validate_model(self, make, model):
        """(valid, keterangan, info)"""
        mk = (make or '').strip().lower()
        md = (model or '').strip()
        mdl = md.lower()
        if not md:
            return False, 'Model tidak ada', None
        b = self.brand(mk)
        if b is None:
            return False, 'Merek "%s" tidak ada di database' % make, None
        merek, retail = b
        if merek == 'Apple':
            if mdl in self.apple:
                return True, 'Model Apple terdaftar', self.apple[mdl]
            for m, pat in self.cam_patterns:
                if m.startswith('Apple') and pat.search(md):
                    return True, 'Model iPad (pola)', None
            return False, 'Model "%s" bukan model Apple yang terdaftar' % md, None
        if mdl in self.android:
            hits = self.android[mdl]
            if not retail or any(rb in retail for rb, _ in hits):
                return True, 'Terdaftar di Google Play: %s' % hits[0][1], None
            return False, 'Model "%s" terdaftar untuk merek lain (%s)' % (md, hits[0][0]), None
        # nama model dengan awalan merek, mis. "Nokia X20", "Redmi Note 8"
        for m, pat in self.cam_patterns:
            if m.lower().startswith(merek.lower()[:4]) and pat.search(md):
                return True, 'Sesuai pola model %s' % m, None
        return False, 'Model "%s" tidak terdaftar untuk merek %s' % (md, merek), None

    def classify_software(self, make, model, software, apple_info=None):
        """(kategori, keterangan); kategori: none | wajar | editing | tidak_wajar"""
        sw = (software or '').strip()
        if not sw:
            return 'none', 'Tidak ada tag Software'
        low = sw.lower()
        for k in self.editing:
            if re.search(r'(^|[^a-z])' + re.escape(k) + r'($|[^a-z])', low):
                return 'editing', 'Aplikasi editing/AI: "%s"' % sw
        b = self.brand(make)
        merek = b[0] if b else ''
        if merek == 'Apple':
            m = re.match(r'^(\d{1,2})(\.\d{1,2}){0,2}$', sw)
            if not m:
                return 'tidak_wajar', 'Software "%s" bukan versi iOS' % sw
            if apple_info:
                major = int(m.group(1)); _, ios_min, ios_max = apple_info
                if major < ios_min or (ios_max is not None and major > ios_max):
                    return 'tidak_wajar', 'iOS %s di luar rentang model (%s-%s)' % (sw, ios_min, ios_max or 'kini')
            return 'wajar', 'Versi iOS'
        if merek == 'Samsung':
            code = re.sub(r'^sm-', '', (model or '').strip().lower())
            if code and low.startswith(code):
                return 'wajar', 'Kode firmware Samsung sesuai model'
        for m, pat in self.sw_patterns:
            p = pat.replace('{MODEL_NO_SM}', re.escape(re.sub(r'^SM-', '', model or '', flags=re.I)))
            if m in (merek, 'Umum') and re.search(p, sw, re.I):
                return 'wajar', 'Pola firmware/aplikasi kamera (%s)' % m
        return 'tidak_wajar', 'Software "%s" tidak dikenal sebagai firmware kamera' % sw


_DB = None
_DB_LOCK = threading.Lock()


def get_db():
    global _DB
    with _DB_LOCK:
        if _DB is None:
            _DB = CameraDB()
    return _DB


# =============================================================================
# Metode 1 — Analisis Metadata (tiga status)
# =============================================================================
def file_signature(file_bytes):
    for sig, fmt in SIGNATURES:
        if file_bytes[:len(sig)] == sig:
            return fmt
    return 'TIDAK_DIKENAL'


def read_exif(img):
    exif = {}
    try:
        ex = img.getexif()
        for k, v in ex.items():
            exif[ExifTags.TAGS.get(k, str(k))] = v
        for ifd in (0x8769, 0x8825):
            try:
                for k, v in ex.get_ifd(ifd).items():
                    exif[ExifTags.TAGS.get(k, str(k)) if ifd == 0x8769 else 'GPS' + str(k)] = v
            except Exception:
                pass
    except Exception:
        pass
    return {k: (v.decode('latin-1', 'ignore') if isinstance(v, bytes) else v) for k, v in exif.items()}


def _parse_dt(s):
    try:
        return dt.datetime.strptime(str(s).strip()[:19], '%Y:%m:%d %H:%M:%S')
    except Exception:
        return None


def run_metadata(file_bytes, img, filename=None, now=None):
    db = get_db()
    now = now or dt.datetime.now()
    exif = read_exif(img)
    make = str(exif.get('Make', '') or '').strip().strip('\x00')
    model = str(exif.get('Model', '') or '').strip().strip('\x00')
    software = str(exif.get('Software', '') or '').strip().strip('\x00')
    t_orig = exif.get('DateTimeOriginal') or ''
    t_mod = exif.get('DateTime') or ''
    ind = []

    def add(kode, ok, nilai, ket):
        ind.append({'kode': kode, 'anomali': not ok, 'nilai': str(nilai)[:120], 'keterangan': ket,
                    'bobot': META_EVIDENCE[kode]})

    # struktur berkas: tanda tangan berkas vs ekstensi
    sig = file_signature(file_bytes)
    ext = os.path.splitext(filename or '')[1].lower()
    if ext in EXT_FORMAT:
        add('struktur_berkas', EXT_FORMAT[ext] == sig, '%s / isi %s' % (ext, sig),
            'Ekstensi sesuai isi berkas' if EXT_FORMAT[ext] == sig else
            'Ekstensi %s tetapi isi berkas %s (berkas diubah/dikonversi)' % (ext, sig))

    has_camera_exif = bool(make or model or t_orig)
    merek_db, nama_perangkat, tahun_rilis = None, None, None
    if has_camera_exif:
        b = db.brand(make)
        merek_db = b[0] if b else None
        add('merek_tidak_dikenal', b is not None, make or '-',
            'Merek dikenal (%s)' % b[0] if b else 'Merek tidak dikenal / tidak ada')
        valid, ket, info = db.validate_model(make, model) if b else (True, 'dilewati (merek tidak dikenal)', None)
        add('model_tidak_valid', valid, model or '-', ket)
        if valid and merek_db == 'Apple':
            nama_perangkat = model
            tahun_rilis = info[0] if info else None
        elif valid and model.strip().lower() in db.android:
            nama_perangkat = db.android[model.strip().lower()][0][1]
        cat, ket_sw = db.classify_software(make, model, software, info)
        if cat == 'editing':
            add('software_editing', False, software, ket_sw)
        else:
            add('software_tidak_wajar', cat != 'tidak_wajar', software or '-', ket_sw)
        d0, d1 = _parse_dt(t_orig), _parse_dt(t_mod)
        ok_t, ket_t = True, 'Timestamp konsisten'
        if d0 is None:
            ok_t, ket_t = False, 'DateTimeOriginal tidak ada/tidak valid'
        elif d0 > now + dt.timedelta(days=1):
            ok_t, ket_t = False, 'DateTimeOriginal di masa depan'
        elif info and d0.year < info[0]:
            ok_t, ket_t = False, 'Foto lebih tua dari tahun rilis model (%d)' % info[0]
        elif d1 is not None and d1 < d0 - dt.timedelta(minutes=1):
            ok_t, ket_t = False, 'DateTime lebih awal dari DateTimeOriginal'
        add('timestamp_tidak_wajar', ok_t, t_orig or '-', ket_t)

    # skor: noisy-OR dari bukti yang anomali
    p_ok = 1.0
    for i in ind:
        if i['anomali']:
            p_ok *= (1.0 - META_EVIDENCE[i['kode']])
    s = 1.0 - p_ok
    anomalies = [i for i in ind if i['anomali']]
    exif_extra = {k: str(exif.get(k, '') or '').strip('\x00 ')[:80] for k in
                  ('DateTime', 'DateTimeDigitized', 'OffsetTime', 'LensModel', 'FocalLength', 'ExifImageWidth',
                   'ExifImageHeight', 'Orientation')}
    if anomalies:
        status = 'tidak_wajar'
    elif has_camera_exif:
        status = 'wajar'
    else:
        status = 'tidak_tersedia'
    return {
        'method': 'Metadata', 'status': status,
        'score': round(s, 4) if status != 'tidak_tersedia' else None,
        'make': make, 'model': model, 'software': software, 'datetime_original': str(t_orig),
        'merek_db': merek_db, 'nama_perangkat': nama_perangkat, 'tahun_rilis_model': tahun_rilis,
        'exif_count': len(exif), 'exif_lain': exif_extra, 'format_berkas': sig, 'ekstensi': ext,
        'noisy_or': {'p_tidak_anomali': round(p_ok, 6), 'jumlah_anomali': len(anomalies)},
        'indikator': ind,
    }


# =============================================================================
# Praproses: orientasi & deteksi wajah (YuNet; Wu dkk., 2023)
# =============================================================================
_FACE = None
_FACE_LOCK = threading.Lock()


def load_oriented(file_bytes):
    """(raw, img): raw = objek berkas asli TANPA dekode piksel (cukup untuk membaca EXIF),
    img = citra RGB setelah koreksi orientasi EXIF. Hemat memori: piksel hanya didekode sekali
    dan tidak ada salinan RGB ganda (penting untuk server 512 MB)."""
    raw = Image.open(io.BytesIO(file_bytes))
    raw.getexif()
    dec = Image.open(io.BytesIO(file_bytes))
    dec.load()
    ImageOps.exif_transpose(dec, in_place=True)
    img = dec
    if img.mode in ('RGBA', 'LA', 'P'):
        if img.mode != 'RGBA':
            img = img.convert('RGBA')
        bg = Image.new('RGB', img.size, (255, 255, 255))
        bg.paste(img, mask=img.getchannel('A'))
        img = bg
    if img.mode != 'RGB':
        img = img.convert('RGB')
    return raw, img


def detect_face(rgb):
    H, W = rgb.shape[:2]
    s = min(1.0, FACE_DETECT_MAX / max(W, H))
    small = cv2.resize(rgb, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    # detektor dibuat per panggilan (cepat, model 230 KB) agar buffer jaringan untuk ukuran
    # citra sebelumnya tidak tertahan di memori; hasil deteksi identik
    det = cv2.FaceDetectorYN.create(FACE_MODEL_PATH, '', (bgr.shape[1], bgr.shape[0]), FACE_SCORE_MIN)
    _, faces = det.detect(bgr)
    del det
    if faces is None or len(faces) == 0:
        return None
    b = max(faces, key=lambda f: f[2] * f[3])
    x, y, w, h = [float(v) / s for v in b[:4]]
    return {'box': [x, y, w, h], 'confidence': float(b[14]), 'count': int(len(faces))}


def _regions(shape, box):
    """Jendela analisis (3x wajah) + mask wajah (2/3 tengah kotak) + mask latar."""
    H, W = shape[:2]
    x, y, w, h = box
    side = max(w, h)
    X0 = int(max(0, x - side)); Y0 = int(max(0, y - side))
    X1 = int(min(W, x + w + side)); Y1 = int(min(H, y + h + side))
    hh, ww = Y1 - Y0, X1 - X0
    fm = np.zeros((hh, ww), bool)
    fx, fy = int(x - X0 + w / 6), int(y - Y0 + h / 6)
    fm[max(fy, 0):fy + int(h * 2 / 3), max(fx, 0):fx + int(w * 2 / 3)] = True
    bm = np.ones((hh, ww), bool)
    bx, by = int(x - X0 - 0.15 * w), int(y - Y0 - 0.15 * h)
    bm[max(by, 0):by + int(1.3 * h), max(bx, 0):bx + int(1.3 * w)] = False
    if bm.sum() < 1000:   # citra hampir seluruhnya wajah (mis. Kaggle 256 px)
        bm = ~fm
    return (Y0, Y1, X0, X1), fm, bm


# =============================================================================
# Metode 2 — Error Level Analysis (resolusi asli, wajah vs latar)
# =============================================================================
def ela_map(rgb, quality=ELA_QUALITY):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, 'JPEG', quality=quality)
    rec = np.asarray(Image.open(buf).convert('RGB'), np.float32)
    return np.sqrt(((rgb.astype(np.float32) - rec) ** 2).mean(2))


def run_ela_features(rgb, face):
    if face is None:
        e = ela_map(rgb)
        return {'ela_global': float(e.mean()), 'ela_ratio': None}
    (Y0, Y1, X0, X1), fm, bm = _regions(rgb.shape, face['box'])
    e = ela_map(np.ascontiguousarray(rgb[Y0:Y1, X0:X1]))
    ef, eb = float(e[fm].mean()), float(e[bm].mean())
    return {'ela_face': ef, 'ela_bg': eb, 'ela_global': float(e.mean()),
            'ela_ratio': math.log((ef + EPS_ELA) / (eb + EPS_ELA)), '_map': e}


# =============================================================================
# Metode 3 — Local Noise Variance (residu Immerkaer, wajah vs latar)
# =============================================================================
def noise_residual(gray):
    # |I * M| * sqrt(pi/2)/6, dihitung in-place (nilai identik, hemat memori)
    r = gray.astype(np.float32)
    cv2.filter2D(r, -1, IMMERKAER_K, dst=r)
    np.abs(r, out=r)
    r *= np.float32(IMMERKAER_C)
    return r


def run_noise_features(rgb, face):
    if face is None:
        return {'noise_ratio': None}
    (Y0, Y1, X0, X1), fm, bm = _regions(rgb.shape, face['box'])
    g = cv2.cvtColor(rgb[Y0:Y1, X0:X1], cv2.COLOR_RGB2GRAY)
    r = noise_residual(g)
    del g
    nf = float(np.median(r[fm], overwrite_input=True))
    del fm
    nb = float(np.median(r[bm], overwrite_input=True))
    del bm
    # peta residu hanya untuk visual: diperkecil ke maks. 600 px agar tidak menahan memori
    sc = min(1.0, 600.0 / max(r.shape))
    vis = cv2.resize(r, (max(1, int(r.shape[1] * sc)), max(1, int(r.shape[0] * sc))),
                     interpolation=cv2.INTER_AREA) if sc < 1 else r
    return {'noise_face': nf, 'noise_bg': nb,
            'noise_ratio': math.log((nf + EPS_NOISE) / (nb + EPS_NOISE)), '_map': vis}


# =============================================================================
# Metode 4 — CNN MobileNetV2 (crop wajah)
# =============================================================================
_CNN = None
_CNN_LOCK = threading.Lock()


def _get_cnn():
    global _CNN
    with _CNN_LOCK:
        if _CNN is None:
            try:
                from ai_edge_litert.interpreter import Interpreter
                it = Interpreter(model_path=CNN_TFLITE_PATH, num_threads=2)
                it.allocate_tensors()
                _CNN = ('tflite', it)
            except Exception:
                import tensorflow as tf
                _CNN = ('keras', tf.keras.models.load_model(CNN_H5_PATH, compile=False))
    return _CNN


def cnn_p_real(img224):
    kind, m = _get_cnn()
    x = (np.asarray(img224, np.float32) / 255.0)[None]
    if kind == 'tflite':
        with _CNN_LOCK:
            m.set_tensor(m.get_input_details()[0]['index'], x)
            m.invoke()
            return float(m.get_tensor(m.get_output_details()[0]['index'])[0, 0])
    return float(m(x, training=False)[0, 0])


def run_cnn_features(rgb, face):
    """rgb = array numpy citra (H, W, 3). Crop diambil langsung dari array (piksel identik dengan
    PIL.Image.crop, termasuk padding hitam bila kotak melewati tepi) agar tidak perlu salinan PIL penuh."""
    H, W = rgb.shape[:2]
    if face is not None:
        x, y, w, h = face['box']
        side = min(max(w, h) * CNN_MARGIN, W, H)
        cx, cy = x + w / 2, y + h / 2
        l = int(round(min(max(cx - side / 2, 0), W - side)))
        t = int(round(min(max(cy - side / 2, 0), H - side)))
        n = int(side)
        buf = np.zeros((n, n, 3), np.uint8)
        y0, y1, x0, x1 = max(t, 0), min(t + n, H), max(l, 0), min(l + n, W)
        if y1 > y0 and x1 > x0:
            buf[y0 - t:y1 - t, x0 - l:x1 - l] = rgb[y0:y1, x0:x1]
        crop = Image.fromarray(buf)
    else:
        crop = Image.fromarray(rgb)
        crop.thumbnail((600, 600))
    c224 = crop.resize((224, 224), Image.BILINEAR)
    p = cnn_p_real(c224)
    return {'cnn_p_real': p, 'cnn_raw': 1.0 - p, 'crop_wajah': face is not None, '_crop': c224}


# =============================================================================
# Ekstraksi fitur gabungan (dipakai API & evaluasi)
# =============================================================================
def extract_features(file_bytes, filename=None, keep_maps=False, with_ela=True):
    """with_ela=True hanya untuk ablasi di evaluate_tesis.py; API memakai with_ela=False
    (ELA tidak ikut fusi sehingga hasil fusi tidak berubah)."""
    raw, img = load_oriented(file_bytes)
    rgb = np.asarray(img)
    size = img.size
    img.close()
    del img   # hanya satu salinan piksel resolusi penuh yang disimpan (hemat memori server)
    face = detect_face(rgb)
    meta = run_metadata(file_bytes, raw, filename)
    ela = run_ela_features(rgb, face) if with_ela else {}
    noi = run_noise_features(rgb, face)
    cnn = run_cnn_features(rgb, face)
    f = {
        'face_detected': face is not None,
        'face_conf': face['confidence'] if face else 0.0,
        'meta_status': meta['status'], 'meta_score': meta['score'],
        **({'ela_ratio': ela.get('ela_ratio'), 'ela_face': ela.get('ela_face'), 'ela_bg': ela.get('ela_bg')}
           if with_ela else {}),
        'noise_ratio': noi.get('noise_ratio'), 'noise_face': noi.get('noise_face'), 'noise_bg': noi.get('noise_bg'),
        'cnn_raw': cnn['cnn_raw'],
    }
    detail = {'metadata': meta, 'face': face,
              'noise': {k: v for k, v in noi.items() if k != '_map'},
              'cnn': {k: v for k, v in cnn.items() if k != '_crop'},
              'citra': {'lebar': size[0], 'tinggi': size[1]}}
    if with_ela:
        detail['ela'] = {k: v for k, v in ela.items() if k != '_map'}
    if keep_maps:
        detail['_maps'] = {'ela': ela.get('_map'), 'noise': noi.get('_map'), 'rgb': rgb, 'cnn_crop': cnn['_crop'],
                           'face': face}
    return f, detail


# =============================================================================
# Skor per metode & fusi (parameter hasil kalibrasi di params_tesis.json)
# =============================================================================
def _sig(z):
    return 1.0 / (1.0 + math.exp(-z))


def _logit(p, eps=0.02):
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def method_inputs(f):
    """Fitur masukan tiap metode (dirancang dari prinsip forensik, tetap untuk semua citra).
    ELA & noise: rasio log wajah/latar r (dua arah: wajah lebih halus = face swap hasil
    upscaling; wajah lebih kasar dari latar = latar sintetis yang kabur), r^2 (besarnya
    inkonsistensi tanpa melihat arah), serta level absolut wajah & latar."""
    L = lambda v: math.log(v + 0.05)
    x = {'meta': None if f['meta_score'] is None else float(f['meta_score'])}
    for m in ('ela', 'noise'):
        r = f.get(m + '_ratio')
        if m + '_ratio' not in f:
            continue
        if r is None:
            x[m] = None
        elif m == 'noise' and NOISE_MODE == '1fitur':
            x[m] = [r]   # eksperimen: kalibrasi Platt satu langkah, skor = sigmoid(a*r + b)
        elif m == 'noise' and NOISE_MODE == '1fitur_abs':
            x[m] = [abs(r)]   # eksperimen: besar inkonsistensi |r| tanpa arah, skor = sigmoid(a*|r| + b)
        elif m == 'noise' and NOISE_MODE == '1fitur_wajah':
            x[m] = [L(f[m + '_face'])]   # eksperimen: hanya level derau wajah ln(n_wajah + 0,05)
        elif m == 'noise' and NOISE_MODE == '2fitur':
            x[m] = [r, r * r]   # eksperimen: arah + besar inkonsistensi
        else:
            x[m] = [r, r * r, L(f[m + '_face']), L(f[m + '_bg'])]
    p = min(max(f['cnn_raw'], 1e-4), 1 - 1e-4)
    x['cnn'] = [math.log(p / (1 - p))]
    return x


def method_scores(f, P):
    """Skor 0..1 per metode. Metadata = aturan pakar (noisy-OR); ELA, noise, CNN =
    regresi logistik terstandardisasi (kalibrasi Platt) yang dilatih pada data latih."""
    x = method_inputs(f)
    s = {'meta': x['meta']}
    for m in ('ela', 'noise', 'cnn'):
        if x.get(m) is None:
            s[m] = None
            continue
        M = P['models'][m]
        z = M['b'] + sum(c * (v - mu) / sd for c, v, mu, sd in zip(M['coef'], x[m], M['mu'], M['sd']))
        s[m] = _sig(z)
    return s


def fuse(s, P):
    """Weighted scoring pada ruang log-odds:
       WS = sigmoid(b0 + sum_i w_i * logit(s_i)); metode tidak tersedia -> 0 (netral)."""
    z = P['fusion']['b0']
    for m, w in P['fusion']['w'].items():
        if s.get(m) is not None:
            z += w * _logit(s[m])
    return _sig(z)


def method_breakdown(f, P):
    """Rincian perhitungan skor tiap metode (untuk ditampilkan dan dikutip di BAB IV)."""
    x = method_inputs(f)
    out = {}
    names = {'noise': ['r = ln((n_wajah+0,05)/(n_latar+0,05))', 'r^2', 'ln(n_wajah+0,05)', 'ln(n_latar+0,05)'],
             'cnn': ['logit(s_mentah) = ln(s_mentah/(1-s_mentah))']}
    for m in ('noise', 'cnn'):
        if x.get(m) is None:
            out[m] = None
            continue
        M = P['models'][m]
        rows, z = [], M['b']
        for nm, v, mu, sd, c in zip(names[m], x[m], M['mu'], M['sd'], M['coef']):
            zs = (v - mu) / sd
            rows.append({'fitur': nm, 'nilai': v, 'mu': mu, 'sd': sd, 'terstandar': zs, 'koef': c, 'hasil': c * zs})
            z += c * zs
        out[m] = {'intersep': M['b'], 'fitur': rows, 'z': z, 'skor': _sig(z)}
    return out


def fusion_breakdown(s, P, eps=0.02):
    """Rincian fusi log-odds: kontribusi_i = w_i * logit(s_i); z = b0 + sum kontribusi; WS = sigmoid(z)."""
    b0 = P['fusion']['b0']
    rows, z = [], b0
    for m, w in P['fusion']['w'].items():
        v = s.get(m)
        if v is None:
            rows.append({'metode': m, 'skor': None, 'skor_dibatasi': None, 'logit': None, 'bobot': w,
                         'kontribusi': 0.0, 'tersedia': False})
            continue
        vc = min(max(v, eps), 1 - eps)
        lg = math.log(vc / (1 - vc))
        rows.append({'metode': m, 'skor': v, 'skor_dibatasi': vc, 'logit': lg, 'bobot': w,
                     'kontribusi': w * lg, 'tersedia': True})
        z += w * lg
    return {'b0': b0, 'eps': eps, 'rincian': rows, 'z': z, 'ws': _sig(z), 'T': P['fusion']['T']}


def load_params(path=PARAMS_PATH):
    with open(path) as fh:
        return json.load(fh)


def analyze(file_bytes, filename=None, P=None, keep_maps=False, with_ela=True):
    P = P or load_params()
    f, detail = extract_features(file_bytes, filename, keep_maps, with_ela)
    s = method_scores(f, P)
    if not with_ela:
        s = {m: s[m] for m in METHODS}
    ws = fuse(s, P)
    T = P['fusion']['T']
    th = P.get('thresholds', {})
    return {
        'version': VERSION, 'features': f, 'scores': s,
        'single_decision': {m: (None if v is None else bool(v >= th.get(m, 0.5))) for m, v in s.items()},
        'thresholds': {m: th.get(m, 0.5) for m in s},
        'weighted_score': ws, 'threshold': T, 'is_manipulated': bool(ws >= T),
        'verdict': 'TERINDIKASI MANIPULASI' if ws >= T else 'CITRA TAMPAK ASLI',
        'fusion': fusion_breakdown(s, P),
        'perhitungan_metode': method_breakdown(f, P),
        'detail': detail,
    }
