"""
app_tesis.py — API Flask sistem forensik citra TESIS (3 metode: Metadata, Local Noise Variance,
CNN MobileNetV2 + fusi log-odds). ELA dikeluarkan dan tidak dihitung di API.
Terpisah dari app_publikasi.py dan app_v2.py (keduanya tidak diubah).

Keluaran /analyze memuat semua angka yang ditampilkan di halaman web tesis
(tesis/web/forensik-citra-tesis.html), sehingga setiap angka di tampilan dapat
ditelusuri kembali ke JSON ini (tombol "Unduh JSON" di halaman).

Jalankan lokal : python tesis/app_tesis.py   (port 5002)
Render         : gunicorn --chdir tesis app_tesis:app --bind 0.0.0.0:$PORT --timeout 120 --workers 1
"""
import base64
import ctypes
import gc
import hashlib
import io
import os
import sys
import time
import traceback

import cv2
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import forensik_tesis as F  # noqa: E402

# batasi jumlah arena malloc glibc agar memori tidak membengkak (server Render Free 512 MB)
try:
    ctypes.CDLL('libc.so.6').mallopt(-8, 2)   # M_ARENA_MAX = 2
except Exception:  # pragma: no cover
    pass

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024
CORS(app)
P = F.load_params()
METHOD_NAMES = {'meta': 'Metadata', 'noise': 'Local Noise Variance', 'cnn': 'CNN MobileNetV2'}


def _free_memory():
    """Kembalikan memori bebas ke sistem setelah tiap permintaan (server Render Free 512 MB)."""
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:  # pragma: no cover (bukan Linux/glibc)
        pass


def _b64_png(bgr):
    # nama lama dipertahankan; disimpan sebagai JPEG q=85 agar respons ringan
    ok, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode() if ok else None


def _b64_jpg(pil_img, max_side=600, q=85):
    im = pil_img.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.convert('RGB').save(buf, 'JPEG', quality=q)
    return base64.b64encode(buf.getvalue()).decode()


def _scale(img, max_side):
    s = min(1.0, max_side / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return img


def _noise_heat(arr, max_side=600):
    """Peta residu derau (Immerkaer) di jendela analisis. Skala warna: persentil 99 = putih/kuning."""
    if arr is None:
        return None
    a = _scale(arr.astype(np.float32, copy=False), max_side)   # perkecil dulu (visual saja)
    hi = float(np.percentile(a, 99)) or 1.0
    u8 = np.clip(a / hi * 255, 0, 255).astype(np.uint8)
    return _b64_png(cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO))


def _region_overlay(rgb, face, max_side=600):
    """Jendela analisis 3x wajah: area wajah (hijau) dan area latar (merah) yang dibandingkan.
    Hanya visual: jendela dan mask diperkecil dulu ke maks. 600 px agar hemat memori."""
    if face is None:
        return None
    (Y0, Y1, X0, X1), fm, bm = F._regions(rgb.shape, face['box'])
    s = min(1.0, max_side / max(Y1 - Y0, X1 - X0))
    sz = (max(1, int((X1 - X0) * s)), max(1, int((Y1 - Y0) * s)))
    win = cv2.resize(rgb[Y0:Y1, X0:X1], sz, interpolation=cv2.INTER_AREA).astype(np.float32)
    fm = cv2.resize(fm.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST).astype(bool)
    bm = cv2.resize(bm.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST).astype(bool)
    win[bm] = win[bm] * 0.6 + np.array([220, 40, 40], np.float32) * 0.4
    win[fm] = win[fm] * 0.6 + np.array([30, 200, 60], np.float32) * 0.4
    return _b64_png(cv2.cvtColor(np.clip(win, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


def _face_box_image(rgb, face, max_side=600):
    H, W = rgb.shape[:2]
    s = min(1.0, max_side / max(W, H))
    im = cv2.resize(rgb, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_AREA)
    if face is not None:
        x, y, w, h = [int(round(v * s)) for v in face['box']]
        cv2.rectangle(im, (x, y), (x + w, y + h), (0, 220, 0), max(2, int(3 * s + 1)))
    return _b64_png(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        f = request.files.get('image')
        if f is None:
            return jsonify({'error': 'Tidak ada file gambar (field "image")'}), 400
        b = f.read()
        if not b:
            return jsonify({'error': 'File kosong'}), 400
        t0 = time.time()
        r = F.analyze(b, f.filename, P, keep_maps=True, with_ela=False)
        waktu_ms = (time.time() - t0) * 1000
        maps = r['detail'].pop('_maps', {})
        rgb, face = maps.pop('rgb'), maps.get('face')
        noise_map = maps.pop('noise', None)
        r['visual'] = {
            'citra_kotak_wajah': _face_box_image(rgb, face),
            'area_wajah_latar': _region_overlay(rgb, face),
            'noise_heatmap': _noise_heat(noise_map),
            'cnn_crop': _b64_jpg(maps['cnn_crop'], 224, 92) if maps.get('cnn_crop') is not None else None,
        }
        r['berkas'] = {'nama': f.filename, 'ukuran_byte': len(b), 'sha256': hashlib.sha256(b).hexdigest(),
                       'waktu_proses_ms': round(waktu_ms, 1)}
        r['weights'] = P['fusion']['w']
        r['nama_metode'] = METHOD_NAMES
        r['model_cnn'] = os.path.basename(F.CNN_TFLITE_PATH)
        r['catatan_parameter'] = P.get('catatan')
        del maps, rgb, noise_map
        resp = jsonify(r)
        _free_memory()
        return resp
    except Exception as e:  # pragma: no cover
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health():
    ok = True
    try:
        F._get_cnn()
        F.get_db()
    except Exception:  # pragma: no cover
        ok = False
    return jsonify({'status': 'ok', 'version': F.VERSION, 'cnn_loaded': ok,
                    'model_cnn': os.path.basename(F.CNN_TFLITE_PATH),
                    'weights_logodds': P['fusion']['w'], 'b0': P['fusion']['b0'], 'T': P['fusion']['T']})


@app.route('/')
def index():
    return jsonify({'name': 'Sistem Forensik Citra Tesis', 'version': F.VERSION,
                    'methods': ['Metadata (3 status + database kamera)',
                                'Local Noise Variance (residu Immerkaer) wajah vs latar', 'CNN MobileNetV2 crop wajah'],
                    'endpoint': 'POST /analyze (multipart field "image")',
                    'catatan': P.get('catatan')})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5002)), debug=False)
