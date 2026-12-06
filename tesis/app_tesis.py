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

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024
CORS(app)
P = F.load_params()
METHOD_NAMES = {'meta': 'Metadata', 'noise': 'Local Noise Variance', 'cnn': 'CNN MobileNetV2'}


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
    a = arr.astype(np.float32)
    hi = float(np.percentile(a, 99)) or 1.0
    u8 = np.clip(a / hi * 255, 0, 255).astype(np.uint8)
    return _b64_png(cv2.applyColorMap(_scale(u8, max_side), cv2.COLORMAP_INFERNO))


def _region_overlay(img, face, max_side=600):
    """Jendela analisis 3x wajah: area wajah (hijau) dan area latar (merah) yang dibandingkan."""
    if face is None:
        return None
    rgb = np.asarray(img)
    (Y0, Y1, X0, X1), fm, bm = F._regions(rgb.shape, face['box'])
    win = rgb[Y0:Y1, X0:X1].astype(np.float32)
    over = win.copy()
    over[bm] = over[bm] * 0.6 + np.array([220, 40, 40]) * 0.4
    over[fm] = over[fm] * 0.6 + np.array([30, 200, 60]) * 0.4
    bgr = cv2.cvtColor(np.clip(over, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    return _b64_png(_scale(bgr, max_side))


def _face_box_image(img, face, max_side=600):
    im = np.asarray(img).copy()
    s = min(1.0, max_side / max(im.shape[:2]))
    im = _scale(im, max_side)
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
        img, face = maps.get('img'), maps.get('face')
        r['visual'] = {
            'citra_kotak_wajah': _face_box_image(img, face),
            'area_wajah_latar': _region_overlay(img, face),
            'noise_heatmap': _noise_heat(maps.get('noise')),
            'cnn_crop': _b64_jpg(maps['cnn_crop'], 224, 92) if maps.get('cnn_crop') is not None else None,
        }
        r['berkas'] = {'nama': f.filename, 'ukuran_byte': len(b), 'sha256': hashlib.sha256(b).hexdigest(),
                       'waktu_proses_ms': round(waktu_ms, 1)}
        r['weights'] = P['fusion']['w']
        r['nama_metode'] = METHOD_NAMES
        r['model_cnn'] = os.path.basename(F.CNN_TFLITE_PATH)
        r['catatan_parameter'] = P.get('catatan')
        return jsonify(r)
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
