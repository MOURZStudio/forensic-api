"""
app_tesis.py — API Flask sistem forensik citra TESIS (4 metode + fusi log-odds).
Terpisah dari app_publikasi.py dan app_v2.py (keduanya tidak diubah).

Jalankan lokal : python tesis/app_tesis.py   (port 5002)
Render         : gunicorn --chdir tesis app_tesis:app --bind 0.0.0.0:$PORT --timeout 120 --workers 1
"""
import base64
import os
import sys
import traceback

import cv2
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import forensik_tesis as F  # noqa: E402

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024
CORS(app)
P = F.load_params()


def _b64_heat(arr, cmap=cv2.COLORMAP_JET, max_side=600):
    if arr is None:
        return None
    a = arr.astype(np.float32)
    hi = float(np.percentile(a, 99)) or 1.0
    u8 = np.clip(a / hi * 255, 0, 255).astype(np.uint8)
    s = min(1.0, max_side / max(u8.shape))
    if s < 1:
        u8 = cv2.resize(u8, (int(u8.shape[1] * s), int(u8.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.png', cv2.applyColorMap(u8, cmap))
    return base64.b64encode(buf).decode() if ok else None


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        f = request.files.get('image')
        if f is None:
            return jsonify({'error': 'Tidak ada file gambar (field "image")'}), 400
        b = f.read()
        if not b:
            return jsonify({'error': 'File kosong'}), 400
        r = F.analyze(b, f.filename, P, keep_maps=True)
        maps = r['detail'].pop('_maps', {})
        r['visual'] = {'ela_heatmap': _b64_heat(maps.get('ela')),
                       'noise_heatmap': _b64_heat(maps.get('noise'), cv2.COLORMAP_INFERNO)}
        r['weights'] = P['fusion']['w']
        return jsonify(r)
    except Exception as e:  # pragma: no cover
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'version': F.VERSION, 'weights_logodds': P['fusion']['w'], 'T': P['fusion']['T']})


@app.route('/')
def index():
    return jsonify({'name': 'Sistem Forensik Citra Tesis', 'version': F.VERSION,
                    'methods': ['Metadata (3 status + database kamera)', 'ELA wajah vs latar',
                                'Local Noise Variance (residu Immerkaer) wajah vs latar', 'CNN MobileNetV2 crop wajah'],
                    'endpoint': 'POST /analyze (multipart field "image")',
                    'catatan': P.get('catatan')})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5002, debug=False)
