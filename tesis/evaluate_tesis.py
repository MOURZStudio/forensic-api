"""
evaluate_tesis.py — evaluasi sistem forensik tesis pada data uji berlabel.

Desain (mencegah "menyetel bobot pada data uji"):
  * Fitur tiap metode dirancang dari prinsip forensik (bukan dari data).
  * Parameter yang dipelajari (referensi rasio citra asli, kalibrasi Platt, bobot fusi)
    SELALU dilatih pada fold latih dan diuji pada fold uji (validasi silang
    stratified-group 5-fold, diulang 50x). Kelompok = foto sumber yang sama
    (Citra Asli i, versi WhatsApp-nya, versi edit metadata-nya, dan face swap yang
    latarnya berasal dari foto itu) tidak pernah terpisah antara latih dan uji.
  * Ambang keputusan tetap T = 0,50 (skor sudah terkalibrasi), tidak dicari dari data.

Struktur folder sampel (nama folder sama dengan "Analisa Foto Sample"):
  Original Camera/ (asli)  Send By WA/ (asli)  Edit Metadata/ (manipulasi)
  Swap Face/ (manipulasi)  Kaggle/Real/ (asli)  Kaggle/Fake/ (manipulasi)

Pemakaian:
  python tesis/evaluate_tesis.py "/path/Analisa Foto Sample" tesis/hasil
"""
import csv
import io
import json
import math
import os
import sys
from math import comb

import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import forensik_tesis as F  # noqa: E402

GROUPS = [
    ('Original Camera', 'G1', 'Asli kamera ponsel', 0),
    ('Send By WA', 'G2', 'Asli via WhatsApp', 0),
    ('Edit Metadata', 'G3', 'Edit metadata (piksel asli)', 1),
    ('Swap Face', 'G4', 'Face swap', 1),
    ('Kaggle/Real', 'G5', 'Kaggle real', 0),
    ('Kaggle/Fake', 'G6', 'Kaggle fake (StyleGAN)', 1),
]
ALL_METHODS = ['meta', 'ela', 'noise', 'cnn']   # ELA tetap dihitung hanya untuk ablasi (dikeluarkan dari sistem)
METHODS = ['meta', 'noise', 'cnn']             # sistem utama tesis
MNAME = {'meta': 'Metadata', 'ela': 'ELA', 'noise': 'Local Noise Variance', 'cnn': 'CNN MobileNetV2',
         'fusi_utama_3': 'Fusi 3 metode (Meta+Noise+CNN)', 'fusi_dengan_ela_4': 'Fusi 4 metode (+ELA, lama)',
         'fusi_tanpa_noise': 'Fusi Metadata+CNN', 'fusi_tanpa_cnn': 'Fusi Metadata+Noise', 'fusi_tanpa_meta': 'Fusi Noise+CNN (piksel)',
         'linear_3': 'Rata-rata berbobot linear (3)', 'max_3': 'Aturan maksimum (3)'}
N_SPLITS, N_REPEATS, T = 5, 50, 0.5
WA_LONG, WA_Q = 1600, 92     # pipeline WhatsApp hasil pengamatan: sisi panjang 1600 px, tabel kuantisasi IJG q=92


# ----------------------------------------------------------------------------- data
def list_dataset(root):
    items = []
    for folder, g, name, lab in GROUPS:
        d = os.path.join(root, folder)
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                items.append(dict(path=os.path.join(d, fn), file=fn, group=g, label=lab))
    return items


def thumb(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert('L').resize((48, 64), Image.BILINEAR)
    a = np.asarray(im, np.float32).ravel()
    return (a - a.mean()) / (a.std() + 1e-6)


def assign_sources(items):
    """Pemetaan pasangan berbasis isi gambar (bukan nomor file).
    G3 = G1 dengan nomor sama (piksel identik, diverifikasi); G2 & G4 dicocokkan ke G1
    dengan korelasi thumbnail grayscale. Kaggle: tiap citra kelompok sendiri."""
    g1 = [it for it in items if it['group'] == 'G1']
    t1 = np.stack([thumb(it['path']) for it in g1])
    for it in items:
        if it['group'] == 'G1':
            it['source'] = it['file']
        elif it['group'] == 'G3':
            it['source'] = it['file'].replace('edited_', '')
        elif it['group'] in ('G2', 'G4'):
            c = t1 @ thumb(it['path']) / t1.shape[1]
            j = int(np.argmax(c))
            it['source'] = g1[j]['file']
            it['source_corr'] = float(c[j])
        else:
            it['source'] = it['group'] + ':' + it['file']
    return items


def wa_simulate(file_bytes):
    """Simulasi kirim WhatsApp: koreksi orientasi, sisi panjang 1600 px, JPEG q=92, EXIF terhapus."""
    _, img = F.load_oriented(file_bytes)
    img.thumbnail((WA_LONG, WA_LONG), Image.LANCZOS)
    b = io.BytesIO(); img.save(b, 'JPEG', quality=WA_Q)
    return b.getvalue()


def jpeg_resave(file_bytes, q=92):
    """Skenario penyerang: face swap disimpan ulang sebagai JPEG asli (bukan PNG)."""
    _, img = F.load_oriented(file_bytes)
    b = io.BytesIO(); img.save(b, 'JPEG', quality=q)
    return b.getvalue()


# ----------------------------------------------------------------------------- metrik
def metrics(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, bool)
    tp = int((y & p).sum()); tn = int((~y & ~p).sum()); fp = int((~y & p).sum()); fn = int((y & ~p).sum())
    n = len(y); acc = (tp + tn) / n
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return dict(TP=tp, TN=tn, FP=fp, FN=fn, akurasi=acc, presisi=pr, recall=rc, f1=f1,
                error=(fp + fn) / n)


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def mcnemar(y, a, b):
    y = np.asarray(y, bool); a = np.asarray(a, bool); b = np.asarray(b, bool)
    n01 = int(((a == y) & (b != y)).sum())   # a benar, b salah
    n10 = int(((a != y) & (b == y)).sum())   # a salah, b benar
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    return n01, n10, min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def bootstrap_ci(y, p, fn, B=2000, seed=0):
    rng = np.random.default_rng(seed); y = np.asarray(y); p = np.asarray(p); v = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y)); v.append(fn(y[i], p[i]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


# ----------------------------------------------------------------------------- pelatihan per fold
def variant(r, key):
    """Gabungkan fitur versi termodifikasi (wa / jpeg) dengan identitas citra."""
    rr = dict(r); rr.update(r[key]); return rr


def wa_label(r):
    """Label setelah simulasi WhatsApp: G3 (edit metadata, piksel asli) kehilangan seluruh
    metadata sehingga menjadi foto asli tanpa EXIF -> 0. Kelompok lain labelnya tetap."""
    return 0 if r['group'] == 'G3' else r['label']


def fit_methods(rows):
    """Latih model per metode piksel (ELA, noise, CNN) dengan label PIKSEL:
    G3 dikeluarkan (pikselnya identik dengan G1). Augmentasi: versi simulasi WhatsApp."""
    P = {'models': {}}
    tr = [(r, r['label']) for r in rows if r['group'] != 'G3']
    tr += [(variant(r, 'wa'), r['label']) for r in rows if r['group'] != 'G3' and 'wa' in r]
    for m in ('ela', 'noise', 'cnn'):
        X = np.array([F.method_inputs(r)[m] for r, _ in tr], float)
        Y = np.array([l for _, l in tr])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        lr = LogisticRegression(C=1.0, max_iter=1000).fit((X - mu) / sd, Y)
        P['models'][m] = {'mu': mu.tolist(), 'sd': sd.tolist(), 'coef': lr.coef_[0].tolist(), 'b': float(lr.intercept_[0])}
    return P


def fusion_set(rows):
    """Data latih fusi: citra asli + versi WhatsApp + face swap yang disimpan ulang JPEG.
    Tujuannya agar bobot fusi tidak bergantung pada satu jejak yang mudah dihapus
    (pelajaran publikasi: fusi bergantung pada satu metode)."""
    out = [(r, r['label']) for r in rows]
    out += [(variant(r, 'wa'), wa_label(r)) for r in rows if 'wa' in r]
    out += [(variant(r, 'jpeg'), 1) for r in rows if 'jpeg' in r]
    return out


def fit_fusion(P, rows, use=METHODS):
    data = fusion_set(rows)
    S = [F.method_scores(r, P) for r, _ in data]
    y = np.array([l for _, l in data])
    Z = np.array([[F._logit(s[m]) if s[m] is not None else 0.0 for m in use] for s in S])
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Z, y)
    fus = {'w': {m: float(w) for m, w in zip(use, lr.coef_[0])}, 'b0': float(lr.intercept_[0]), 'T': T}
    # pembanding: rata-rata berbobot linear (bobot = koefisien LR non-negatif, dinormalisasi)
    Zl = np.array([[s[m] if s[m] is not None else 0.0 for m in use] for s in S])
    w = np.clip(LogisticRegression(C=1.0, max_iter=1000).fit(Zl, y).coef_[0], 0, None)
    w = w / w.sum() if w.sum() > 0 else np.ones(len(use)) / len(use)
    return fus, {m: float(x) for m, x in zip(use, w)}


def fit_params(rows, use=METHODS):
    P = fit_methods(rows)
    P['fusion'], P['linear'] = fit_fusion(P, rows, use)
    return P


def predict(r, P, use=METHODS, s=None):
    s = s or F.method_scores(r, P)
    sub = {m: s[m] for m in use}
    ws = F.fuse(sub, P)
    num = sum(P['linear'][m] * sub[m] for m in use if sub[m] is not None)
    den = sum(P['linear'][m] for m in use if sub[m] is not None)
    lin = num / den if den > 0 else 0.0
    mx = max(v for v in sub.values() if v is not None)
    return s, ws, lin, mx


# ----------------------------------------------------------------------------- utama
def main(root, out):
    os.makedirs(out, exist_ok=True)
    items = assign_sources(list_dataset(root))
    cache = os.path.join(out, 'fitur_per_citra.json')
    if os.path.exists(cache):
        rows = json.load(open(cache))
    else:
        rows = []
        for it in items:
            b = open(it['path'], 'rb').read()
            f, d = F.extract_features(b, it['file'])
            r = dict(it); r.update(f)
            # skenario ketahanan untuk face swap & semua citra: simulasi WhatsApp
            fw, _ = F.extract_features(wa_simulate(b), 'wa.jpg')
            r['wa'] = fw
            if it['group'] == 'G4':
                fj, _ = F.extract_features(jpeg_resave(b), 'resave.jpg')
                r['jpeg'] = fj
            rows.append(r)
            print(it['group'], it['file'], it.get('source'), {k: (round(v, 3) if isinstance(v, float) else v)
                                                       for k, v in f.items()}, flush=True)
        json.dump(rows, open(cache, 'w'), indent=1, default=float)

    y = np.array([r['label'] for r in rows]); groups = np.array([r['source'] for r in rows])
    strat = np.array([r['group'] for r in rows])
    n = len(rows)
    configs = {'utama_3': METHODS, 'dengan_ela_4': ALL_METHODS, 'tanpa_noise': ['meta', 'cnn'],
               'tanpa_cnn': ['meta', 'noise'], 'tanpa_meta': ['noise', 'cnn']}
    keys = ALL_METHODS + ['fusi_' + c for c in configs] + ['linear_3', 'max_3']
    # Skenario A: data apa adanya. Skenario B: face swap disimpan ulang sebagai JPEG (jejak PNG hilang).
    # Skenario W: semua citra melalui simulasi WhatsApp (label G3 -> asli).
    SCEN = {'A': lambda r: r, 'B': lambda r: variant(r, 'jpeg') if 'jpeg' in r else r, 'W': lambda r: variant(r, 'wa')}
    YS = {'A': y, 'B': y, 'W': np.array([wa_label(r) for r in rows])}
    votes = {sc: {k: np.zeros((N_REPEATS, n)) for k in keys} for sc in SCEN}
    probs = {sc: {k: np.zeros((N_REPEATS, n)) for k in keys} for sc in SCEN}
    weights = []

    def score_all(r, Ps):
        out = {}
        s, ws, lin, mx = predict(r, Ps['utama_3'])
        for m in ALL_METHODS:
            out[m] = s[m]
        for c, use in configs.items():
            out['fusi_' + c] = predict(r, Ps[c], use, s)[1]
        out['linear_3'], out['max_3'] = lin, mx
        return out

    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=rep)
        for tr, te in cv.split(np.zeros(n), strat, groups):
            train = [rows[i] for i in tr]
            Pm = fit_methods(train)
            Ps = {}
            for c, use in configs.items():
                Pc = dict(Pm); Pc['fusion'], Pc['linear'] = fit_fusion(Pm, train, use); Ps[c] = Pc
            weights.append(Ps['utama_3']['fusion']['w'] | {'b0': Ps['utama_3']['fusion']['b0']})
            for i in te:
                for sc, fn in SCEN.items():
                    sc_out = score_all(fn(rows[i]), Ps)
                    for k, v in sc_out.items():
                        probs[sc][k][rep, i] = np.nan if v is None else v
                        votes[sc][k][rep, i] = 0 if v is None else v >= T   # metadata hilang -> tidak ada bukti

    hdr = [g for _, g, _, _ in GROUPS]
    lines = ['# Hasil Evaluasi Sistem Forensik Tesis (%s)\n' % F.VERSION,
             'Validasi silang stratified-group %d-fold diulang %d kali (kelompok = foto sumber). '
             'Ambang T = %.2f tetap (tidak dicari dari data). Prediksi akhir per citra = suara mayoritas dari %d ulangan; '
             'kolom "rerata ± sd" = rerata akurasi per ulangan. Semua angka berasal dari fold uji (out-of-fold).\n'
             % (N_SPLITS, N_REPEATS, T, N_REPEATS)]
    TITLE = {'A': 'Skenario A — data sampel apa adanya',
             'B': 'Skenario B — face swap disimpan ulang sebagai JPEG q=92 (jejak PNG dihapus penyerang)',
             'W': 'Skenario W — seluruh citra melalui simulasi WhatsApp (1600 px, JPEG q=92, EXIF terhapus; G3 menjadi asli)'}
    res = {}
    for sc in SCEN:
        yy = YS[sc]; res[sc] = {}
        lines.append('\n## %s\n' % TITLE[sc])
        lines.append('| Skenario | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | Akurasi rerata ± sd | AUC |')
        lines.append('|---|---|---|---|---|---|---|---|---|---|---|')
        for k in keys:
            maj = votes[sc][k].mean(0) >= 0.5
            m = metrics(yy, maj); per = [metrics(yy, votes[sc][k][r] > 0)['akurasi'] for r in range(N_REPEATS)]
            with np.errstate(all='ignore'):
                pm = np.nanmean(probs[sc][k], 0)
            a = auc(yy, np.nan_to_num(pm, nan=0.0))
            res[sc][k] = dict(m, akurasi_mean=float(np.mean(per)), akurasi_sd=float(np.std(per)), auc=a,
                              pred=maj.tolist(), prob=[None if math.isnan(v) else float(v) for v in pm])
            lines.append('| %s | %d | %d | %d | %d | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.1f ± %.1f%% | %.3f |' % (
                MNAME.get(k, k), m['TP'], m['TN'], m['FP'], m['FN'], 100 * m['akurasi'], 100 * m['presisi'],
                100 * m['recall'], 100 * m['f1'], 100 * np.mean(per), 100 * np.std(per), a))
        lines.append('\nBenar per kelompok (prediksi mayoritas):\n')
        lines.append('| Metode | ' + ' | '.join('%s %s' % (g, nm) for _, g, nm, _ in GROUPS) + ' |')
        lines.append('|---' * (len(hdr) + 1) + '|')
        for k in ALL_METHODS + ['fusi_utama_3', 'fusi_dengan_ela_4', 'fusi_tanpa_noise', 'fusi_tanpa_cnn']:
            maj = np.array(res[sc][k]['pred'])
            cells = ['%d/%d' % (int((maj[strat == g] == yy[strat == g].astype(bool)).sum()), int((strat == g).sum()))
                     for g in hdr]
            lines.append('| %s | %s |' % (MNAME.get(k, k), ' | '.join(cells)))
        lines.append('\nUji McNemar eksak (fusi 3 metode vs pembanding):\n')
        lines.append('| Pembanding | fusi-3 benar & pembanding salah | fusi-3 salah & pembanding benar | p |')
        lines.append('|---|---|---|---|')
        fz = np.array(res[sc]['fusi_utama_3']['pred'])
        for k in ALL_METHODS + ['fusi_dengan_ela_4', 'fusi_tanpa_noise', 'fusi_tanpa_cnn', 'fusi_tanpa_meta']:
            a_, b_, p_ = mcnemar(yy, fz, np.array(res[sc][k]['pred']))
            res[sc][k]['mcnemar_vs_fusi'] = dict(fusi_benar=a_, fusi_salah=b_, p=p_)
            lines.append('| %s | %d | %d | %.4g |' % (MNAME.get(k, k), a_, b_, p_))
        lo, hi = bootstrap_ci(yy, fz, lambda u, v: (u == v).mean())
        res[sc]['fusi_utama_3']['ci95_akurasi'] = [lo, hi]
        lines.append('\nIK 95%% bootstrap akurasi fusi 3 metode: %.1f%%–%.1f%%' % (100 * lo, 100 * hi))

    # metode piksel dinilai dengan label piksel (G3 dikeluarkan karena pikselnya asli)
    keep = strat != 'G3'
    lines.append('\n## Metode piksel dinilai dengan label piksel (Skenario A tanpa G3, n = %d)\n' % int(keep.sum()))
    lines.append('G3 hanya diubah metadatanya; pikselnya identik dengan G1, sehingga ELA/noise/CNN memang tidak '
                 'mungkin mendeteksinya.\n')
    lines.append('| Metode | TP | TN | FP | FN | Akurasi | Presisi | Recall | F1 | AUC |')
    lines.append('|---|---|---|---|---|---|---|---|---|---|')
    for k in ['ela', 'noise', 'cnn', 'fusi_tanpa_meta']:
        maj = np.array(res['A'][k]['pred'])[keep]; m = metrics(y[keep], maj)
        a = auc(y[keep], np.nan_to_num(np.array(res['A'][k]['prob'], dtype=float)[keep], nan=0.0))
        res['A'][k]['label_piksel'] = dict(m, auc=a)
        lines.append('| %s | %d | %d | %d | %d | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.3f |' % (
            MNAME.get(k, k), m['TP'], m['TN'], m['FP'], m['FN'], 100 * m['akurasi'], 100 * m['presisi'],
            100 * m['recall'], 100 * m['f1'], a))

    W = {k: (float(np.mean([w[k] for w in weights])), float(np.std([w[k] for w in weights]))) for k in weights[0]}
    lines.append('\n## Bobot fusi (log-odds) rerata ± sd dari %d fold\n' % len(weights))
    for k, (mu, sd) in W.items():
        lines.append('* %s: %.3f ± %.3f' % (MNAME.get(k, k), mu, sd))
    open(os.path.join(out, 'ringkasan.md'), 'w').write('\n'.join(lines) + '\n')
    json.dump({'hasil': {sc: {k: {kk: vv for kk, vv in v.items() if kk not in ('pred', 'prob')} for k, v in R.items()}
                         for sc, R in res.items()},
               'bobot_fold': W}, open(os.path.join(out, 'ringkasan.json'), 'w'), indent=1)

    with open(os.path.join(out, 'hasil_per_citra.csv'), 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['file', 'kelompok', 'label', 'sumber', 'meta_status', 'ela_ratio', 'noise_ratio', 'cnn_raw']
                    + ['p_' + k for k in keys] + ['pred_' + k for k in keys])
        for i, r in enumerate(rows):
            wr.writerow([r['file'], r['group'], r['label'], r['source'], r['meta_status'],
                         r['ela_ratio'], r['noise_ratio'], r['cnn_raw']]
                        + [res['A'][k]['prob'][i] for k in keys] + [int(res['A'][k]['pred'][i]) for k in keys])

    # parameter final untuk API: dilatih pada SELURUH data (bukan untuk pelaporan)
    Pfinal = fit_params(rows)
    Pfinal['catatan'] = ('Dilatih pada seluruh %d citra sampel untuk API. Angka evaluasi tesis HARUS diambil dari '
                         'ringkasan.md (validasi silang), bukan dari parameter ini.' % n)
    Pfinal['thresholds'] = {m: T for m in METHODS}
    json.dump(Pfinal, open(F.PARAMS_PATH, 'w'), indent=1)
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), 'hasil'))
