"""
train_cnn_tesis.py — pelatihan ulang CNN MobileNetV2 untuk tesis.

Data latih (milik peneliti, tidak di-commit):
  * "Deepfake and real images" (Kaggle, manjilkarki) — wajah in-the-wild 256 px; citra Fake berupa
    manipulasi/penukaran wajah yang di-blend ke foto asli (turunan OpenForensics, Le dkk., 2021).
    Subset acak (seed 42): latih 9.000+9.000, validasi 1.500+1.500, uji 1.000+1.000.
  * "140k Real and Fake Faces" (Kaggle) — wajah StyleGAN; subset 8020 yang dipakai model publikasi:
    latih 4.000+4.000, validasi 500+500, uji 500+500.
  * 100 foto uji tesis (Analisa Foto Sample) TIDAK dipakai untuk pelatihan maupun pemilihan model.
Praproses = sama dengan inferensi: YuNet, crop persegi 2x kotak wajah, 224x224, masukan /255.
Augmentasi: flip, kompresi JPEG acak q 55-98, downscale-upscale acak (0,55-1,0), kecerahan/kontras.
Arsitektur: MobileNetV2 ImageNet (Sandler dkk., 2018) + GAP + Dropout + Dense128 + Dense1 sigmoid (p_asli).
Tahap 1: head saja (2 epoch, Adam 1e-3). Tahap 2: fine-tune blok akhir (layer >= 100), Adam 1e-4,
early stopping pada AUC validasi (maks 5 epoch). BatchNorm dibekukan.

Langkah:
  1. prep: python tesis/train_cnn_tesis.py prep <folder_openforensics> <folder_140k_8020> <out_dir>
  2. latih: python tesis/train_cnn_tesis.py train <out_dir>
  3. ekspor: python tesis/train_cnn_tesis.py export <out_dir>  -> tesis/model/cnn_mobilenetv2_tesis.tflite
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
YUNET = os.path.join(os.path.dirname(HERE), 'face_detection_yunet_2023mar.onnx')
# 20 citra Kaggle yang termasuk 100 foto uji tesis -> wajib dikeluarkan dari data latih
EXCLUDE = {'00138.jpg', '00148.jpg', '00149.jpg', '00153.jpg', '00154.jpg', '00183.jpg', '00186.jpg', '00187.jpg',
           '00207.jpg', '00224.jpg', '0C3QZTDKWU.jpg', '0CBHLGAMTY.jpg', '0CD0KC6VON.jpg', '0CFUGK3CWS.jpg',
           '0CKLY2MZDK.jpg', '0CNT5RJYX9.jpg', '0CRWKIPBCX.jpg', '0CSC8SIMA9.jpg', '0CWK7BXJJE.jpg', '0D2PDYHR60.jpg'}
_det = None


def _crop(path):
    import cv2
    from PIL import Image
    global _det
    if _det is None:
        _det = cv2.FaceDetectorYN.create(YUNET, '', (320, 320), 0.6)
    img = Image.open(path).convert('RGB'); W, H = img.size
    _det.setInputSize((W, H))
    _, f = _det.detect(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
    ok = 0
    if f is not None and len(f):
        b = max(f, key=lambda x: x[2] * x[3]); x, y, w, h = [float(v) for v in b[:4]]
        side = min(max(w, h) * 2.0, W, H); cx, cy = x + w / 2, y + h / 2
        l = int(round(min(max(cx - side / 2, 0), W - side))); t = int(round(min(max(cy - side / 2, 0), H - side)))
        img = img.crop((l, t, l + int(side), t + int(side))); ok = 1
    return np.asarray(img.resize((224, 224), Image.BILINEAR), np.uint8), ok


def prep(of_root, k140_root, out, seed=42):
    """of_root: folder Train/Validation/Test x Real/Fake; k140_root: folder 8020/{train,valid,test}/{real,fake}."""
    import random
    from multiprocessing import Pool
    random.seed(seed)
    plan = {('Train', 'train'): 9000, ('Validation', 'valid'): 1500, ('Test', 'test'): 1000}
    sets = {}
    for (d, sp), n in plan.items():
        for c in ('Real', 'Fake'):
            fs = sorted(f for f in os.listdir(os.path.join(of_root, d, c)) if f.endswith('.jpg'))
            for f in random.sample(fs, n):
                sets.setdefault(sp, []).append((os.path.join(of_root, d, c, f), int(c == 'Real'), 'of'))
    for sp in ('train', 'valid', 'test'):
        for c in ('real', 'fake'):
            for p in sorted(glob.glob(os.path.join(k140_root, sp, c, '*.jpg'))):
                if os.path.basename(p) not in EXCLUDE:
                    sets.setdefault(sp, []).append((p, int(c == 'real'), 'k140'))
    os.makedirs(out, exist_ok=True)
    with Pool(4) as pool:
        for sp, items in sets.items():
            items.sort()
            res = pool.map(_crop, [i[0] for i in items], chunksize=64)
            np.save(os.path.join(out, 'X_%s.npy' % sp), np.stack([r[0] for r in res]))
            np.save(os.path.join(out, 'y_%s.npy' % sp), np.array([i[1] for i in items], np.uint8))
            np.save(os.path.join(out, 'src_%s.npy' % sp), np.array([i[2] for i in items]))
            print(sp, len(items), 'wajah terdeteksi %.3f' % np.mean([r[1] for r in res]), flush=True)


def train(out, epochs_head=2, epochs_ft=5, bs=64):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    tf.random.set_seed(42); np.random.seed(42)
    X = np.load(os.path.join(out, 'X_train.npy'), mmap_mode='r'); y = np.load(os.path.join(out, 'y_train.npy'))
    Xv = np.load(os.path.join(out, 'X_valid.npy')); yv = np.load(os.path.join(out, 'y_valid.npy'))
    N = len(y)

    def gen():
        while True:
            for i in np.random.permutation(N):
                yield X[i], y[i]

    def aug(img, lab):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_jpeg_quality(img, 55, 98)
        sz = tf.cast(224.0 * tf.random.uniform([], 0.55, 1.0), tf.int32)
        img = tf.cond(tf.random.uniform([]) < 0.5,
                      lambda: tf.cast(tf.image.resize(tf.image.resize(img, [sz, sz], antialias=True), [224, 224]), tf.uint8),
                      lambda: img)
        img = tf.cast(img, tf.float32) / 255.0
        img = tf.image.random_brightness(img, 0.08); img = tf.image.random_contrast(img, 0.85, 1.15)
        return tf.clip_by_value(img, 0, 1), tf.cast(lab, tf.float32)

    ds = tf.data.Dataset.from_generator(gen, output_signature=(tf.TensorSpec((224, 224, 3), tf.uint8),
                                                               tf.TensorSpec((), tf.uint8)))
    ds = ds.map(aug, num_parallel_calls=4).batch(bs).prefetch(4)
    vds = tf.data.Dataset.from_tensor_slices((Xv, yv)).map(
        lambda a, b: (tf.cast(a, tf.float32) / 255.0, tf.cast(b, tf.float32))).batch(128)
    base = keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
    inp = keras.Input((224, 224, 3))
    x = layers.Rescaling(2.0, offset=-1.0)(inp)
    x = base(x, training=False); x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x); x = layers.Dense(128, activation='relu')(x); x = layers.Dropout(0.3)(x)
    m = keras.Model(inp, layers.Dense(1, activation='sigmoid', name='p_real')(x))
    base.trainable = False
    m.compile(keras.optimizers.Adam(1e-3), 'binary_crossentropy', metrics=[keras.metrics.AUC(name='auc'), 'accuracy'])
    h1 = m.fit(ds, steps_per_epoch=N // bs, epochs=epochs_head, validation_data=vds, verbose=2)
    base.trainable = True
    for l in base.layers[:100]:
        l.trainable = False
    for l in base.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False
    m.compile(keras.optimizers.Adam(1e-4), 'binary_crossentropy', metrics=[keras.metrics.AUC(name='auc'), 'accuracy'])
    cb = [keras.callbacks.ModelCheckpoint(os.path.join(out, 'best.keras'), monitor='val_auc', mode='max', save_best_only=True),
          keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=2, restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(monitor='val_auc', mode='max', factor=0.3, patience=1)]
    h2 = m.fit(ds, steps_per_epoch=N // bs, epochs=epochs_ft, validation_data=vds, callbacks=cb, verbose=2)
    m.save(os.path.join(out, 'final.keras'))
    json.dump({'head': h1.history, 'ft': h2.history}, open(os.path.join(out, 'history.json'), 'w'), default=float)


def export(out):
    import tensorflow as tf
    m = tf.keras.models.load_model(os.path.join(out, 'best.keras'))
    tfl = tf.lite.TFLiteConverter.from_keras_model(m).convert()   # float32, tanpa kuantisasi
    os.makedirs(os.path.join(HERE, 'model'), exist_ok=True)
    open(os.path.join(HERE, 'model', 'cnn_mobilenetv2_tesis.tflite'), 'wb').write(tfl)
    # evaluasi pada split uji dataset latih (bukan 100 foto tesis)
    X = np.load(os.path.join(out, 'X_test.npy')); y = np.load(os.path.join(out, 'y_test.npy'))
    src = np.load(os.path.join(out, 'src_test.npy'))
    p = m.predict(X.astype(np.float32) / 255.0, batch_size=128, verbose=0)[:, 0]
    rep = {}
    for s in ('of', 'k140', 'semua'):
        k = np.ones(len(y), bool) if s == 'semua' else src == s
        pos, neg = p[k][y[k] == 0], p[k][y[k] == 1]   # positif = palsu (p_real kecil)
        auc = float(((neg[:, None] > pos[None]).sum() + 0.5 * (neg[:, None] == pos[None]).sum()) / (len(pos) * len(neg)))
        rep[s] = {'n': int(k.sum()), 'akurasi': float(((p[k] >= 0.5) == (y[k] == 1)).mean()), 'auc': auc}
    json.dump(rep, open(os.path.join(HERE, 'model', 'uji_dataset_latih.json'), 'w'), indent=1)
    print(rep)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'prep':
        prep(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == 'train':
        train(sys.argv[2])
    elif cmd == 'export':
        export(sys.argv[2])
