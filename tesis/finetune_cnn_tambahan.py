# finetune_cnn_tambahan.py — fine-tune lanjutan CNN tesis (v1 -> v3) dengan foto folder "CNN Train"
# (Real + Real 2: 46 asli screenshot Instagram; Fake Piknova + Fake Piknova 2: 70 face swap Pixnova;
# fake PNG dikompres ulang JPEG q=90 sebelum crop; 5 crop bukan wajah dibuang). Jalur /tmp/cnn = keluaran
# train_cnn_tesis.py prep/train dan prep foto tambahan. Model akhir = epoch ke-3 (ditetapkan sebelum melihat 100 foto uji).
import numpy as np, tensorflow as tf, json
from tensorflow import keras
from tensorflow.keras import layers
tf.random.set_seed(7); np.random.seed(7)
X=np.load('/tmp/cnn/X_train.npy',mmap_mode='r'); y=np.load('/tmp/cnn/y_train.npy')
Xe=np.load('/tmp/cnn/X_extra2.npy'); ye=np.load('/tmp/cnn/y_extra2.npy')
keep=np.ones(len(ye),bool); keep[[22,40,106,112,114]]=False   # crop salah (YuNet mendeteksi objek bukan wajah)
Xe,ye=Xe[keep],ye[keep]
Xv=np.load('/tmp/cnn/X_valid.npy'); yv=np.load('/tmp/cnn/y_valid.npy')
N=len(y); P_EXTRA=0.10
def gen():
    while True:
        if np.random.rand()<P_EXTRA:
            j=np.random.randint(len(ye)); yield Xe[j], ye[j]
        else:
            i=np.random.randint(N); yield X[i], y[i]
def aug(img, lab):
    img=tf.image.random_flip_left_right(img)
    img=tf.image.random_jpeg_quality(img,55,98)
    sz=tf.cast(224.0*tf.random.uniform([],0.55,1.0),tf.int32)
    img=tf.cond(tf.random.uniform([])<0.5, lambda: tf.cast(tf.image.resize(tf.image.resize(img,[sz,sz],antialias=True),[224,224]),tf.uint8), lambda: img)
    img=tf.cast(img,tf.float32)/255.0
    img=tf.image.random_brightness(img,0.08); img=tf.image.random_contrast(img,0.85,1.15)
    return tf.clip_by_value(img,0,1), tf.cast(lab,tf.float32)
ds=tf.data.Dataset.from_generator(gen,output_signature=(tf.TensorSpec((224,224,3),tf.uint8),tf.TensorSpec((),tf.uint8))).map(aug,num_parallel_calls=4).batch(64).prefetch(4)
vds=tf.data.Dataset.from_tensor_slices((Xv,yv)).map(lambda a,b:(tf.cast(a,tf.float32)/255.0,tf.cast(b,tf.float32))).batch(128)
m=keras.models.load_model('/tmp/cnn/best.keras')
base=[l for l in m.layers if isinstance(l,keras.Model)][0]
base.trainable=True
for l in base.layers[:100]: l.trainable=False
for l in base.layers:
    if isinstance(l,layers.BatchNormalization): l.trainable=False
m.compile(keras.optimizers.Adam(5e-5),'binary_crossentropy',metrics=[keras.metrics.AUC(name='auc'),'accuracy'])
ck=keras.callbacks.ModelCheckpoint('/tmp/cnn/best_extra2.keras',monitor='val_auc',mode='max',save_best_only=True)
h=m.fit(ds,steps_per_epoch=N//64,epochs=3,validation_data=vds,callbacks=[ck],verbose=2)
m.save('/tmp/cnn/final_extra2.keras')
p=m.predict(Xe.astype(np.float32)/255.,verbose=0)[:,0]
print('train-extra acc', ((p>=.5)==(ye==1)).mean())
