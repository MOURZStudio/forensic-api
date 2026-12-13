"""Bandingkan ringkasan.json semua varian Noise (eksperimen)."""
import json
import os
H=os.path.dirname(os.path.abspath(__file__))
D={k:os.path.join(H,v) for k,v in {'lama':'4fitur_lama','r':'1fitur_r','abs':'1fitur_abs','2f':'2fitur_r_r2','wajah':'1fitur_derau_wajah'}.items()}
R={k:json.load(open(v+'/ringkasan.json')) for k,v in D.items()}
for sc in 'ABW':
  for k in ['noise','fusi_utama_3','fusi_tanpa_cnn','fusi_tanpa_meta']:
    print(sc,f"{k:16s}",'  '.join(f"{n}:{R[n]['hasil'][sc][k]['akurasi']*100:.0f}%/{R[n]['hasil'][sc][k]['akurasi_mean']*100:.1f}/{R[n]['hasil'][sc][k]['auc']:.3f}" for n in D))
  print(sc,'mcn fusi vs noise', [round(R[n]['hasil'][sc]['noise']['mcnemar_vs_fusi']['p'],4) for n in D], 'vs tanpa_noise',[round(R[n]['hasil'][sc]['fusi_tanpa_noise']['mcnemar_vs_fusi']['p'],3) for n in D], 'ci',[R[n]['hasil'][sc]['fusi_utama_3']['ci95_akurasi'] for n in D])
for n in D: print(n,'piksel noise',R[n]['hasil']['A']['noise']['label_piksel']['akurasi'],round(R[n]['hasil']['A']['noise']['label_piksel']['auc'],3),'bobot',{k:[round(x,2) for x in v] for k,v in R[n]['bobot_fold'].items()})
