"""Jalankan evaluate_tesis.py hanya dari fitur_per_citra.json (tanpa folder foto).
Pemakaian: TESIS_NOISE_MODE=1fitur python tesis/eksperimen_noise_1fitur/jalankan_dari_cache.py <folder_keluaran>
(salin dulu tesis/hasil/fitur_per_citra.json ke folder keluaran). Catatan: evaluate_tesis.py juga menulis
tesis/params_tesis.json; kembalikan dengan `git checkout tesis/params_tesis.json` setelahnya."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import evaluate_tesis as E
E.list_dataset = lambda root: []
E.assign_sources = lambda items: items
E.main('unused', sys.argv[1])
