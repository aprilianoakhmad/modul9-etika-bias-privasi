# audit_etika.py — Modul 9: Etika, Bias, Privasi (Percobaan 1–5)
# Memakai dataset_mahasiswa.csv dari Modul 8.
import hashlib
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score

# ===== Percobaan 1 – Melatih model dan mengaudit kinerja per kelompok (P12) =====
df = pd.read_csv('dataset_mahasiswa.csv')
FITUR_AKADEMIK = ['ipk', 'kehadiran', 'sks_tidak_lulus', 'jam_belajar', 'jam_kerja']
train, test = train_test_split(df, test_size=0.3, stratify=df['drop_out'],
                               random_state=7)

def latih(fitur):
    m = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced'))
    m.fit(train[fitur], train['drop_out'])
    return m

model_a = latih(FITUR_AKADEMIK)
test = test.copy()
test['pred_a'] = model_a.predict(test[FITUR_AKADEMIK])

def metrik_kelompok(data, kolom_pred):
    baris = []
    for nama, g in data.groupby('daerah_3t'):
        y, p = g['drop_out'], g[kolom_pred]
        tp = ((y == 1) & (p == 1)).sum(); fn = ((y == 1) & (p == 0)).sum()
        fp = ((y == 0) & (p == 1)).sum(); tn = ((y == 0) & (p == 0)).sum()
        baris.append({
            'kelompok': '3T' if nama == 1 else 'Non-3T',
            'n': len(g),
            'DO_aktual': int(y.sum()),
            'base_rate_DO': round(y.mean(), 3),
            'selection_rate': round(p.mean(), 3),      # P(prediksi DO)
            'recall_TPR': round(tp / (tp + fn), 3),
            'FPR': round(fp / (fp + tn), 3),
            'precision': round(tp / (tp + fp), 3),
            'TP': int(tp), 'FN': int(fn), 'FP': int(fp), 'TN': int(tn),
        })
    return pd.DataFrame(baris).set_index('kelompok')

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', None)
print('=== PERCOBAAN 1 ===')
print(f'Data latih: {len(train)} | data uji: {len(test)} '
      f'(3T: {test.daerah_3t.sum()}, non-3T: {(test.daerah_3t == 0).sum()})')
audit_a = metrik_kelompok(test, 'pred_a')
print('Model A (fitur akademik saja):\n', audit_a)

# ===== Percobaan 2 – Menghitung metrik fairness (P12) =====
def fairness(audit):
    dpd = audit.loc['3T', 'selection_rate'] - audit.loc['Non-3T', 'selection_rate']
    dir_ = audit.loc['3T', 'selection_rate'] / audit.loc['Non-3T', 'selection_rate']
    eod = audit.loc['3T', 'recall_TPR'] - audit.loc['Non-3T', 'recall_TPR']
    fpr_d = audit.loc['3T', 'FPR'] - audit.loc['Non-3T', 'FPR']
    print(f' Demographic parity difference : {dpd:+.3f}')
    print(f' Disparate impact ratio        : {dir_:.2f} (aturan 80%: 0,8–1,25)')
    print(f' Equal opportunity difference  : {eod:+.3f}')
    print(f' FPR difference                : {fpr_d:+.3f}')

print('\n=== PERCOBAAN 2 ===')
print('Fairness model A:'); fairness(audit_a)

# ===== Percobaan 3 – Masalah proxy: menambahkan jarak_km (P12) =====
print('\n=== PERCOBAAN 3 ===')
korelasi = df['jarak_km'].corr(df['daerah_3t']).round(2)
print('Korelasi jarak_km dengan daerah_3t:', korelasi)
FITUR_PROXY = FITUR_AKADEMIK + ['jarak_km']
model_b = latih(FITUR_PROXY)
test['pred_b'] = model_b.predict(test[FITUR_PROXY])
audit_b = metrik_kelompok(test, 'pred_b')
print('Model B (+ jarak_km):\n', audit_b)
print('Fairness model B:'); fairness(audit_b)
koef = pd.Series(model_b[-1].coef_[0], index=FITUR_PROXY).round(3)
print('Koefisien model B (fitur distandarkan):\n', koef)

for nama, kol in [('A', 'pred_a'), ('B', 'pred_b')]:
    print(f'Model {nama}: recall total={recall_score(test.drop_out, test[kol]):.3f} '
          f'f1 total={f1_score(test.drop_out, test[kol]):.3f}')

# ===== Percobaan 4 – Mitigasi dengan threshold khusus kelompok (P12) =====
print('\n=== PERCOBAAN 4 ===')
# threshold khusus kelompok 3T, dipilih dari CV data latih
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
pipa = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced'))
train = train.copy()
train['proba_cv'] = cross_val_predict(pipa, train[FITUR_AKADEMIK], train['drop_out'],
                                      cv=cv, method='predict_proba')[:, 1]
non3t, t3 = train[train.daerah_3t == 0], train[train.daerah_3t == 1]
target = recall_score(non3t.drop_out, non3t.proba_cv >= 0.5)
t_3t = max(t for t in np.arange(0.05, 0.51, 0.05).round(2)
           if recall_score(t3.drop_out, t3.proba_cv >= t) >= target)
print(f'Target recall (non-3T, CV) = {target:.3f} -> threshold 3T = {t_3t}')

test['proba_a'] = model_a.predict_proba(test[FITUR_AKADEMIK])[:, 1]
test['pred_c'] = np.where(test.daerah_3t == 1, test.proba_a >= t_3t,
                          test.proba_a >= 0.5).astype(int)
audit_c = metrik_kelompok(test, 'pred_c')
print('Model C (model A + threshold per kelompok):\n', audit_c)
print('Fairness model C:'); fairness(audit_c)
print(f'Model C: recall total={recall_score(test.drop_out, test.pred_c):.3f} '
      f'f1 total={f1_score(test.drop_out, test.pred_c):.3f}')

# ===== Percobaan 5 – Pseudonimisasi, minimisasi, dan k-anonymity (P13) =====
print('\n=== PERCOBAAN 5 ===')
# salt rahasia disimpan di environment variable, jangan di-commit ke GitHub
SALT = os.environ.get('SALT_PSEUDONIM', 'ganti-dengan-rahasia-acak')

def pseudonim(nim):
    return hashlib.sha256((SALT + str(nim)).encode()).hexdigest()[:12]

data_bagi = df.copy()
data_bagi['id_pseudo'] = data_bagi['nim'].apply(pseudonim)
data_bagi = data_bagi.drop(columns=['nim'])           # minimisasi: NIM dihapus
data_bagi['ipk_kelompok'] = pd.cut(data_bagi['ipk'], [0, 2.5, 3.0, 3.5, 4.0],
                                   labels=['<2,5', '2,5–3,0', '3,0–3,5', '>3,5'])
data_bagi['jarak_kelompok'] = pd.cut(data_bagi['jarak_km'], [0, 25, 100, 400],
                                     labels=['<25 km', '25–100 km', '>100 km'])
print('Contoh data setelah pseudonimisasi:\n',
      data_bagi[['id_pseudo', 'ipk_kelompok', 'jarak_kelompok', 'daerah_3t',
                 'drop_out']].head())

# cek k-anonymity pada kombinasi quasi-identifier
QI_MENTAH = ['ipk', 'jarak_km', 'daerah_3t']
QI_UMUM = ['ipk_kelompok', 'jarak_kelompok', 'daerah_3t']
QI_LEBIH_UMUM = ['ipk_kelompok', 'daerah_3t']    # jarak dihapus (terwakili oleh 3T)
for nama, qi in [('mentah', QI_MENTAH), ('digeneralisasi', QI_UMUM),
                 ('lebih umum', QI_LEBIH_UMUM)]:
    ukuran = data_bagi.groupby(qi, observed=True).size()
    print(f'QI {nama:15s}: k = {ukuran.min():3d} |',
          f'kelompok berisi < 5 orang: {(ukuran < 5).sum()}')
