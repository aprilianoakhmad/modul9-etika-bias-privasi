# privasi_proyek.py — Modul 9 (P13): pelindungan data pada proyek Kelompok 5
# Sistem Rekomendasi Buku Perpustakaan Informatika. Data sintetis dari kode awal panduan proyek.
import hashlib
import os
import numpy as np
import pandas as pd

# ---------- Bagian 1: data proyek (disalin dari kode_awal_k5.py, panduan Kelompok 5) ----------
rng = np.random.default_rng(5)
TOPIK = {
    'kecerdasan buatan': 'machine learning jaringan syaraf klasifikasi prediksi',
    'basis data': 'sql relasional query normalisasi indeks transaksi',
    'jaringan komputer': 'protokol tcp ip routing switching keamanan jaringan',
    'pemrograman web': 'html css javascript framework backend api',
    'rekayasa perangkat lunak': 'kebutuhan desain uml pengujian agile proyek',
    'keamanan siber': 'kriptografi serangan malware enkripsi audit keamanan',
    'grafika multimedia': 'citra animasi rendering video desain visual',
    'matematika komputasi': 'statistika aljabar linear probabilitas kalkulus numerik',
}
LEVEL = ['pengantar', 'dasar', 'praktis', 'lanjut', 'terapan']
buku = []
for t, kata in TOPIK.items():
    for i in range(15):
        k = rng.choice(kata.split(), 3, replace=False)
        buku.append({'id_buku': f'B{len(buku) + 1:03d}', 'topik': t,
                     'judul': f'{t.title()} {rng.choice(LEVEL).title()} Jilid {i+1}',
                     'deskripsi': f'buku {t} membahas {" ".join(k)} untuk mahasiswa'})
katalog = pd.DataFrame(buku)
riwayat = []
for u in range(40):
    favorit = rng.choice(list(TOPIK), 2, replace=False)
    for urutan in range(8):
        t = rng.choice(favorit) if rng.random() < 0.8 else rng.choice(list(TOPIK))
        b = katalog[katalog.topik == t].sample(1, random_state=int(rng.integers(1e9)))
        riwayat.append({'id_mhs': f'M{u + 1:02d}', 'urutan': urutan,
                        'id_buku': b.id_buku.iloc[0],
                        'topik_favorit': '|'.join(favorit)})
riwayat = pd.DataFrame(riwayat).drop_duplicates(['id_mhs', 'id_buku'])
print('=== DATA PROYEK ===')
print('Buku:', len(katalog), '| transaksi:', len(riwayat),
      '| mahasiswa:', riwayat.id_mhs.nunique())

# ---------- Bagian 2: pseudonimisasi id_mhs dengan salt rahasia ----------
# Di sistem nyata, id_mhs adalah NIM. Salt disimpan di .env, tidak di-commit ke GitHub.
SALT = os.environ.get('SALT_PSEUDONIM', 'ganti-dengan-rahasia-acak')

def pseudonim(id_mhs):
    return hashlib.sha256((SALT + str(id_mhs)).encode()).hexdigest()[:12]

# ---------- Bagian 3: minimisasi ----------
# topik_favorit hanya dipakai untuk evaluasi, bukan input model -> tidak ikut dibagikan.
data_bagi = riwayat.copy()
data_bagi['id_pseudo'] = data_bagi['id_mhs'].apply(pseudonim)
data_bagi = data_bagi.drop(columns=['id_mhs', 'topik_favorit'])
data_bagi = data_bagi[['id_pseudo', 'urutan', 'id_buku']]
print('\n=== SETELAH PSEUDONIMISASI DAN MINIMISASI ===')
print(data_bagi.head())

# ---------- Bagian 4: k-anonymity pada profil bacaan per mahasiswa ----------
# Quasi-identifier: pola pinjaman yang dapat dikenali orang lain (mis. teman sekelas).
gabung = data_bagi.merge(katalog[['id_buku', 'topik']], on='id_buku')
profil = gabung.groupby('id_pseudo').agg(
    daftar_buku=('id_buku', lambda s: '|'.join(sorted(s))),
    jumlah_pinjam=('id_buku', 'size'),
    topik_teratas=('topik', lambda s: s.value_counts().index[0]),
    dua_topik=('topik', lambda s: '|'.join(sorted(s.value_counts().index[:2]))),
)
profil['jumlah_kelompok'] = pd.cut(profil['jumlah_pinjam'], [0, 6, 8],
                                   labels=['≤ 6 buku', '7–8 buku'])

def cek_k(nama, qi):
    ukuran = profil.groupby(qi, observed=True).size()
    print(f'QI {nama:38s}: k = {ukuran.min():2d} | '
          f'kelompok berisi < 5 orang: {(ukuran < 5).sum():2d} dari {len(ukuran)}')

print('\n=== K-ANONYMITY (40 mahasiswa) ===')
cek_k('daftar buku lengkap', ['daftar_buku'])
cek_k('dua topik terbanyak + jumlah pinjam', ['dua_topik', 'jumlah_pinjam'])
cek_k('dua topik terbanyak', ['dua_topik'])
cek_k('topik teratas + kelompok jumlah pinjam', ['topik_teratas', 'jumlah_kelompok'])
cek_k('topik teratas', ['topik_teratas'])
