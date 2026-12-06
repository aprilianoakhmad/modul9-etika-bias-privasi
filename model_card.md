# Model Card: Prediksi Risiko Drop Out (Modul 9)

## Detail Model
- **Pengembang:** Apriliano Akhmad (NIM 25343044), Praktikum Artificial Intelligence, S1 Informatika UNP
- **Tanggal / versi:** Desember 2026, v1.0
- **Algoritma:** Pipeline `StandardScaler` + `LogisticRegression(class_weight='balanced')`, threshold 0,5 (pendekatan A)
- **Fitur:** `ipk`, `kehadiran`, `sks_tidak_lulus`, `jam_belajar`, `jam_kerja`. `daerah_3t` dan `jarak_km` **tidak** dipakai sebagai fitur.

## Tujuan Penggunaan
Rekomendasi pendampingan akademik oleh dosen pembimbing akademik (PA). Skor risiko hanya menjadi bahan pertimbangan untuk menawarkan bantuan, dan setiap tindak lanjut ditinjau manusia.

## Dilarang untuk
Sanksi akademik, seleksi atau pencabutan beasiswa, keputusan otomatis tanpa tinjauan manusia, dan penilaian di luar tujuan pendampingan.

## Data
- **Sumber:** dataset **sintetis** `dataset_mahasiswa.csv` (Modul 8, seed 42), bukan data mahasiswa asli.
- **Jumlah:** 1.000 mahasiswa; 19,7% DO. Data latih 700 dan data uji 300 (227 non-3T, 73 3T).
- **Perlakuan privasi:** NIM dihapus dan diganti pseudonim SHA-256 dengan salt rahasia; IPK dan jarak digeneralisasi menjadi rentang. Kombinasi rentang IPK + status 3T mencapai k = 27.

## Kinerja (data uji)
| | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Total | 0,479 | 0,763 | 0,588 | 0,843 |
| Non-3T | 0,453 | 0,850 | 0,591 | 0,868 |
| 3T | 0,579 | 0,579 | 0,579 | 0,808 |

## Analisis Fairness
- **Kriteria yang dipilih:** *equal opportunity* (selisih recall), karena intervensinya berupa bantuan. Setiap mahasiswa yang membutuhkan harus memiliki peluang terdeteksi yang sama.
- **Hasil:** recall 3T 0,579 dan non-3T 0,850 (EOD −0,271). Mahasiswa 3T yang berisiko lebih sering terlewat. DIR 0,79, sedikit di bawah batas 0,8.
- **Mitigasi yang dicoba:** (B) menambah `jarak_km` → EOD +0,064, tetapi `jarak_km` adalah proxy 3T (korelasi 0,88) dan FPR 3T naik menjadi 0,389; (C) threshold khusus 3T = 0,30 → EOD −0,061, tetapi FPR 3T naik menjadi 0,463.

## Batasan dan Risiko
- Label DO mencampur kegagalan akademik dengan kendala administrasi (misalnya telat membayar UKT), sehingga sebagian label DO mahasiswa 3T bukan masalah akademik.
- Data sintetis; angka tidak mewakili kampus mana pun.
- Fitur hanya akademik dan beban kerja. Faktor ekonomi, kesehatan, dan keluarga tidak tercakup.

## Rekomendasi
- Pisahkan label DO akademik dan administratif; tambahkan data status pembayaran UKT agar mahasiswa 3T ditawari bantuan finansial, bukan akademik.
- Audit ulang fairness setiap semester dan setiap kali model dilatih ulang.
- Sediakan saluran keberatan bagi mahasiswa (sesuai hak keberatan atas keputusan otomatis pada UU PDP Pasal 10).
