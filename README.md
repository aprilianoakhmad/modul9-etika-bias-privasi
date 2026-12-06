# Laporan Praktikum Modul 9 – Etika, Bias, Privasi, dan Dampak Sosial AI

| | |
|---|---|
| **Nama** | Apriliano Akhmad |
| **NIM** | 25343044 |
| **Kelompok proyek** | Kelompok 5 – Sistem Rekomendasi Buku Perpustakaan Informatika |
| **Program Studi** | S1 Informatika, Fakultas Teknik, Universitas Negeri Padang |
| **Mata Kuliah** | Artificial Intelligence (INF.62.0016), Semester III |
| **Dosen Pengampu** | Dr. Yeka Hendriyani, S.Kom., M.Kom |
| **Topik** | Etika, Bias, Privasi, dan Dampak Sosial AI (Pertemuan ke-12 dan ke-13) |

## File dalam repository

| File | Isi |
|---|---|
| `audit_etika.py` | Percobaan 1–5: audit per kelompok, metrik fairness, proxy, threshold per kelompok, pseudonimisasi dan k-anonymity |
| `privasi_proyek.py` | P13: pseudonimisasi, minimisasi, dan k-anonymity pada data proyek Kelompok 5 |
| `dataset_mahasiswa.csv` | Dataset sintetis dari Modul 8 |
| `hasil_audit_etika.txt`, `hasil_privasi_proyek.txt` | Output lengkap kedua skrip |
| `model_card.md` | Percobaan 6: model card model prediksi risiko DO |
| `.env.example` | Contoh variabel salt rahasia (nilai asli tidak di-upload) |
| `requirements.txt` | Daftar library |

**Cara menjalankan:**
```
pip install -r requirements.txt
python audit_etika.py
python privasi_proyek.py
```
Salt pseudonim dibaca dari environment variable `SALT_PSEUDONIM`. Jika tidak diisi, skrip memakai nilai contoh, sehingga hasil hash di repository ini **bukan** pseudonim produksi.

---

# Bagian A – Pertemuan 12: Laporan Audit Bias

## A.1 Data dan Model

- **Data:** `dataset_mahasiswa.csv` (1.000 mahasiswa sintetis dari Modul 8). Kelompok yang diaudit: mahasiswa **daerah 3T** dan **non-3T**.
- **Pembagian:** stratified, 700 data latih dan **300 data uji (227 non-3T, 73 3T)**. Data uji dibuat 30% agar jumlah mahasiswa 3T cukup untuk dianalisis.
- **Model:** `StandardScaler` + `LogisticRegression(class_weight='balanced')`, model terbaik dari Modul 8.
- **Kelas positif:** DO (1). Intervensi yang diasumsikan: **pendampingan akademik**, yaitu bantuan, bukan sanksi.

Tiga pendekatan dibandingkan:
- **A:** fitur akademik saja.
- **B:** fitur akademik + `jarak_km`.
- **C:** model A dengan threshold khusus kelompok 3T yang dipilih dari cross-validation data latih.

## A.2 Metrik per Kelompok

| Pendekatan | Kelompok | n | DO aktual | Selection rate | Recall (TPR) | FPR | Precision |
|---|---|---|---|---|---|---|---|
| A: fitur akademik | Non-3T | 227 | 40 | 0,330 | 0,850 | 0,219 | 0,453 |
| | 3T | 73 | 19 | 0,260 | 0,579 | 0,148 | 0,579 |
| B: + jarak_km | Non-3T | 227 | 40 | 0,273 | 0,725 | 0,176 | 0,468 |
| | 3T | 73 | 19 | 0,493 | 0,789 | 0,389 | 0,417 |
| C: A + threshold 3T 0,30 | Non-3T | 227 | 40 | 0,330 | 0,850 | 0,219 | 0,453 |
| | 3T | 73 | 19 | 0,548 | 0,789 | 0,463 | 0,375 |

Base rate DO: non-3T 0,176 dan 3T 0,260. Kedua kelompok memiliki tingkat DO berbeda, sehingga tidak semua kriteria fairness dapat dipenuhi sekaligus.

## A.3 Metrik Fairness (3T dibandingkan non-3T)

| Pendekatan | DPD | DIR | EOD | Selisih FPR | Recall total | F1 total |
|---|---|---|---|---|---|---|
| A: fitur akademik | −0,070 | 0,79 | **−0,271** | −0,071 | 0,763 | 0,588 |
| B: + jarak_km | +0,220 | 1,81 | +0,064 | +0,213 | 0,746 | 0,561 |
| C: A + threshold 3T 0,30 | +0,218 | 1,66 | **−0,061** | **+0,244** | 0,831 | 0,563 |

Contoh perhitungan untuk pendekatan A: selection rate 3T = 19/73 = 0,260; non-3T = 75/227 = 0,330. DPD = 0,260 − 0,330 = −0,070; DIR = 0,260 / 0,330 = 0,79; EOD = 11/19 − 34/40 = 0,579 − 0,850 = −0,271.

## A.4 Interpretasi

**Pendekatan A.** Model tidak memakai atribut 3T, tetapi mahasiswa 3T yang benar-benar berisiko **lebih sering terlewat**: recall 0,579 dibanding 0,850 (EOD −0,271). Dari 19 mahasiswa 3T yang DO, 8 tidak terdeteksi. DIR 0,79 juga sedikit di bawah batas aturan 80%. Penyebabnya adalah **bias label**: sebagian mahasiswa 3T tercatat DO karena kendala administrasi (telat membayar UKT), padahal nilai akademiknya baik, sehingga model yang hanya melihat fitur akademik tidak mungkin mendeteksinya.

**Pendekatan B (masalah proxy).** `jarak_km` berkorelasi 0,88 dengan status 3T, dan koefisiennya (0,451) setara dengan `sks_tidak_lulus` (0,443). Artinya model **diam-diam memakai status 3T** melalui jarak. EOD membaik (+0,064), tetapi mahasiswa 3T jauh lebih sering ditandai berisiko (DIR 1,81; FPR 3T 0,389 dibanding 0,176). Recall total dan F1 juga turun. Pendekatan ini tidak transparan: jika ditanya, sistem akan mengklaim tidak memakai asal daerah, padahal memakainya secara tidak langsung.

**Pendekatan C (threshold per kelompok).** Menurunkan threshold 3T menjadi 0,30 (dipilih dari CV data latih, target recall 0,720) hampir menyamakan recall (EOD −0,061) dan menaikkan recall total menjadi 0,831. Konsekuensinya, FPR 3T naik menjadi 0,463: hampir separuh mahasiswa 3T yang aman ikut ditandai berisiko. **Memperbaiki satu kriteria merusak kriteria lain**: EOD membaik, tetapi DIR dan selisih FPR memburuk.

## A.5 Kriteria Fairness yang Dipilih dan Rekomendasi

**Kriteria: equal opportunity (EOD).** Intervensinya berupa pendampingan, yaitu bantuan. Kerugian terbesar adalah mahasiswa berisiko yang tidak mendapat bantuan (FN), sehingga setiap kelompok harus memiliki peluang terdeteksi yang sama. FP hanya berarti tawaran pendampingan yang tidak diperlukan.

**Rekomendasi: pendekatan C, dengan tiga syarat.**
1. **Hanya untuk tawaran bantuan sukarela**, ditinjau dosen PA, dan **tidak boleh** dipakai untuk sanksi atau seleksi beasiswa. Jika skor dipakai untuk sanksi, FPR 3T 0,463 menjadi tidak dapat diterima.
2. **Penggunaan atribut 3T dinyatakan terbuka** di model card. Atribut sensitif dipakai untuk memperbaiki ketimpangan, bukan menghukum. Ini lebih jujur daripada pendekatan B yang memakai proxy secara tersembunyi.
3. **Akar masalah diperbaiki di data:** label DO akademik dan DO administratif dipisahkan, dan mahasiswa dengan tunggakan UKT ditawari bantuan finansial, bukan pendampingan akademik.

Pendekatan B **tidak direkomendasikan** karena memakai proxy tersembunyi, menaikkan FPR 3T, dan menurunkan kinerja total.

## A.6 Analisis Studi Kasus 4: Sistem Peringatan Dini DO Kampus

> Catatan: analisis ini memakai studi kasus 4 karena langsung berhubungan dengan hasil praktikum. Jika kelompok mendapat kasus lain di kelas, bagian ini disesuaikan dengan hasil diskusi.

1. **Pemangku kepentingan:** mahasiswa (terutama dari daerah 3T), dosen PA, bagian akademik, bagian keuangan, dan pimpinan kampus. Pihak yang paling dirugikan: mahasiswa 3T yang membutuhkan bantuan tetapi terlewat (pendekatan A), atau yang terus ditandai berisiko padahal aman (pendekatan B/C).
2. **Sumber masalah:** terutama **label** (DO mencampur kegagalan akademik dan kendala administrasi) dan **fitur** (jarak sebagai proxy). Model hanya mencerminkan data yang diberikan.
3. **Prinsip dan regulasi terkait:** keadilan, transparansi, dan pengawasan manusia (SE Menkominfo No. 9 Tahun 2023; Rekomendasi UNESCO 2021). UU PDP Pasal 10 memberi hak keberatan atas keputusan otomatis, dan Pasal 34 mewajibkan penilaian dampak untuk pemrosesan berisiko tinggi.
4. **Kriteria fairness dan trade-off:** equal opportunity, dengan konsekuensi FPR 3T lebih tinggi. Trade-off ini dapat diterima hanya selama intervensinya berupa bantuan.
5. **Solusi:**
   - **Teknis:** pendekatan C, audit ulang per semester, dan pemisahan label akademik/administratif.
   - **Non-teknis:** tinjauan dosen PA sebelum mahasiswa dihubungi, bahasa tawaran yang tidak memberi label negatif, saluran keberatan, dan kebijakan tertulis bahwa skor tidak dipakai untuk sanksi atau beasiswa.

---

# Bagian B – Pertemuan 13: Kajian Privasi dan Dampak

## B.1 Pseudonimisasi dan k-anonymity pada Dataset Praktikum (Percobaan 5)

NIM dihapus (minimisasi) dan diganti `id_pseudo`, yaitu 12 karakter awal hash SHA-256 dari salt rahasia + NIM. IPK dan jarak digeneralisasi menjadi rentang.

| Quasi-identifier | k | Kelompok berisi < 5 orang |
|---|---|---|
| Mentah: IPK, jarak_km, daerah_3t | 1 | 990 |
| Digeneralisasi: rentang IPK, rentang jarak, daerah_3t | 2 | 2 |
| Lebih umum: rentang IPK, daerah_3t | **27** | 0 |

Data mentah memiliki k = 1: hampir setiap mahasiswa dapat dikenali dari kombinasi IPK dan jarak. Setelah jarak dihapus (karena sudah terwakili oleh status 3T), setiap kombinasi dimiliki minimal 27 orang.

**Mengapa salt diperlukan:** NIM memiliki pola tetap, sehingga jumlah kemungkinannya kecil. Tanpa salt, hash setiap NIM dapat dihitung ulang dan dicocokkan. Salt disimpan di `.env` yang tidak di-upload ke GitHub, sama seperti API key di Modul 5. Data pseudonim **tetap tergolong data pribadi**, karena dapat ditautkan kembali oleh pihak yang memegang salt.

## B.2 Inventaris Data Proyek Kelompok 5

Proyek: **Sistem Rekomendasi Buku Perpustakaan Informatika** (data sintetis dari kode awal panduan proyek: 120 buku, 295 transaksi, 40 mahasiswa).

| Kolom | File | Jenis data | Alasan diperlukan | Perlakuan |
|---|---|---|---|---|
| `id_buku`, `judul`, `topik`, `deskripsi` | katalog_buku.csv | Bukan data pribadi | Representasi TF-IDF buku | Dipakai apa adanya |
| `id_mhs` | riwayat_pinjam.csv | **Data pribadi umum** (pada sistem nyata berupa NIM) | Mengelompokkan riwayat per mahasiswa | **Pseudonimisasi** dengan salt |
| `urutan` | riwayat_pinjam.csv | Data perilaku | Evaluasi leave-one-out (buku terakhir disembunyikan) | Dipakai internal |
| `id_buku` (riwayat) | riwayat_pinjam.csv | **Data perilaku sensitif** | Membentuk profil minat mahasiswa | Tidak ditampilkan ke pihak lain; tidak disimpan di log |
| `topik_favorit` | riwayat_pinjam.csv | Data minat | Hanya untuk evaluasi, bukan input model | **Dihapus** dari data yang dibagikan (minimisasi) |

Riwayat bacaan secara hukum memang bukan data pribadi spesifik menurut Pasal 4, tetapi dapat **mengungkap** data spesifik secara tidak langsung, misalnya buku tentang kesehatan atau keyakinan tertentu. Karena itu riwayat diperlakukan dengan tingkat perlindungan yang lebih tinggi.

## B.3 Hasil Pelindungan Data Proyek (`privasi_proyek.py`)

Setelah pseudonimisasi dan minimisasi, data yang dibagikan hanya berisi `id_pseudo`, `urutan`, dan `id_buku`.

| Quasi-identifier (profil bacaan per mahasiswa) | k | Kelompok berisi < 5 orang |
|---|---|---|
| Daftar buku lengkap | 1 | 40 dari 40 |
| Dua topik terbanyak + jumlah pinjam | 1 | 30 dari 30 |
| Dua topik terbanyak | 1 | 23 dari 24 |
| Topik teratas + kelompok jumlah pinjam | 1 | 6 dari 11 |
| Topik teratas | 2 | 3 dari 8 |

**Temuan:** riwayat bacaan **tidak dapat dianonimkan** dengan generalisasi biasa. Daftar buku setiap mahasiswa unik (k = 1), dan bahkan jika hanya topik teratas yang disimpan, nilai k hanya 2. Teman sekelas yang tahu satu atau dua buku yang pernah dipinjam seseorang dapat mengenali profilnya. Kesimpulannya:
- **Data riwayat individu tidak boleh dibagikan**, termasuk dalam bentuk pseudonim, kepada pihak di luar sistem.
- **Pustakawan hanya menerima data agregat**, misalnya jumlah peminjaman per topik atau per buku, bukan profil per mahasiswa.
- **Log permintaan** pada aplikasi Flask hanya mencatat `id_pseudo`, waktu, dan endpoint, tanpa judul buku yang dipinjam.
- **Rekomendasi hanya ditampilkan kepada pemilik akun**, dan tidak ada fitur "mahasiswa lain juga meminjam".

## B.4 Kajian Pasal UU PDP yang Relevan

UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi berlaku penuh sejak 17 Oktober 2024. Berikut kajian pasal yang relevan, ditulis dengan bahasa sendiri:

- **Pasal 4 – Jenis data pribadi.** Data pribadi dibagi menjadi *spesifik* (misalnya data kesehatan, biometrik, genetika, catatan kejahatan, data anak, dan keuangan pribadi) dan *umum* (misalnya nama lengkap, jenis kelamin, kewarganegaraan, agama, status perkawinan, dan data yang dikombinasikan untuk mengidentifikasi seseorang). Pada proyek kami, NIM dan riwayat pinjam termasuk data pribadi umum karena dapat dikombinasikan untuk mengenali seseorang. Pada praktikum DO, data keuangan seperti status pembayaran UKT termasuk data spesifik dan membutuhkan perlindungan lebih ketat.
- **Pasal 10 – Keberatan atas keputusan otomatis.** Subjek data berhak mengajukan keberatan atas keputusan yang hanya didasarkan pada pemrosesan otomatis, termasuk profiling, yang menimbulkan akibat hukum atau berdampak signifikan. Karena itu, skor risiko DO tidak boleh langsung menjadi keputusan tanpa tinjauan dosen PA. Rekomendasi buku dampaknya lebih kecil, tetapi tetap merupakan profiling, sehingga kami menyediakan opsi mematikan personalisasi.
- **Pasal 16 – Prinsip pemrosesan.** Pemrosesan harus terbatas, spesifik, sah, transparan, sesuai tujuan, akurat, aman, dan data dimusnahkan setelah masa penyimpanan berakhir. Penerapannya pada proyek: hanya kolom yang diperlukan yang disimpan (minimisasi), `topik_favorit` hanya dipakai untuk evaluasi, riwayat tidak dipakai di luar tujuan rekomendasi, dan alasan rekomendasi dijelaskan kepada pengguna.
- **Pasal 34 – Penilaian dampak.** Pengendali data wajib menilai dampak pelindungan data jika pemrosesan berisiko tinggi, misalnya keputusan otomatis yang berdampak signifikan, pemrosesan data spesifik, pemrosesan skala besar, evaluasi atau pemantauan sistematis, pencocokan data, dan penggunaan teknologi baru. Sistem peringatan dini DO memenuhi beberapa kriteria tersebut, sehingga memerlukan penilaian dampak sebelum dipakai. Sistem rekomendasi buku melakukan profiling minat secara sistematis, sehingga penilaian dampak tetap disarankan.

## B.5 Analisis Dampak Sosial-Ekonomi Proyek

| Pertanyaan | Jawaban untuk Sistem Rekomendasi Buku |
|---|---|
| **Siapa yang diuntungkan?** | Mahasiswa yang menemukan buku relevan lebih cepat; pustakawan yang mendapat gambaran topik populer; perpustakaan yang koleksinya lebih banyak dipakai. |
| **Siapa yang menanggung risiko?** | Mahasiswa yang riwayat bacaannya dapat mengungkap minat atau kondisi pribadi; mahasiswa yang terjebak *filter bubble* karena hanya disodori topik yang sama. |
| **Siapa yang tidak dilibatkan?** | Mahasiswa baru tanpa riwayat (*cold start*), mahasiswa yang jarang ke perpustakaan, dan penulis atau buku yang jarang dipinjam karena bias popularitas. |

**Dampak positif:** pencarian buku lebih efisien, koleksi perpustakaan lebih dimanfaatkan, dan mahasiswa lebih mudah menemukan bacaan pendukung mata kuliah.

**Dampak negatif dan mitigasi:**
- **Filter bubble:** mahasiswa hanya membaca satu topik. Mitigasi: re-ranking maksimal 3 buku per topik dan pengukuran keberagaman.
- **Bias popularitas:** buku populer makin sering muncul. Mitigasi: pengukuran coverage katalog.
- **Pelanggaran privasi:** riwayat bocor atau disalahgunakan. Mitigasi: pseudonimisasi, akses terbatas, data agregat untuk pustakawan, dan log tanpa judul buku.
- **Pergeseran peran pustakawan:** sistem tidak menggantikan pustakawan, tetapi membantu mereka; rekomendasi pustakawan tetap diperlukan untuk kebutuhan yang tidak tertangkap data.

Model card untuk model proyek kelompok akan disusun oleh QA & Ethics Officer setelah model rekomendasi selesai dan dilampirkan pada laporan proyek akhir (Modul 10). Model card untuk model praktikum ini ada di [`model_card.md`](model_card.md).

---

## Latihan Terbimbing

**Soal 1.** Selection rate A = 50/200 = 0,25; B = 40/100 = 0,40. DPD = 0,40 − 0,25 = +0,15; DIR = 0,40 / 0,25 = 1,60. DIR berada di luar rentang 0,8–1,25, sehingga **tidak memenuhi aturan 80%**: kelompok B jauh lebih sering ditandai berisiko.

**Soal 2.** Tidak otomatis adil. Fitur lain seperti jurusan, hobi, atau riwayat pekerjaan dapat berkorelasi dengan jenis kelamin dan berfungsi sebagai **proxy**, seperti `jarak_km` terhadap status 3T pada Percobaan 3 (korelasi 0,88). Audit per kelompok tetap diperlukan.

**Soal 3.** NIM memiliki pola tetap dan jumlah kemungkinannya kecil, sehingga hash tanpa salt dapat ditebak dengan menghitung hash semua NIM yang mungkin. Data hasil pseudonimisasi **masih data pribadi**, karena dapat ditautkan kembali ke orangnya oleh pihak yang memiliki kunci atau daftar NIM.

**Soal 4.** (a) Konseling gratis: **equal opportunity**, agar setiap mahasiswa yang membutuhkan memiliki peluang terdeteksi yang sama. (b) Pencabutan beasiswa: **selisih FPR** paling penting, karena FP berarti mahasiswa yang tidak bermasalah kehilangan beasiswanya. Keputusan seperti ini tidak boleh otomatis dan wajib ditinjau manusia.

## Refleksi

1. **Kriteria fairness paling relevan untuk proyek:** pada sistem rekomendasi, yang paling relevan adalah keadilan terhadap item (coverage, bias popularitas) dan pengguna (kualitas rekomendasi yang sama untuk mahasiswa baru dan lama). Untuk model DO, kriteria yang relevan adalah equal opportunity.
2. **Menghapus atribut sensitif tidak cukup**, karena fitur lain dapat menjadi proxy. `jarak_km` hampir sama dengan status 3T.
3. **Data pribadi di proyek:** NIM (dipseudonimkan) dan riwayat peminjaman (tidak dibagikan, hanya agregat yang dibagikan).
4. **Yang diuntungkan dan dirugikan:** mahasiswa diuntungkan oleh rekomendasi yang relevan, tetapi berisiko kehilangan privasi dan keberagaman bacaan jika sistem tidak dirancang dengan hati-hati.

## Referensi

- Barocas, S., Hardt, M., & Narayanan, A. (2023). *Fairness and Machine Learning*. MIT Press. https://fairmlbook.org
- Chouldechova, A. (2017). Fair prediction with disparate impact. *Big Data, 5*(2), 153–163.
- Kleinberg, J., Mullainathan, S., & Raghavan, M. (2016). Inherent trade-offs in the fair determination of risk scores. arXiv:1609.05807.
- Mitchell, M., dkk. (2019). Model cards for model reporting. *Proceedings of the Conference on Fairness, Accountability, and Transparency*, 220–229.
- Sweeney, L. (2002). k-anonymity: A model for protecting privacy. *IJUFKS, 10*(5), 557–570.
- Undang-Undang Republik Indonesia Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi.
- Surat Edaran Menteri Komunikasi dan Informatika Nomor 9 Tahun 2023 tentang Etika Kecerdasan Artifisial.
- UNESCO. (2021). *Recommendation on the Ethics of Artificial Intelligence*.
- Modul 9 Praktikum Artificial Intelligence: Etika, Bias, Privasi, dan Dampak Sosial AI, Prodi S1 Informatika FT UNP.
