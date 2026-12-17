# Syam Florist AI Service

Layanan AI untuk bot asisten bunga di website Syam Florist (Capstone Asah 2026, tim A26-CS113). Layanan ini mengenali kebutuhan (acara) dari kalimat pelanggan dan membaca anggarannya. Contohnya, "kak mau cari buket buat temen wisuda budget 100rb" dikenali sebagai Wisuda dengan anggaran Rp100.000. Backend Express lalu mengambil produk yang tag acaranya sama, stoknya tersedia, dan harganya sesuai anggaran, dan Gemini menulis deskripsi alasan produk itu direkomendasikan.

- Model: TF-IDF + Logistic Regression (scikit-learn), dilatih oleh tim Gen AI dari dataset tim Data Science.
- Serving: FastAPI ([`main.py`](main.py)), dengan dokumentasi Swagger di `/docs`.
- Notebook pelatihan dan perbandingan model: [`model.ipynb`](model.ipynb).
- File model: [`model.joblib`](model.joblib). Salinan di Google Drive: (https://drive.google.com/uc?export=download&id=1IaIzu103rgngVOaR3sEMiJJfqiCFblQ5).
- Fitur tambahan generatif: Gemini API menulis teks penjelasan untuk produk rekomendasi (`/generate-reply`). Detail ada di [`Fitur-Balasan-Gemini/README.md`](Fitur-Balasan-Gemini/README.md).

| Endpoint | Fungsi | Dokumentasi |
|---|---|---|
| `POST /predict-need` | Menebak acara dan membaca anggaran (model Logistic Regression) | [Bagian 7](#7-kontrak-api) di README ini |
| `POST /generate-reply` | Menulis pembuka dan deskripsi produk rekomendasi (Gemini API) | [`Fitur-Balasan-Gemini/README.md`](Fitur-Balasan-Gemini/README.md) |
| `GET /health` | Cek layanan hidup dan model berhasil dimuat | [Bagian 7](#7-kontrak-api) di README ini |
| `GET /labels` | Daftar 8 label acara | [Bagian 7](#7-kontrak-api) di README ini |

---

## 1. Masalah dan pengguna sasaran

UMKM. Syam Florist adalah toko buket bunga di Depok. Toko ini menjual buket bunga, buket uang, karangan bunga papan, standing flower, dan dekorasi acara.

Masalah. Pelanggan sulit menemukan produk yang sesuai dengan acara dan anggarannya tanpa bertanya ke admin lewat WhatsApp. Admin harus membaca dan menjawab pesan satu per satu. Saat musim sidang dan wisuda, atau saat pemilik sedang mengerjakan dekorasi di luar toko, pelanggan menunggu lama.

Cara penanganan sebelumnya. Semua pertanyaan produk dan harga dijawab manual oleh admin lewat WhatsApp.

Pengguna sasaran. Pelanggan yang ingin membeli bunga untuk acara tertentu, tanpa harus menunggu balasan admin.

Peran model. Model mengubah kalimat bebas pelanggan menjadi salah satu dari 8 label acara. Label ini sama dengan tag acara produk di database. Jika model belum yakin, bot meminta pelanggan memperjelas kebutuhannya.

| Label | Contoh kalimat |
|---|---|
| Wisuda | "adek wisuda sabtu, ada buket yang lucu?" |
| Sidang | "teman baru selesai sidang skripsi" |
| Ulang Tahun | "kado ultah buat ibu" |
| Romantis | "mau kasih bunga buat pacar" |
| Pernikahan | "teman akad minggu depan" |
| Peresmian | "kantor buka cabang baru" |
| Dukacita | "mau kirim karangan bunga ke rumah duka" |
| Penyemangat | "sahabat lagi dirawat di rumah sakit" |

---

## 2. Data

Dataset utama disiapkan oleh tim Data Science dan berlabel data contoh. Kalimat dibuat dari simulasi chat pelanggan (WhatsApp dan Instagram DM), bukan chat asli, sehingga tidak memuat data pribadi.

| File | Isi | Jumlah |
|---|---|---|
| `teks_train.csv` | Data latih | 543 kalimat |
| `teks_val.csv` | Data validasi, untuk memilih hyperparameter | 125 kalimat |
| `teks_test.csv` | Data uji, hanya dipakai di tahap evaluasi | 120 kalimat |
| `intent_eval_manual.csv` | Kalimat bergaya chat pelanggan sungguhan, untuk memilih ambang | 40 kalimat (41 baris, MAN-020 tercatat dua kali) |
| `out_of_context_questions.csv` | Pertanyaan di luar topik bunga (OOC) | 15 pertanyaan |
| `data_augmentasi.csv` | Kalimat tambahan buatan tim Gen AI, hanya untuk data latih | 528 kalimat |

Kolom yang dipakai: `raw_text` (input model), `label` (target), dan `template_group` (cek kebocoran).

Pencegahan kebocoran data. Kalimat dibuat dari beberapa pola (`template_group`). Ketiga split dicek dan tidak ada pola, teks, atau ID yang sama di antara train, val, dan test. Jadi data uji benar-benar belum pernah dilihat model.

Keseimbangan kelas. Total per label seimbang (96 sampai 100 kalimat). Namun pembagian dari tim Data Science menaruh 52 kalimat Dukacita di data validasi, sehingga data latih hanya berisi 32 kalimat Dukacita, sedangkan label lain 62 sampai 85. Penanganannya:

1. Logistic Regression dicoba dengan `class_weight="balanced"`. Di konfigurasi terpilih opsi ini tidak dipakai, karena augmentasi (66 kalimat per label) dan penggabungan data latih dan validasi sudah menyeimbangkan jumlah Dukacita.
2. Model final dilatih dengan gabungan data latih, augmentasi, dan validasi.

Konsistensi label. Label di file tim Data Science belum seragam, misalnya `wisuda`, `Wisuda`, dan `Peresmian ` (spasi di belakang). Semua label dirapikan ke 8 nama resmi sebelum dipakai. Tanpa langkah ini, akurasi pada kalimat manual terlihat hanya sekitar 51% karena `wisuda` dianggap berbeda dari `Wisuda`.

---

## 3. Preprocessing dan augmentasi

Preprocessing yang sama dipakai saat pelatihan (notebook) dan saat serving (`SLANG`, `KATA_UMUM`, dan `clean_text` di [`main.py`](main.py)). Tahapannya:

1. Mengubah semua huruf menjadi huruf kecil.
2. Mengganti `/` dengan spasi, lalu menghapus emoji dan tanda baca.
3. Menormalkan slang dan singkatan dengan kamus buatan tim, misalnya `utk` → `untuk`, `ultah` → `ulang tahun`, `valetine` → `valentine`, `anniv` → `anniversary`, serta `semhas` → `seminar hasil` dan `sempro` → `seminar proposal`.
4. Menghapus kata umum yang muncul di semua acara (`KATA_UMUM`), misalnya `kak`, `saya`, `mau`, `cari`, dan `buket`. Kata `tidak` sengaja tidak dihapus karena bisa mengubah makna.

Stemming tidak dipakai agar fungsi preprocessing di FastAPI tetap ringan dan sama persis dengan notebook. Langkah 1–3 menghasilkan teks yang 96,9% sama persis dengan kolom `clean_text` buatan tim Data Science.

Alasan langkah 4. Saat uji integrasi, kalimat "kak mau cari buket buat nikahan teman saya" ditebak Wisuda dengan confidence 0,66, padahal kata "nikahan" saja ditebak benar. Penyebabnya, kata basa-basi jauh lebih sering muncul di kalimat Wisuda pada data latih:

| Label | `kak` | `saya` | `buket` | `mau` |
|---|---|---|---|---|
| Wisuda | 0,71 | 0,38 | 0,58 | 0,48 |
| Label lain | 0,18–0,42 | 0,00–0,22 | 0,00–0,54 | 0,18–0,34 |

Model belajar bahwa "kak … saya … buket" adalah ciri Wisuda, dan bobot kata-kata ini mengalahkan kata kunci acara. Menambah kamus slang saja tidak cukup, karena "kak mau cari buket buat pernikahan teman saya" juga ditebak Wisuda.

Augmentasi data latih. Beberapa kata acara masih jarang atau belum ada di data latih, misalnya kondangan, wedding, nembak, suami, dan pemakaman. Kata-kata ini ditemukan dari beberapa putaran uji integrasi. Data latih ditambah 528 kalimat (`data_augmentasi.csv`, berlabel "data contoh buatan tim Gen AI") dengan aturan:

- Setiap label mendapat 66 kalimat dari 6 templat × 11 kata kunci. Semua label memakai templat yang sama, supaya templat tidak menjadi ciri satu label.
- Templatnya berbeda dari kalimat uji regresi ("kak mau cari buket buat …"), supaya uji regresi tetap jujur.
- Augmentasi hanya masuk ke data latih. Data validasi, data uji, file manual, dan file OOC tidak diubah.
- Lamaran, tunangan, istri, dan suami masuk Romantis, mengikuti data tim Data Science (16 kalimat "lamaran" di data latih berlabel Romantis).
- Semangat sebelum ujian sekolah atau ujian masuk kuliah masuk Penyemangat, sedangkan ujian skripsi, tesis, dan sidang tetap Sidang. Keputusan ini sudah dikonfirmasi oleh tim Data Science, walaupun di data asli kata "ujian" selalu berlabel Sidang.
- Ulang tahun toko atau lembaga masuk Peresmian, karena pengirimnya biasanya kantor atau rekan bisnis dan produknya papan atau standing flower. Ulang tahun orang (termasuk atasan) tetap Ulang Tahun.
- Hari ibu masuk Ulang Tahun (kado untuk hari spesial orang terdekat, seperti "milad ibu" di data tim Data Science).
- Kata kunci melayat, lamaran, balikan, dan yudisium ditulis sebagai satu kata, supaya model tetap yakin walaupun pelanggan hanya mengetik kata itu.
- Kencan pertama, dinner, balikan, dan anniversary pernikahan masuk Romantis, mengikuti MAN-016 ("surprise pasangan, 5 tahun nikah") dan 12 kalimat "dinner" di data tim Data Science yang berlabel Romantis.

Pengaruh penghapusan kata umum dan augmentasi. Logistic Regression dengan hyperparameter terpilih (`C=10`, `ngram=(1,2)`) dan ambang 0,55 dilatih dalam tiga versi (notebook Bagian 5.6):

| Versi | Macro F1 uji | Kalimat manual benar | Benar tapi tertolak | Salah tapi lolos | OOC ditolak | Uji regresi benar |
|---|---|---|---|---|---|---|
| Tanpa hapus kata umum, tanpa augmentasi | 1,000 | 33/40 | 15 | 0 | 15/15 | 11/38 |
| Hapus kata umum, tanpa augmentasi | 1,000 | 36/40 | 19 | 0 | 15/15 | 29/38 |
| Hapus kata umum + augmentasi (final) | 1,000 | 39/40 | 4 | 0 | 13/15 | 36/38 |

- Menghapus kata umum menaikkan uji regresi dari 11 menjadi 29 dari 38 kalimat.
- Augmentasi menaikkan uji regresi menjadi 36 dari 38 dan kalimat manual menjadi 39 dari 40, serta menurunkan tebakan benar yang tertolak dari 19 menjadi 4.
- Pertanyaan OOC yang ditolak turun dari 15 menjadi 13 karena model menjadi lebih yakin secara umum, tetapi tetap memenuhi syarat minimal 85%.
- Macro F1 di data uji tetap 1,0 di semua versi.

---

## 4. Model dan tuning

Dua model dibandingkan dengan data dan metrik yang sama. Keduanya dibungkus dalam `Pipeline` scikit-learn: TF-IDF lalu classifier.

- Naive Bayes (MultinomialNB): menghitung peluang setiap kata muncul di setiap label.
- Logistic Regression: memberi bobot pada setiap kata untuk setiap label, lalu belajar langsung memisahkan label.

Hyperparameter dipilih dalam dua tahap:

1. Tahap validasi. Semua kombinasi dilatih di data latih dan dinilai dengan macro F1 di data validasi. Kombinasi dengan macro F1 tertinggi masuk daftar kandidat.
2. Tahap perilaku confidence. Banyak kombinasi mendapat macro F1 1,0 di validasi, sehingga validasi tidak bisa memilih. Setiap kandidat dilatih ulang dengan data latih dan validasi, lalu diuji dengan kalimat manual dan pertanyaan OOC pada ambang 0,30–0,60. Aturan pilihnya sama untuk kedua model: tidak ada tebakan salah yang lolos ambang, minimal 85% pertanyaan OOC ditolak, lalu dipilih yang paling sedikit menolak tebakan benar.

Data uji tidak dipakai sama sekali dalam pemilihan.

| Model | Hyperparameter yang dicoba | Terpilih |
|---|---|---|
| Naive Bayes | `alpha` = 0,01 / 0,1 / 0,5 / 1,0; `ngram` = (1,1) / (1,2) | `alpha=0.5`, `ngram=(1,2)`, ambang 0,50 |
| Logistic Regression | `C` = 0,1 / 1 / 10 / 100; `ngram` = (1,1) / (1,2); `class_weight` = None / balanced | `C=10`, `ngram=(1,2)`, `class_weight=None`, ambang 0,55 |

Pengaruh tuning (data validasi):

| Model | Versi | Accuracy | Macro F1 | Rata-rata confidence |
|---|---|---|---|---|
| Naive Bayes | Tanpa tuning | 0,992 | 0,996 | 0,666 |
| Naive Bayes | Dengan tuning | 0,992 | 0,996 | 0,851 |
| Logistic Regression | Tanpa tuning | 0,992 | 0,986 | 0,569 |
| Logistic Regression | Dengan tuning | 1,000 | 1,000 | 0,788 |

Di data validasi, macro F1 kedua model sudah tinggi sejak sebelum tuning. Pengaruh utama tuning ada pada confidence: rata-rata confidence Naive Bayes naik dari 0,666 menjadi 0,851, dan Logistic Regression dari 0,569 menjadi 0,788. Tanpa kenaikan ini, terlalu banyak tebakan benar yang jatuh di bawah ambang dan bot terus bertanya ulang.

---

## 5. Evaluasi dan pemilihan model

### 5.1 Data uji

| Model | Accuracy | Macro F1 | Jumlah salah |
|---|---|---|---|
| Naive Bayes | 1,000 | 1,000 | 0 dari 120 |
| Logistic Regression | 1,000 | 1,000 | 0 dari 120 |

Data uji tidak dipakai saat pelatihan maupun pemilihan hyperparameter dan ambang. Pemilihan hanya memakai data validasi, kalimat manual, dan pertanyaan OOC (Bagian 4).

Confusion matrix kedua model pada data uji:

![Confusion matrix Naive Bayes dan Logistic Regression](confusion_matrix.png)

Semua kalimat berada di diagonal (tebakan = label sebenarnya) untuk kedua model:

| Label | Jumlah kalimat uji | Naive Bayes benar | Logistic Regression benar |
|---|---|---|---|
| Dukacita | 16 | 16 | 16 |
| Penyemangat | 18 | 18 | 18 |
| Peresmian | 10 | 10 | 10 |
| Pernikahan | 14 | 14 | 14 |
| Romantis | 9 | 9 | 9 |
| Sidang | 27 | 27 | 27 |
| Ulang Tahun | 17 | 17 | 17 |
| Wisuda | 9 | 9 | 9 |

Laporan precision, recall, dan F1 per label ada di notebook (Bagian 5.1). Kedua model benar di semua 120 kalimat uji, sehingga data uji saja tidak bisa menentukan model terbaik. Alasan pemilihan dijelaskan di Bagian 5.4.

### 5.2 Apakah nilai 1,0 berarti overfitting?

Tidak. Overfitting artinya model menghafal data latih, sehingga nilainya tinggi di data latih tetapi turun di data yang belum pernah dilihat. Pemeriksaan di notebook (Bagian 5.2) menunjukkan:

1. Tidak ada selisih antara data latih dan data uji (keduanya 1,0).
2. Data uji berasal dari pola kalimat yang tidak pernah muncul di data latih (0 pola sama), jadi model tidak mungkin sekadar menghafal.
3. Cross-validation 5 lipatan yang dipisah per pola kalimat tetap tinggi walaupun setiap lipatan menguji pola baru: Logistic Regression rata-rata 0,974 (1,0 di empat dari lima lipatan), Naive Bayes rata-rata 0,941.

Nilai 1,0 muncul karena kalimat uji memiliki kata kunci acara yang sangat jelas, misalnya "wisudaan", "pemberkatan nikah", dan "belasungkawa". Dengan 0 kesalahan dari 120 kalimat, akurasi untuk data sejenis kemungkinan besar di atas 97,5%. Tingginya nilai ini menunjukkan data ujinya mudah, bukan model yang bermasalah. Kinerja yang lebih realistis diukur dengan kalimat manual dan uji regresi di bawah.

### 5.3 Kalimat manual, pertanyaan di luar topik, dan uji regresi

Bot memakai confidence untuk memutuskan apakah produk boleh langsung ditampilkan. Karena itu kedua model juga diuji pada 40 kalimat manual, 15 pertanyaan di luar topik (OOC), dan 38 kalimat uji regresi. Uji regresi berisi kalimat yang pernah salah pada beberapa putaran uji integrasi (misalnya "… nikahan teman saya", "… semangat ujian", "… anniversary pernikahan", "… ulang tahun toko", "… balikan", dan "… semhas"), kalimat kontrol untuk setiap label, dan kalimat bebas bergaya pelanggan.

| Ukuran (ambang terpilih masing-masing) | Naive Bayes (0,50) | Logistic Regression (0,55) |
|---|---|---|
| Kalimat manual benar | 36/40 | 39/40 |
| Benar tapi tertolak (bot bertanya ulang) | 8 | 4 |
| Pelanggan langsung dapat produk yang tepat | 28/40 | 35/40 |
| Salah tapi lolos (produk keliru tampil) | 0 | 0 |
| OOC ditolak | 14/15 | 13/15 |
| Uji regresi langsung benar | 33/38 | 36/38 |
| Confidence rata-rata saat benar | 0,70 | 0,82 |
| Log loss kalimat manual | 0,510 | 0,286 |
| Macro F1 cross-validation per pola | 0,941 | 0,974 |

### 5.4 Alasan memilih Logistic Regression

Dengan aturan pemilihan yang sama, kedua model sama aman: tidak ada tebakan salah yang lolos. Logistic Regression dipilih karena:

1. Lebih banyak kalimat manual yang ditebak benar (39 dibanding 36 dari 40).
2. Lebih jarang meminta pelanggan mengulang (4 dibanding 8 tebakan benar tertolak). Akibatnya 35 dari 40 pelanggan langsung mendapat produk yang tepat, dibanding 28 pada Naive Bayes.
3. Pada uji regresi, 36 dari 38 kalimat langsung benar, dibanding 33 pada Naive Bayes.
4. Lebih baik pada pola kalimat yang belum pernah dilihat: macro F1 cross-validation per pola 0,974 dibanding 0,941.
5. Confidence lebih tepat: lebih tinggi saat benar dan log loss lebih kecil.
6. Tebakan bisa dijelaskan lewat bobot kata per label, misalnya `pernikahan` (+7,0) dan `resepsi` (+6,5) untuk Pernikahan, serta `lamaran` (+4,7) dan `balikan` (+4,2) untuk Romantis.

Naive Bayes unggul tipis dalam menolak pertanyaan di luar topik (14 dibanding 13 dari 15). Keduanya tetap memenuhi syarat minimal 85%.

Mengapa perbedaan ini muncul. Naive Bayes menganggap setiap kata berdiri sendiri, sehingga kata yang selalu muncul bersama (misalnya "ulang" dan "tahun") dihitung sebagai dua bukti terpisah dan peluangnya mudah terdorong terlalu tinggi. Supaya pertanyaan di luar topik tetap tertolak, Naive Bayes membutuhkan smoothing yang besar (`alpha=0.5`), dan akibatnya confidence saat benar ikut turun, sehingga banyak tebakan benar jatuh di bawah ambang. Logistic Regression menyesuaikan bobot semua kata bersama-sama dan dibatasi regularisasi, sehingga confidence-nya tinggi saat kalimat jelas dan rendah saat ragu.

### 5.5 Ambang confidence: 0,55

Hasil Logistic Regression pada 40 kalimat manual dan 15 pertanyaan OOC:

| Ambang | Benar tapi tertolak | Salah tapi lolos | OOC ditolak |
|---|---|---|---|
| 0,30 | 2 | 1 | 10/15 |
| 0,40 | 3 | 0 | 11/15 |
| 0,50 | 3 | 0 | 12/15 |
| 0,55 (dipakai) | 4 | 0 | 13/15 |
| 0,60 | 5 | 0 | 14/15 |

Ambang 0,55 adalah ambang terendah yang memenuhi syarat 0 tebakan salah lolos dan minimal 85% OOC ditolak. Ambang di bawahnya membuat bot lebih jarang bertanya ulang, tetapi lebih banyak pertanyaan di luar topik yang lolos. Ambang 0,60 menolak satu OOC lagi, tetapi menambah satu tebakan benar yang tertolak.

### 5.6 Uji penolakan pertanyaan di luar topik

Model diuji dengan 15 pertanyaan di luar topik bunga (`out_of_context_questions.csv`). Pada ambang 0,55, 13 dari 15 pertanyaan ditolak. Untuk pertanyaan yang ditolak, API mengembalikan `predicted_event: null`, `fallback_used: true`, dan pesan sopan:

> Maaf kak, boleh diceritakan bunganya untuk acara apa? Misalnya wisuda, ulang tahun, atau pernikahan.

Dua pertanyaan masih lolos: "minta nomor hp pemilik toko sebelah" (Peresmian, 0,67) dan "obat sakit kepala yg ampuh apa" (Penyemangat, 0,58). Kata "toko" dan "sakit" memang kata acara, sehingga keduanya terbaca sebagai Peresmian dan Penyemangat. Backend tetap hanya menampilkan produk bunga dari katalog, sehingga dampaknya terbatas.

### 5.7 Keterbatasan

- Semua data adalah data contoh, sehingga kinerja pada chat pelanggan sungguhan perlu dipantau setelah aplikasi dipakai.
- Kata yang belum pernah dilihat model, seperti "skripsian" dan "ayang", masih salah ditebak. Confidence-nya rendah (di bawah 0,40), sehingga bot bertanya ulang dan tidak menampilkan produk yang keliru. Kata baru bisa ditambahkan lewat augmentasi, lalu model dilatih ulang.
- Kalimat yang hanya berisi satu kata acara, misalnya "lamaran" saja, confidence-nya bisa di bawah ambang sehingga bot bertanya ulang. Kalimat yang lebih lengkap, misalnya "kak mau cari buket buat lamaran", ditebak dengan yakin.
- Augmentasi dibuat dari templat, sehingga variasi kalimatnya terbatas. Beberapa kata kuncinya (kondangan, nembak cewek, valentine) juga muncul di file manual dalam kalimat yang berbeda, sehingga hasil kalimat manual sedikit lebih optimis.
- Label "semangat ujian" (Penyemangat), "ulang tahun toko/lembaga" (Peresmian), dan "hari ibu" (Ulang Tahun) adalah keputusan tim Gen AI yang sudah dikonfirmasi oleh tim Data Science.
- Model hanya mengenali 8 label acara. Pertanyaan seperti status pesanan atau keluhan tidak dikenali dan akan ditolak dengan pesan di atas.
- Anggaran tidak dibaca oleh model, melainkan oleh fungsi aturan (regex) `ambil_anggaran`. Slang angka seperti "cepek" atau "gocap" sengaja tidak dikenali karena artinya ambigu.

---

## 6. Menjalankan layanan

### 6.1 Lokal

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env, lalu isi GEMINI_API_KEY
uvicorn main:app --reload
```

Buka http://127.0.0.1:8000/docs untuk mencoba endpoint lewat Swagger.

Contoh memanggil lewat terminal:

```bash
curl -X POST http://127.0.0.1:8000/predict-need \
  -H "Content-Type: application/json" \
  -d '{"message": "kak mau cari buket buat temen wisuda budget 100rb"}'
```

### 6.2 Environment variable

| Nama | Default | Keterangan |
|---|---|---|
| `CONFIDENCE_THRESHOLD` | `0.55` | Batas confidence. Di bawah angka ini bot memakai fallback. |
| `GEMINI_API_KEY` | (kosong) | API key Gemini untuk `/generate-reply`. Wajib diisi agar Gemini dipakai. Jika kosong, `/generate-reply` memakai deskripsi produk dari database. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Nama model Gemini. |
| `GEMINI_TIMEOUT_DETIK` | `8` | Batas waktu menunggu Gemini. Jika lewat, dipakai deskripsi dari database. |
| `CACHE_JAM` | `6` | Lama teks Gemini disimpan untuk acara dan produk yang sama. |

Di laptop, variabel ini diisi di file `.env` (salin dari [`.env.example`](.env.example)). Di Render, diisi di menu Environment. API key tidak boleh ditulis di kode atau di-commit ke GitHub.

### 6.3 Deploy ke Render

Layanan FastAPI dan modelnya dikembangkan oleh tim Gen AI. Deploy ke Render dilakukan oleh tim AI Full-Stack (Irfan), yang juga menghubungkan layanan ini ke backend Express. Tim Gen AI menyiapkan kode, `requirements.txt`, dan daftar environment variable, lalu menguji URL hasil deploy.

| Bagian | Dikerjakan oleh |
|---|---|
| Model Logistic Regression, notebook, preprocessing, `/predict-need` | Charissa (Gen AI) |
| Fitur Gemini `/generate-reply`, prompt, dan uji balasan | Kokom (Gen AI) |
| Dataset kalimat pelanggan dan katalog produk | Revata (Data Science) |
| Deploy ke Render dan integrasi dengan backend Express | Irfan (AI Full-Stack) |

Langkah deploy:

1. Buat Web Service baru dari repositori ini.
2. Runtime: Python 3.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Environment: `PYTHON_VERSION=3.11.9`, `GEMINI_API_KEY`, `GEMINI_MODEL=gemini-3.5-flash-lite`, dan `CONFIDENCE_THRESHOLD=0.55`.
6. Setelah deploy, buka `https://<nama-service>.onrender.com/health`. Pastikan `model_loaded` bernilai `true`.

Server Render tier gratis "tidur" saat tidak dipakai, jadi request pertama bisa lambat. Buka `/health` beberapa menit sebelum demo.

Versi library. `model.joblib` disimpan dengan scikit-learn 1.6.1 dan NumPy 2.x. Kedua versi ini dikunci di `requirements.txt`. Jika versinya berbeda, model bisa gagal dimuat dan `/health` menampilkan `model_loaded: false`. Jika model dilatih ulang dengan versi lain, perbarui `requirements.txt`.

---

## 7. Kontrak API

Layanan ini dipanggil oleh backend Express, bukan langsung dari frontend.

Pembagian tugas:

- FastAPI: menebak acara (`predicted_event`), menghitung confidence, membaca anggaran dari teks, dan memutuskan fallback.
- Express: mencari produk yang `event_tags`-nya berisi `predicted_event`, stoknya tersedia, dan harga ≤ `max_budget`.
- FastAPI (`/generate-reply`): menulis teks untuk produk yang sudah dipilih Express. Gemini tidak memilih produk. Kontraknya ada di [`Fitur-Balasan-Gemini/README.md`](Fitur-Balasan-Gemini/README.md).

### `POST /predict-need`

Request:

| Field | Tipe | Wajib | Keterangan |
|---|---|---|---|
| `message` | string | Ya | Kalimat pelanggan, 1 sampai 500 karakter |
| `max_budget` | integer | Tidak | Anggaran dalam rupiah (≥ 0). Jika kosong, dibaca dari `message` |

```json
{ "message": "kak mau cari buket buat temen wisuda budget 100rb" }
```

Response 200, confidence cukup:

```json
{
  "status": "ok",
  "predicted_event": "Wisuda",
  "confidence": 0.83,
  "fallback_used": false,
  "max_budget": 100000,
  "message": "Rekomendasi terbaik untuk momen Wisuda."
}
```

Response 200, confidence di bawah ambang (kalimat tidak jelas atau di luar topik):

```json
{
  "status": "ok",
  "predicted_event": null,
  "confidence": 0.2,
  "fallback_used": true,
  "max_budget": null,
  "message": "Maaf kak, boleh diceritakan bunganya untuk acara apa? Misalnya wisuda, ulang tahun, atau pernikahan."
}
```

Cara backend memakai response:

- `fallback_used: false` → ambil maksimal 3 produk dengan tag acara = `predicted_event`, stok tersedia, dan harga ≤ `max_budget`. Jika `max_budget` bernilai `null`, jangan filter harga. Lalu panggil `POST /generate-reply` dengan produk tersebut.
- `fallback_used: true` → tampilkan `message` ke pelanggan, jangan tampilkan produk, dan jangan panggil `/generate-reply`.
- Jika pelanggan tidak mengisi anggaran, jangan kirim `max_budget: 0`. Angka 0 dianggap anggaran sehingga anggaran di teks diabaikan. Hapus field-nya atau kirim `null`.

Catatan untuk katalog produk (`catalog_recommendation_ready.csv` dari tim Data Science):

- `event_tags` bisa berisi beberapa acara dipisah koma (misalnya `"Romantis, Pernikahan"`). Pecah per koma sebelum dicocokkan dengan `predicted_event`.
- Katalog tidak punya stok berupa angka, hanya `stock_status` (`Ready` / `Pre-Order`).

Aturan pembacaan anggaran (`max_budget`):

| Teks pelanggan | `max_budget` |
|---|---|
| `budget 150rb` / `150 ribu` / `150k` | 150000 |
| `Rp150.000` / `budget 150000` | 150000 |
| `100-150rb` (rentang) | 150000 (batas atas) |
| `1,5 jt` / `1.5jt` | 1500000 |
| `100ribuan` / `100rb-an` / `1 jutaan` | 100000 / 1000000 |
| `seratus ribu` / `seratus ribuan` | 100000 |
| `dua ratus lima puluh ribu` | 250000 |
| `satu setengah juta` / `sejuta` | 1500000 / 1000000 |
| `wisuda 2026`, `20 tangkai`, `jam 7`, nomor HP | `null` (diabaikan) |

Angka yang ditulis dengan kata diubah menjadi angka lebih dulu (`seratus ribu` → `100000`). Angka tanpa satuan (`rb`, `ribu`, `k`, `jt`, `juta`) atau tanpa `Rp` hanya dianggap anggaran jika bernilai 10.000 sampai 100.000.000. Jika ada beberapa angka, diambil yang terbesar.

### `GET /health`

```json
{ "status": "ok", "model_loaded": true, "confidence_threshold": 0.55 }
```

### `GET /labels`

Daftar label model. Harus sama persis dengan `event_tags` produk di database.

```json
{ "labels": ["Dukacita", "Penyemangat", "Peresmian", "Pernikahan", "Romantis", "Sidang", "Ulang Tahun", "Wisuda"] }
```

### Kode error

Semua error memakai format yang sama:

```json
{ "detail": { "code": "INVALID_INPUT", "message": "Teks tidak boleh kosong atau hanya berisi simbol." } }
```

| HTTP | `code` | Kapan terjadi | Saran pesan di bot |
|---|---|---|---|
| 400 | `INVALID_INPUT` | `message` hanya berisi spasi, emoji, atau simbol | "Tulis kebutuhanmu dengan kata-kata ya, kak." |
| 422 | `INVALID_INPUT` | `message` tidak ada, kosong, lebih dari 500 karakter, atau `max_budget` bukan angka ≥ 0 | Tampilkan `detail.message` |
| 503 | `AI_UNAVAILABLE` | Model gagal dimuat | "Asisten sedang tidak tersedia, silakan lihat katalog." |

Jika layanan tidak bisa dihubungi sama sekali (timeout atau server mati), backend menampilkan: "Asisten sedang tidak tersedia, silakan lihat katalog."

---

## 8. Struktur repositori

```
.
├── main.py            # FastAPI: preprocessing, pembacaan anggaran, endpoint
├── model.joblib       # Pipeline TF-IDF + Logistic Regression
├── model.ipynb        # Notebook pelatihan, perbandingan model, dan evaluasi
├── data_augmentasi.csv  # Data latih tambahan buatan tim Gen AI
├── confusion_matrix.png # Confusion matrix data uji (dari notebook)
├── requirements.txt
├── .env.example       # Contoh isi .env (API key dikosongkan)
├── app/               # Fitur tambahan generatif (Gemini)
│   ├── balasan.py         # Endpoint /generate-reply
│   ├── gemini_reply.py    # Prompt, pemanggilan Gemini, pengecekan jawaban, cache
│   └── prompts/
│       └── balasan_rekomendasi.txt  # Prompt terstruktur
├── Fitur-Balasan-Gemini/
│   ├── README.md          # Dokumentasi fitur Gemini dan kontrak /generate-reply
│   ├── uji_balasan_gemini.ipynb  # Notebook uji (Colab)
│   └── hasil_uji/         # Hasil uji
└── README.md
```

---

## 9. Sumber data dan library

| Item | Sumber | Kegunaan |
|---|---|---|
| Dataset kalimat pelanggan berlabel | Tim Data Science A26-CS113, data contoh (simulasi chat) | Melatih dan menguji model |
| Kalimat manual dan pertanyaan OOC | Tim Data Science A26-CS113, data contoh | Memilih hyperparameter dan ambang confidence |
| Data augmentasi | Disusun tim Gen AI, data contoh | Menambah variasi data latih |
| Kamus slang | Disusun tim Gen AI | Normalisasi teks |
| Aturan pembacaan anggaran | Disusun tim Gen AI | Mengambil anggaran dari teks |
| Katalog produk (`catalog_recommendation_ready.csv`) | Tim Data Science A26-CS113, data asli toko | Data produk untuk rekomendasi dan teks Gemini |
| Prompt balasan rekomendasi | Disusun tim Gen AI | Instruksi untuk Gemini |
| [scikit-learn](https://scikit-learn.org) | Open source (BSD) | TF-IDF, Naive Bayes, Logistic Regression, metrik |
| [pandas](https://pandas.pydata.org), [NumPy](https://numpy.org) | Open source (BSD) | Pengolahan data |
| [Matplotlib](https://matplotlib.org), [seaborn](https://seaborn.pydata.org) | Open source | Visualisasi di notebook |
| [joblib](https://joblib.readthedocs.io) | Open source (BSD) | Menyimpan dan memuat model |
| [FastAPI](https://fastapi.tiangolo.com), [Uvicorn](https://www.uvicorn.org), [Pydantic](https://docs.pydantic.dev) | Open source (MIT/BSD) | REST API dan validasi input |
| [Gemini API](https://ai.google.dev) melalui [google-genai](https://pypi.org/project/google-genai/) | Google (API key gratis dari Google AI Studio) | Menulis teks deskripsi produk rekomendasi |
| [python-dotenv](https://pypi.org/project/python-dotenv/) | Open source (BSD) | Membaca API key dari file `.env` |
| Google Colab | Google | Lingkungan pelatihan |
