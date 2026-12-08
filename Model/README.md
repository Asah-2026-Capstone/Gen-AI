# Syam Florist AI Service

Layanan AI untuk **bot asisten bunga** di website Syam Florist (Capstone Asah 2026, tim A26-CS113). Layanan ini mengenali kebutuhan (acara) dari kalimat pelanggan dan membaca anggarannya. Contohnya, "kak mau cari buket buat temen wisuda budget 100rb" dikenali sebagai **Wisuda** dengan anggaran **Rp100.000**. Backend Express lalu mengambil produk yang tag acaranya sama, stoknya tersedia, dan harganya sesuai anggaran.

- Model: TF-IDF + Logistic Regression (scikit-learn), dilatih oleh tim Gen AI dari dataset tim Data Science.
- Serving: FastAPI ([`main.py`](main.py)), dengan dokumentasi Swagger di `/docs`.
- Notebook pelatihan: [`model.ipynb`](model.ipynb).
- File model: [`model.joblib`](model.joblib). Salinan di Google Drive: **(isi tautan Google Drive, akses lihat dan unduh)**.

---

## 1. Masalah dan pengguna sasaran

**UMKM.** Syam Florist adalah toko buket bunga di Depok. Toko ini menjual buket bunga, buket uang, karangan bunga papan, standing flower, dan dekorasi acara.

**Masalah.** Pelanggan sulit menemukan produk yang sesuai dengan acara dan anggarannya tanpa bertanya ke admin lewat WhatsApp. Admin harus membaca dan menjawab pesan satu per satu. Saat musim sidang dan wisuda, atau saat pemilik sedang mengerjakan dekorasi di luar toko, pelanggan menunggu lama.

**Cara penanganan sebelumnya.** Semua pertanyaan produk dan harga dijawab manual oleh admin lewat WhatsApp.

**Pengguna sasaran.** Pelanggan yang ingin membeli bunga untuk acara tertentu, tanpa harus menunggu balasan admin.

**Peran model.** Model mengubah kalimat bebas pelanggan menjadi salah satu dari 8 label acara. Label ini sama dengan tag acara produk di database. Jika model belum yakin, bot meminta pelanggan memperjelas kebutuhannya.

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

Seluruh dataset disiapkan oleh tim Data Science dan berlabel **data contoh**. Kalimat dibuat dari simulasi chat pelanggan (WhatsApp dan Instagram DM), bukan chat asli, sehingga tidak memuat data pribadi.

| File | Isi | Jumlah |
|---|---|---|
| `teks_train.csv` | Data latih | 543 kalimat |
| `teks_val.csv` | Data validasi (memilih hyperparameter) | 125 kalimat |
| `teks_test.csv` | Data uji (hanya dipakai sekali di akhir) | 120 kalimat |
| `intent_eval_manual.csv` | Kalimat bergaya pelanggan sungguhan, untuk uji ambang | 41 kalimat |
| `out_of_context_questions.csv` | Pertanyaan di luar topik bunga (OOC) | 15 pertanyaan |

Kolom yang dipakai: `raw_text` (input model), `label` (target), dan `template_group` (cek kebocoran).

**Pencegahan kebocoran data.** Kalimat dibuat dari beberapa pola (`template_group`). Ketiga split dicek dan tidak ada pola, teks, atau ID yang sama di antara train, val, dan test. Jadi data uji benar-benar belum pernah dilihat model.

**Keseimbangan kelas.** Total per label seimbang (96 sampai 100 kalimat). Namun pembagian dari tim Data Science menaruh 52 kalimat Dukacita di data validasi, sehingga data latih hanya berisi 32 kalimat Dukacita, sedangkan label lain 62 sampai 85. Penanganannya:

1. Logistic Regression dicoba dengan `class_weight="balanced"`, yang memberi bobot lebih pada label yang datanya sedikit. Konfigurasi terbaik memakai opsi ini.
2. Model final dilatih ulang dengan gabungan data latih dan validasi, sehingga jumlah Dukacita kembali setara dengan label lain.

---

## 3. Preprocessing

Preprocessing yang sama dipakai saat pelatihan (notebook) dan saat serving (fungsi `clean_text` dan kamus `SLANG` di [`main.py`](main.py)). Tahapannya:

1. Mengubah semua huruf menjadi huruf kecil.
2. Mengganti `/` dengan spasi, lalu menghapus emoji dan tanda baca.
3. Menormalkan slang dan singkatan dengan kamus buatan tim, misalnya `utk` → `untuk`, `bwt` → `buat`, `ultah` → `ulang tahun`.
4. Merapikan spasi berlebih.

Stopword tidak dihapus. TF-IDF sudah memberi bobot rendah pada kata umum, dan pada kalimat pendek penghapusan stopword berisiko membuang kata yang bermakna (misalnya "tidak"). Stemming juga tidak dipakai agar fungsi preprocessing di FastAPI tetap ringan dan sama persis dengan notebook.

Hasil preprocessing tim Gen AI 98,7% sama persis dengan kolom `clean_text` buatan tim Data Science.

**Konsistensi label.** Label di file evaluasi belum seragam, misalnya `wisuda`, `Wisuda`, dan `Peresmian ` (spasi di belakang). Semua label dirapikan ke 8 nama resmi sebelum evaluasi. Tanpa langkah ini, akurasi pada kalimat manual terlihat hanya sekitar 51% karena `wisuda` dianggap berbeda dari `Wisuda`.

---

## 4. Model dan tuning

Dua model dibandingkan. Keduanya dibungkus dalam `Pipeline` scikit-learn: TF-IDF lalu classifier.

- **Naive Bayes (MultinomialNB):** menghitung peluang setiap kata muncul di setiap label.
- **Logistic Regression:** memberi bobot pada setiap kata untuk setiap label, lalu belajar langsung memisahkan label.

Hyperparameter dipilih dengan grid search manual pada **data validasi**, bukan data uji:

| Model | Hyperparameter yang dicoba | Terbaik |
|---|---|---|
| Naive Bayes | `alpha` = 0,01 / 0,1 / 0,5 / 1,0; `ngram_range` = (1,1) / (1,2) | `alpha=0.01`, `ngram=(1,2)` |
| Logistic Regression | `C` = 0,1 / 1 / 10 / 100; `ngram_range` = (1,1) / (1,2); `class_weight` = None / balanced | `C=100`, `ngram=(1,2)`, `class_weight="balanced"` |

Karena banyak kombinasi mendapat macro F1 1,0 di data validasi, kombinasi yang seri dipilih berdasarkan rata-rata confidence tertinggi. Confidence yang terlalu rendah membuat bot terus bertanya ulang walaupun tebakannya benar.

**Pengaruh tuning (data validasi):**

| Model | Versi | Accuracy | Macro F1 | Rata-rata confidence |
|---|---|---|---|---|
| Naive Bayes | Tanpa tuning | 0,912 | 0,936 | 0,536 |
| Naive Bayes | Dengan tuning | 1,000 | 1,000 | 1,000 |
| Logistic Regression | Tanpa tuning | 0,968 | 0,964 | 0,440 |
| Logistic Regression | Dengan tuning | 1,000 | 1,000 | 0,885 |

Tuning menaikkan macro F1 kedua model menjadi 1,0. Pada Logistic Regression, tuning juga menaikkan rata-rata confidence dari 0,44 menjadi 0,885, sehingga ambang confidence bisa dipakai tanpa terlalu sering menolak tebakan yang benar.

---

## 5. Evaluasi dan pemilihan model

### 5.1 Data uji

| Model | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes | 1,000 | 1,000 |
| Logistic Regression | 1,000 | 1,000 |

Confusion matrix dan laporan per label ada di notebook (Bagian 5.2 dan 5.3). Kedua model benar di semua 120 kalimat uji, sehingga data uji saja **tidak bisa** menentukan model terbaik.

### 5.2 Kalimat bergaya pelanggan sungguhan dan pertanyaan di luar topik

Bot memakai **confidence** untuk memutuskan apakah produk boleh langsung ditampilkan. Karena itu kedua model juga diuji pada 41 kalimat manual dan 15 pertanyaan di luar topik.

| Ukuran | Naive Bayes | Logistic Regression |
|---|---|---|
| Akurasi kalimat manual | 78% | 83% |
| Rata-rata confidence saat benar | 0,95 | 0,72 |
| Rata-rata confidence saat salah | 0,63 | 0,36 |
| Rata-rata confidence pada OOC | 0,56 | 0,31 |
| Salah tapi lolos (ambang 0,40) | 7 | 2 |
| OOC ditolak (ambang 0,40) | 6/15 | 13/15 |
| Log loss kalimat manual | 0,595 | 0,609 |

### 5.3 Alasan memilih Logistic Regression

1. **Lebih aman bagi pelanggan.** Pada ambang 0,40, Logistic Regression hanya 2 kali "salah tapi lolos", yaitu menampilkan produk yang keliru. Naive Bayes 7 kali.
2. **Lebih bisa menolak pertanyaan di luar topik.** Logistic Regression menolak 13 dari 15 pertanyaan OOC, Naive Bayes hanya 6 dari 15.
3. **Confidence lebih bisa dipakai untuk ambang.** Confidence Logistic Regression saat salah (0,36) dan pada OOC (0,31) berada di bawah ambang, sedangkan Naive Bayes tetap tinggi (0,63 dan 0,56).
4. **Tebakan bisa dijelaskan.** Bobot Logistic Regression bisa dibaca per label, misalnya `sidang` (+6,2) untuk Sidang dan `pernikahan` (+5,6) untuk Pernikahan.

**Mengapa perbedaan ini muncul.** Naive Bayes menganggap setiap kata berdiri sendiri. Dengan `ngram_range=(1,2)`, frasa "sidang skripsi" menghasilkan fitur `sidang`, `skripsi`, dan `sidang skripsi`, sehingga bukti yang sama dihitung berulang. Ditambah `alpha=0.01`, peluangnya terdorong ke dekat 0 atau 1 (rata-rata confidence di validasi 0,9997). Logistic Regression menyesuaikan bobot semua kata bersama-sama dan dibatasi regularisasi, sehingga confidence-nya lebih bisa membedakan tebakan yang yakin dan yang ragu.

**Catatan log loss.** Log loss kedua model hampir sama (Naive Bayes 0,595, Logistic Regression 0,609), sehingga tidak dipakai sebagai alasan pemilihan.

### 5.4 Ambang confidence: 0,40

| Ambang | Benar & lolos | Benar tapi tertolak | Salah tapi lolos | OOC ditolak |
|---|---|---|---|---|
| 0,30 | 33 | 1 | 5 | 9/15 |
| 0,35 | 30 | 4 | 4 | 11/15 |
| **0,40** | **30** | **4** | **2** | **13/15** |
| 0,45 | 28 | 6 | 1 | 13/15 |
| 0,50 | 28 | 6 | 0 | 14/15 |

*(Logistic Regression, 41 kalimat manual dan 15 pertanyaan OOC.)*

Dibanding 0,30, ambang 0,40 menurunkan "salah tapi lolos" dari 5 menjadi 2 dan menaikkan OOC yang ditolak dari 9 menjadi 13, dengan biaya 3 tebakan benar tambahan ikut tertolak. Biaya ini diterima, karena tebakan yang tertolak hanya membuat bot bertanya ulang, sedangkan tebakan salah yang lolos langsung menampilkan produk yang keliru. Ambang 0,50 lebih aman, tetapi menolak 6 tebakan benar.

### 5.5 Uji penolakan pertanyaan di luar topik

Model diuji dengan 15 pertanyaan di luar topik bunga (`out_of_context_questions.csv`). Pada ambang 0,40, 13 dari 15 pertanyaan ditolak. Untuk pertanyaan yang ditolak, API mengembalikan `predicted_event: null`, `fallback_used: true`, dan pesan sopan:

> Maaf kak, boleh diceritakan bunganya untuk acara apa? Misalnya wisuda, ulang tahun, atau pernikahan.

Dua pertanyaan OOC masih lolos dengan label acara. Backend tetap membatasi hasil dengan tag acara, stok, dan anggaran, sehingga produk yang tampil tetap produk bunga dari katalog.

### 5.6 Keterbatasan

- Data latih adalah data contoh dengan kata kunci yang jelas. Nilai 1,0 pada data uji lebih tinggi daripada kinerja pada chat pelanggan sungguhan (83% pada kalimat manual).
- Model belum mengenal kata baru di luar data latih, seperti "skripsian" atau "ayang".
- Model hanya mengenali 8 label acara. Pertanyaan seperti status pesanan atau keluhan tidak dikenali dan akan ditolak dengan pesan di atas.
- Anggaran tidak dibaca oleh model, melainkan oleh fungsi aturan (regex) `ambil_anggaran`. Penulisan yang tidak umum, misalnya "seratus ribu", belum dikenali.

---

## 6. Menjalankan layanan

### 6.1 Lokal

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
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
| `CONFIDENCE_THRESHOLD` | `0.40` | Batas confidence. Di bawah angka ini bot memakai fallback. |

### 6.3 Deploy ke Render

1. Buat **Web Service** baru dari repositori ini.
2. Runtime: Python 3.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Setelah deploy, buka `https://<nama-service>.onrender.com/health`. Pastikan `model_loaded` bernilai `true`.

Server Render tier gratis "tidur" saat tidak dipakai, jadi request pertama bisa lambat. Buka `/health` beberapa menit sebelum demo.

**Versi library.** `model.joblib` disimpan dengan scikit-learn 1.6.1 dan NumPy 2.x. Kedua versi ini dikunci di `requirements.txt`. Jika versinya berbeda, model bisa gagal dimuat dan `/health` menampilkan `model_loaded: false`. Jika model dilatih ulang dengan versi lain, perbarui `requirements.txt`.

---

## 7. Kontrak API

Layanan ini dipanggil oleh **backend Express**, bukan langsung dari frontend.

Pembagian tugas:

- **FastAPI:** menebak acara (`predicted_event`), menghitung confidence, membaca anggaran dari teks, dan memutuskan fallback.
- **Express:** mencari produk dengan `event_tags = predicted_event`, stok > 0, dan harga ≤ `max_budget`.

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
  "confidence": 0.71,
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
  "confidence": 0.19,
  "fallback_used": true,
  "max_budget": null,
  "message": "Maaf kak, boleh diceritakan bunganya untuk acara apa? Misalnya wisuda, ulang tahun, atau pernikahan."
}
```

Cara backend memakai response:

- `fallback_used: false` → ambil maksimal 3 produk dengan tag acara = `predicted_event`, stok > 0, dan harga ≤ `max_budget`. Jika `max_budget` bernilai `null`, jangan filter harga.
- `fallback_used: true` → tampilkan `message` ke pelanggan, jangan tampilkan produk.

**Aturan pembacaan anggaran (`max_budget`):**

| Teks pelanggan | `max_budget` |
|---|---|
| `budget 150rb` / `150 ribu` / `150k` | 150000 |
| `Rp150.000` / `budget 150000` | 150000 |
| `100-150rb` (rentang) | 150000 (batas atas) |
| `1,5 jt` / `1.5jt` | 1500000 |
| `wisuda 2026`, `20 tangkai`, `jam 7`, nomor HP | `null` (diabaikan) |

Angka tanpa satuan (`rb`, `ribu`, `k`, `jt`, `juta`) atau tanpa `Rp` hanya dianggap anggaran jika bernilai 10.000 sampai 100.000.000. Jika ada beberapa angka, diambil yang terbesar.

### `GET /health`

```json
{ "status": "ok", "model_loaded": true, "confidence_threshold": 0.4 }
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
├── model.ipynb        # Notebook pelatihan dan evaluasi
├── requirements.txt
└── README.md
```

---

## 9. Sumber data dan library

| Item | Sumber | Kegunaan |
|---|---|---|
| Dataset kalimat pelanggan berlabel | Tim Data Science A26-CS113, data contoh (simulasi chat) | Melatih dan menguji model |
| Kalimat manual dan pertanyaan OOC | Tim Data Science A26-CS113, data contoh | Memilih ambang confidence |
| Kamus slang | Disusun tim Gen AI | Normalisasi teks |
| Aturan pembacaan anggaran | Disusun tim Gen AI | Mengambil anggaran dari teks |
| [scikit-learn](https://scikit-learn.org) | Open source (BSD) | TF-IDF, Naive Bayes, Logistic Regression, metrik |
| [pandas](https://pandas.pydata.org), [NumPy](https://numpy.org) | Open source (BSD) | Pengolahan data |
| [Matplotlib](https://matplotlib.org), [seaborn](https://seaborn.pydata.org) | Open source | Visualisasi di notebook |
| [joblib](https://joblib.readthedocs.io) | Open source (BSD) | Menyimpan dan memuat model |
| [FastAPI](https://fastapi.tiangolo.com), [Uvicorn](https://www.uvicorn.org), [Pydantic](https://docs.pydantic.dev) | Open source (MIT/BSD) | REST API dan validasi input |
| Google Colab | Google | Lingkungan pelatihan |
