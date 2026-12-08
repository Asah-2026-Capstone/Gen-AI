# Fitur Tambahan: Pengenalan Foto dengan Gemini

Notebook: [`uji_fitur_foto_gemini.ipynb`](uji_fitur_foto_gemini.ipynb) · Kode: [`app/gemini_vision.py`](app/gemini_vision.py)

Pelanggan dapat mengunggah foto produk bunga sebagai referensi. Layanan AI mengirim foto ke Gemini API beserta prompt terstruktur, lalu Gemini mengembalikan jenis bunga, warna, bentuk rangkaian, dan satu kalimat deskripsi dalam format JSON. Backend memakai atribut ini untuk mencari produk yang mirip di katalog. Latar belakang masalah ada di [README utama](../README.md).

- **Model:** `gemini-3.5-flash-lite`
- **Temperature:** 0.2 agar hasil konsisten
- **Format output:** JSON yang divalidasi dengan Pydantic (`response_schema`). Nilai di luar daftar atribut katalog dibuang.
- **Foto tidak disimpan** setelah diproses

## **Prompt**
Prompt lengkap: [`app/prompts/foto_buket.txt`](app/prompts/foto_buket.txt). Isinya 11 aturan, antara lain: hanya memakai nama bunga, warna, dan bentuk dari daftar katalog; menolak foto yang tidak berisi bunga; memakai penamaan toko (misalnya "aster"); dan menulis deskripsi ramah tanpa menyebut harga atau stok.

## **Format output**

```json
{
  "is_buket": true,
  "jenis_bunga": ["mawar", "lily", "baby breath"],
  "warna": ["merah", "pink", "putih"],
  "gaya": "buket",
  "deskripsi": "Buket mewah dengan kombinasi mawar merah dan lily pink, elegan banget kak."
}
```

`is_buket` bernilai `true` untuk semua produk bunga (buket, bunga tangkai, bunga meja, papan bunga, standing flower, buket uang, dan buket snack), serta `false` untuk foto yang tidak berisi bunga.

## **Hasil uji**
Uji dilakukan pada 26 foto: 24 foto produk bunga dan 2 foto bukan bunga (aksesoris). Kunci jawaban disusun oleh tim Data Science.

| Aspek | Prompt v1 | Prompt v2 (dipakai) |
|---|---|---|
| Bunga utama (menurut kunci) disebut Gemini | 16/24 (66,7%) | 22/24 (91,7%) |
| Recall semua bunga | 59,5% | 74,7% |
| Warna dominan (menurut kunci) disebut Gemini | 19/24 (79,2%) | 22/24 (91,7%) |
| Bentuk rangkaian benar | 19/24 (79,2%) | 23/24 (95,8%) |
| Produk bunga vs bukan bunga benar | 88,5% | 26/26 (100%) |
| Rata-rata waktu respons | 3,04 detik | 2,35 detik |

"Disebut" artinya bunga atau warna pertama di kunci muncul di jawaban Gemini, tidak harus di urutan pertama.

Detail per foto: [`hasil_uji/uji_foto_20_v2.csv`](hasil_uji/uji_foto_20_v2.csv)

**Perubahan dari v1 ke v2.** Kesalahan pada v1 berasal dari empat pola:
- foto bunga setangkai ditolak karena dianggap bukan buket;
- bunga yang di toko disebut "aster" dijawab "krisan";
- buket snack dijawab tanpa bunga;
- warna ungu dan magenta tertukar.

Prompt v2 menambahkan satu aturan untuk setiap pola tersebut (aturan 8–11). Setelah pengujian, `krisan` juga dihapus dari daftar nama bunga karena tidak ada di katalog toko.

**Keterbatasan.** Jumlah foto uji masih sedikit, dan aturan v2 disusun dari kesalahan pada foto uji yang sama, sehingga nilai v2 kemungkinan lebih tinggi daripada kinerja pada foto baru. Warna ungu muda kadang terbaca pink karena pencahayaan foto. Gemini versi gratis juga kadang menolak permintaan saat server ramai (error 503). Kondisi ini ditangani di API sebagai layanan tidak tersedia dan bot meminta pelanggan mencoba lagi.

## **Isi folder**

| File | Isi |
|---|---|
| `uji_fitur_foto_gemini.ipynb` | Notebook uji: coba 1 foto, uji semua foto, penilaian, perbandingan prompt v1 dan v2 |
| `app/gemini_vision.py` | Fungsi pengirim foto ke Gemini, validasi JSON, dan penanganan error |
| `app/prompts/foto_buket.txt` | Prompt v2 yang dipakai |
| `hasil_uji/` | Ringkasan dan nilai per foto untuk v1 dan v2 |

API key Gemini disimpan di file `.env` (variabel `GEMINI_API_KEY`) dan tidak disimpan di repository.
