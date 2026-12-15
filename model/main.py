"""
Layanan AI Syam Florist.

Menyajikan model klasifikasi kebutuhan pelanggan (TF-IDF + Logistic Regression)
sebagai REST API yang dipanggil oleh backend Express.

Pembagian tugas:
- FastAPI (file ini): menebak acara (predicted_event), menghitung confidence,
  mengambil angka anggaran dari teks, dan memutuskan fallback.
- Express: mencari produk di database dengan event_tags = predicted_event,
  stok > 0, dan harga <= max_budget.

Menjalankan di laptop:
    pip install -r requirements.txt
    uvicorn main:app --reload
Lalu buka http://127.0.0.1:8000/docs untuk mencoba endpoint.
"""

import os
import re
from pathlib import Path
from typing import Optional

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 1. Pengaturan
# ---------------------------------------------------------------------------
# File model ada di folder yang sama dengan main.py.
MODEL_PATH = Path(__file__).parent / "model.joblib"

# Batas confidence. Di bawah angka ini bot tidak menampilkan produk dan
# meminta pelanggan memperjelas kebutuhannya (fallback).
# Nilai 0,55 dipilih di model.ipynb (Bagian 4), dari uji 40 kalimat manual dan
# 15 pertanyaan di luar konteks. Angka yang sama dipakai di notebook dan README.
# Bisa diubah lewat environment variable CONFIDENCE_THRESHOLD di Render.
BATAS_CONFIDENCE = float(os.getenv("CONFIDENCE_THRESHOLD", "0.55"))

# Panjang maksimal pesan pelanggan.
MAX_PANJANG_PESAN = 500

# Angka tanpa satuan (tanpa "rb", "jt", atau "Rp") hanya dianggap anggaran
# jika berada di rentang ini. Tujuannya agar tahun ("wisuda 2026") dan
# nomor HP tidak terbaca sebagai anggaran.
ANGGARAN_MIN_TANPA_SATUAN = 10_000
ANGGARAN_MAX_TANPA_SATUAN = 100_000_000

PESAN_FALLBACK = (
    "Maaf kak, boleh diceritakan bunganya untuk acara apa? "
    "Misalnya wisuda, ulang tahun, atau pernikahan."
)

# ---------------------------------------------------------------------------
# 2. Muat model
# ---------------------------------------------------------------------------
# Model dimuat SEKALI saat server menyala, bukan setiap ada request.
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:  # file tidak ada atau versi scikit-learn/numpy berbeda
    print(f"Gagal memuat model dari {MODEL_PATH}: {e}")
    model = None

app = FastAPI(
    title="Syam Florist AI Service",
    description="Layanan AI untuk bot asisten bunga Syam Florist.",
    version="2.0.0",
)

# ---------------------------------------------------------------------------
# 3. Preprocessing
# ---------------------------------------------------------------------------
# HARUS sama persis dengan SLANG, KATA_UMUM, dan clean_text di model.ipynb (Bagian 3.3).
# Kalau salah satunya diubah, model dilatih ulang dan bagian ini disalin ulang.
SLANG = {
    "yg": "yang", "utk": "untuk", "min": "admin", "bwt": "buat", "sy": "saya",
    "pake": "pakai", "temen": "teman", "g": "tidak", "gk": "tidak", "ga": "tidak",
    "gak": "tidak", "nggak": "tidak", "sm": "sama", "lg": "lagi", "hr": "hari",
    "dr": "dari", "abis": "habis", "sblm": "sebelum", "dpt": "dapat", "dpn": "depan",
    "spya": "supaya", "malem": "malam", "lbh": "lebih", "krn": "karena",
    "sktr": "sekitar", "kl": "kalau", "klo": "kalau", "tp": "tapi", "dgn": "dengan",
    "jg": "juga", "bgt": "banget", "cepet": "cepat", "jgn": "jangan", "org": "orang",
    "nanya2": "tanya-tanya", "brp": "berapa", "kyk": "kayak", "bsk": "besok",
    "scr": "secara", "misi": "permisi", "msh": "masih", "trs": "terus",
    "ngucapin": "mengucapkan", "hrs": "harus", "jd": "jadi", "gmn": "gimana",
    "bwh": "bawah", "ultah": "ulang tahun", "makasih": "terima kasih",
}
# Variasi ejaan yang ditemukan saat uji integrasi.
SLANG.update({
    "valetine": "valentine", "valentin": "valentine", "cewe": "cewek", "cowo": "cowok",
    "nikahan": "pernikahan", "kawinan": "pernikahan", "anniv": "anniversary",
    "semhas": "seminar hasil", "sempro": "seminar proposal",
})

# Kata yang muncul di semua acara dan tidak menunjukkan acara apa pun.
# Dihapus karena membuat model condong ke Wisuda (model.ipynb Bagian 3.2).
# "tidak" sengaja tidak dimasukkan karena bisa mengubah makna.
KATA_UMUM = {
    "kak", "kakak", "admin", "halo", "hai", "permisi", "mau", "cari", "pesan", "beli",
    "saya", "aku", "gw", "gue", "buat", "untuk", "ada", "dong", "ya", "yang", "nya",
    "buket", "bunga", "budget", "harga",
}


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = text.replace("/", " ")
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)                       # hapus emoji dan tanda baca
    words = " ".join(SLANG.get(w, w) for w in text.split()).split()  # normalisasi slang
    words = [w for w in words if w not in KATA_UMUM]                  # hapus kata umum
    return " ".join(words).strip()


# Kata bilangan untuk membaca anggaran yang ditulis dengan huruf, misalnya "seratus ribu".
KATA_DASAR = {"nol": 0, "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5,
              "enam": 6, "tujuh": 7, "delapan": 8, "sembilan": 9, "setengah": 0.5}
KATA_GABUNGAN = {"sepuluh": 10, "sebelas": 11, "seratus": 100}
KATA_PENGALI = {"belas", "puluh", "ratus", "ribu", "juta", "seribu", "sejuta"}
_SEMUA_KATA = sorted(list(KATA_DASAR) + list(KATA_GABUNGAN) + list(KATA_PENGALI), key=len, reverse=True)
# Frasa harus diawali kata angka (bukan "ribu"/"juta" saja), supaya "100 ribu" tetap dibaca regex angka di bawah.
_KATA_AWAL = sorted(list(KATA_DASAR) + list(KATA_GABUNGAN) + ["seribu", "sejuta"], key=len, reverse=True)
POLA_KATA_BILANGAN = re.compile(r"\b(?:%s)(?:\s+(?:%s))*\b" % ("|".join(_KATA_AWAL), "|".join(_SEMUA_KATA)))


def _hitung_kata_bilangan(frasa: str) -> str:
    """'dua ratus lima puluh ribu' -> '250000', 'satu setengah juta' -> '1500000'."""
    total, kelompok, terakhir = 0, 0, 0
    for w in frasa.split():
        if w in KATA_DASAR:
            terakhir += KATA_DASAR[w]
        elif w in KATA_GABUNGAN:
            kelompok += KATA_GABUNGAN[w]
        elif w == "belas":
            kelompok += terakhir + 10
            terakhir = 0
        elif w == "puluh":
            kelompok += terakhir * 10
            terakhir = 0
        elif w == "ratus":
            kelompok += terakhir * 100
            terakhir = 0
        elif w in ("ribu", "seribu"):
            total += ((kelompok + terakhir) or 1) * 1_000
            kelompok, terakhir = 0, 0
        elif w in ("juta", "sejuta"):
            total += ((kelompok + terakhir) or 1) * 1_000_000
            kelompok, terakhir = 0, 0
    return str(int(total + kelompok + terakhir))


def ambil_anggaran(text: str) -> Optional[int]:
    """
    Mengambil angka anggaran dari teks pelanggan.
    Contoh: "150rb" -> 150000, "100-150rb" -> 150000, "1,5 jt" atau "1.5jt" -> 1500000,
    "Rp150.000" -> 150000, "budget 150000" -> 150000, "100ribuan" -> 100000,
    "seratus ribu" -> 100000, "satu setengah juta" -> 1500000.
    Angka tanpa satuan di luar rentang 10.000 - 100.000.000 diabaikan, misalnya
    "jam 7", "20 tangkai", "wisuda 2026", atau nomor HP.
    Jika ada rentang atau beberapa angka, diambil yang terbesar.
    """
    t = str(text).lower()
    t = POLA_KATA_BILANGAN.sub(lambda m: _hitung_kata_bilangan(m.group()), t)  # seratus ribu -> 100000
    t = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", t)                              # 150.000 -> 150000
    kandidat = []
    for m in re.finditer(r"(rp\s*)?(\d+(?:[.,]\d+)?)\s*(rb|ribu|k|jt|juta)?(?:an)?\b", t):
        rp, angka, satuan = m.groups()
        nilai = float(angka.replace(",", "."))
        if satuan in ("rb", "ribu", "k"):
            nilai *= 1_000
        elif satuan in ("jt", "juta"):
            nilai *= 1_000_000
        elif not rp and not (ANGGARAN_MIN_TANPA_SATUAN <= nilai <= ANGGARAN_MAX_TANPA_SATUAN):
            continue
        kandidat.append(int(nilai))
    return max(kandidat) if kandidat else None


# ---------------------------------------------------------------------------
# 4. Bentuk request dan response (kontrak API)
# ---------------------------------------------------------------------------
class NeedRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=MAX_PANJANG_PESAN,
        description="Kalimat kebutuhan pelanggan, 1 sampai 500 karakter.",
        examples=["kak mau cari buket buat temen wisuda budget 100rb"],
    )
    max_budget: Optional[int] = Field(
        None,
        ge=0,
        description="Anggaran maksimal dalam rupiah. Jika kosong, diambil dari teks.",
    )


class NeedResponse(BaseModel):
    status: str = Field(..., description='Selalu "ok" jika permintaan berhasil diproses.')
    predicted_event: Optional[str] = Field(
        ..., description="Acara hasil tebakan, salah satu dari 8 label. null jika fallback."
    )
    confidence: float = Field(..., description="Tingkat keyakinan model, 0 sampai 1.")
    fallback_used: bool = Field(
        ..., description="true jika confidence di bawah batas, sehingga bot bertanya ulang."
    )
    max_budget: Optional[int] = Field(..., description="Anggaran maksimal dalam rupiah, atau null.")
    message: str = Field(..., description="Pesan yang bisa langsung ditampilkan bot.")


def error(status_code: int, code: str, message: str) -> HTTPException:
    """Membuat error dengan format seragam: {"detail": {"code": ..., "message": ...}}"""
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


@app.exception_handler(RequestValidationError)
async def validasi_gagal(request: Request, exc: RequestValidationError):
    """Menyamakan format error validasi Pydantic (422) dengan error lain."""
    return JSONResponse(
        status_code=422,
        content={"detail": {
            "code": "INVALID_INPUT",
            "message": "Field message wajib diisi (1-500 karakter) dan max_budget harus angka >= 0.",
        }},
    )


# ---------------------------------------------------------------------------
# 5. Endpoint
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    """Mengecek apakah layanan hidup dan model berhasil dimuat."""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "confidence_threshold": BATAS_CONFIDENCE,
    }


@app.get("/labels")
def labels():
    """Daftar label yang bisa dikeluarkan model (harus sama dengan event_tags produk)."""
    if model is None:
        raise error(503, "AI_UNAVAILABLE", "Model belum siap.")
    return {"labels": [str(c) for c in model.classes_]}


@app.post("/predict-need", response_model=NeedResponse)
def predict_need(req: NeedRequest):
    """Menebak kebutuhan (acara) pelanggan dari kalimat yang diketik."""
    if model is None:
        raise error(503, "AI_UNAVAILABLE", "Asisten sedang tidak tersedia, silakan lihat katalog.")

    if not re.search(r"[a-z0-9]", req.message.lower()):
        raise error(400, "INVALID_INPUT", "Teks tidak boleh kosong atau hanya berisi simbol.")
    cleaned = clean_text(req.message)

    budget = req.max_budget if req.max_budget is not None else ambil_anggaran(req.message)

    proba = model.predict_proba([cleaned])[0]
    best = int(proba.argmax())
    raw_conf = float(proba[best])
    confidence = round(raw_conf, 2)   # dibulatkan hanya untuk ditampilkan
    event = str(model.classes_[best])

    # Bandingkan nilai asli, bukan hasil pembulatan (0,545 tidak boleh lolos ambang 0,55).
    # Kalimat yang isinya hanya kata umum (misalnya "kak mau cari buket") juga fallback.
    if not cleaned or raw_conf < BATAS_CONFIDENCE:
        return {
            "status": "ok",
            "predicted_event": None,
            "confidence": confidence,
            "fallback_used": True,
            "max_budget": budget,
            "message": PESAN_FALLBACK,
        }

    return {
        "status": "ok",
        "predicted_event": event,
        "confidence": confidence,
        "fallback_used": False,
        "max_budget": budget,
        "message": f"Rekomendasi terbaik untuk momen {event}.",
    }


# ---------------------------------------------------------------------------
# 6. [BALASAN] Fitur tambahan generatif: /generate-reply (Gemini)
# ---------------------------------------------------------------------------
# Kodenya ada di app/balasan.py. Bagian ini tidak mengubah /predict-need.
from app.balasan import router as balasan_router  # noqa: E402

app.include_router(balasan_router)
