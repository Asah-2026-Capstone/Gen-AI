"""
Layanan AI Syam Florist.

Menyajikan model klasifikasi kebutuhan pelanggan (TF-IDF + Logistic Regression)
sebagai REST API yang dipanggil oleh backend Express.

Menjalankan di laptop:
    pip install -r requirements.txt
    uvicorn main:app --reload
Lalu buka http://127.0.0.1:8000/docs untuk mencoba endpoint.
"""

import re
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 1. Muat model
# ---------------------------------------------------------------------------
# Model dimuat SEKALI saat server menyala, bukan setiap ada request.
MODEL_PATH = Path(__file__).parent / "model" / "model.joblib"

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:  # file tidak ada atau versi scikit-learn berbeda
    print(f"Gagal memuat model dari {MODEL_PATH}: {e}")
    model = None

app = FastAPI(
    title="Syam Florist AI Service",
    description="Layanan AI untuk bot asisten bunga Syam Florist.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------------------------
# data sama persis dengan fungsi clean_text dan kamus SLANG di notebook.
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


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = text.replace("/", " ")
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)       # hapus emoji dan tanda baca
    words = [SLANG.get(w, w) for w in text.split()]   # normalisasi slang
    return " ".join(words).strip()


# ---------------------------------------------------------------------------
# 3. Bentuk request dan response (kontrak API)
# ---------------------------------------------------------------------------
class NeedRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Kalimat kebutuhan pelanggan.",
        examples=["temen aku wisudaan sabtu, budget 150rb"],
    )


class NeedResponse(BaseModel):
    label: str = Field(..., description="Kebutuhan pelanggan, salah satu dari 8 label.")
    confidence: float = Field(..., description="Tingkat keyakinan model, 0 sampai 1.")


def error(status_code: int, code: str, message: str) -> HTTPException:
    """Membuat error dengan format seragam: {"detail": {"code": ..., "message": ...}}"""
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


# ---------------------------------------------------------------------------
# 4. Endpoint
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    """Mengecek apakah layanan hidup dan model berhasil dimuat."""
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/labels")
def labels():
    """Daftar label yang bisa dikeluarkan model (harus sama dengan tag acara produk)."""
    if model is None:
        raise error(503, "AI_UNAVAILABLE", "Model belum siap.")
    return {"labels": [str(c) for c in model.classes_]}


@app.post("/predict-need", response_model=NeedResponse)
def predict_need(req: NeedRequest):
    """Menebak kebutuhan pelanggan dari kalimat yang diketik."""
    if model is None:
        raise error(503, "AI_UNAVAILABLE", "Asisten sedang tidak tersedia, silakan lihat katalog.")

    cleaned = clean_text(req.text)
    if not cleaned:
        raise error(400, "INVALID_INPUT", "Teks tidak boleh kosong atau hanya berisi simbol.")

    proba = model.predict_proba([cleaned])[0]
    best = int(proba.argmax())
    return {
        "label": str(model.classes_[best]),
        "confidence": round(float(proba[best]), 2),
    }
