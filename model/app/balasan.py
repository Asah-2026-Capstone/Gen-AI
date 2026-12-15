"""[BALASAN] Endpoint /generate-reply: deskripsi produk rekomendasi dengan Gemini API.

Fitur tambahan generatif. Gemini hanya MENULIS teks untuk produk yang sudah dipilih
(model utama Logistic Regression + query database Express). Gemini tidak memilih produk.

File ini terpisah dari main.py supaya main.py milik model klasifikasi tetap bersih.
Di main.py cukup ditambah 2 baris:

    from app.balasan import router as balasan_router
    app.include_router(balasan_router)

Jika Gemini gagal, lambat, atau kuotanya habis, endpoint ini tetap membalas 200
dengan deskripsi produk dari database. Endpoint /predict-need tidak memakai Gemini,
jadi tidak terpengaruh sama sekali.
"""
import asyncio
import os
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import APIRouter
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app import gemini_reply as gr

load_dotenv()  # membaca GEMINI_API_KEY dari file .env (lokal). Di Render: Environment Variable.

router = APIRouter(tags=["Deskripsi rekomendasi (Gemini)"])

# Panjang maksimal pesan pelanggan (sama dengan /predict-need).
MAX_PANJANG_PESAN = 500
# Maksimal produk yang dikirim Express (sesuai project plan: maksimal 3).
MAKS_PRODUK = 3
# Batas waktu menunggu Gemini. Jika lewat, dipakai deskripsi produk dari database.
GEMINI_TIMEOUT_DETIK = float(os.getenv("GEMINI_TIMEOUT_DETIK", "8"))


class ReplyRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=MAX_PANJANG_PESAN,
        description="Pertanyaan asli pelanggan (sama dengan yang dikirim ke /predict-need).",
        examples=["buket buat temen wisuda budget 300rb"],
    )
    predicted_event: Optional[str] = Field(
        None, description="Hasil /predict-need (label, misalnya \"Wisuda\").", examples=["Wisuda"]
    )
    products: List[gr.Produk] = Field(
        ...,
        max_length=MAKS_PRODUK,
        description="Maksimal 3 produk hasil query database Express. Boleh list kosong.",
    )


class ReplyItem(BaseModel):
    id: str = Field(..., description="Id produk, sama dengan yang dikirim.")
    nama: str
    makna_bunga: Optional[str] = Field(..., description="1 kalimat dari Gemini. null jika memakai database.")
    alasan_cocok: Optional[str] = Field(..., description="1-2 kalimat dari Gemini. null jika memakai database.")
    deskripsi: str = Field(..., description="Teks yang ditampilkan di kartu produk (Gemini atau database).")
    source: str = Field(..., description='"gemini" atau "database".')


class ReplyResponse(BaseModel):
    status: str = Field(..., description='Selalu "ok". Endpoint ini tidak mengembalikan error Gemini.')
    pembuka: str = Field(..., description="1 kalimat pembuka yang ditampilkan di atas kartu produk.")
    produk: List[ReplyItem] = Field(..., description="Urutan sama dengan products yang dikirim.")
    source: str = Field(..., description='"gemini", "cache", atau "cadangan".')
    fallback_used: bool = Field(..., description="true jika semua teks memakai cadangan/database.")
    error_code: Optional[str] = Field(
        None,
        description="Alasan memakai cadangan, untuk log: NO_PRODUCTS, GEMINI_QUOTA_EXCEEDED, "
                    "GEMINI_TIMEOUT, GEMINI_UNAVAILABLE. null jika berhasil.",
    )
    waktu_detik: float = Field(..., description="Lama Gemini menjawab (0 jika tidak memanggil Gemini).")


def jawaban_cadangan(products: List[gr.Produk], code: str) -> dict:
    pembuka = gr.PEMBUKA_PRODUK_KOSONG if not products else gr.PEMBUKA_CADANGAN
    return {
        "status": "ok",
        "pembuka": pembuka,
        "produk": [gr.item_cadangan(p) for p in products],
        "source": "cadangan",
        "fallback_used": True,
        "error_code": code,
        "waktu_detik": 0.0,
    }


@router.post("/generate-reply", response_model=ReplyResponse)
async def generate_reply(req: ReplyRequest):
    """Menulis teks pembuka + makna bunga + alasan cocok untuk produk rekomendasi, dengan Gemini.

    Gemini hanya menulis teks. Produk dipilih oleh model utama (LR) + query database.
    Satu permintaan = satu panggilan Gemini untuk semua produk.
    Jika Gemini gagal, lambat, atau kuota habis, endpoint tetap membalas 200
    dengan deskripsi produk dari database.
    """
    if not req.products:
        return jawaban_cadangan([], "NO_PRODUCTS")

    kunci = gr.kunci_cache(req.predicted_event, req.products)
    tersimpan = gr.ambil_cache(kunci)
    if tersimpan is not None:
        return {**tersimpan, "source": "cache", "waktu_detik": 0.0}

    try:
        # tulis_deskripsi memanggil Gemini (dengan timeout). Dijalankan di thread terpisah
        # agar server tetap bisa melayani request lain selama menunggu.
        # Gemini API minimal 10 detik, jadi batas 8 detik dijaga di sini dengan wait_for.
        jawaban, waktu = await asyncio.wait_for(
            run_in_threadpool(
                gr.tulis_deskripsi, req.message, req.predicted_event, req.products,
            ),
            timeout=GEMINI_TIMEOUT_DETIK,
        )
    except asyncio.TimeoutError:
        print(f"Gemini lebih dari {GEMINI_TIMEOUT_DETIK} detik")
        return jawaban_cadangan(req.products, "GEMINI_TIMEOUT")
    except gr.KuotaHabis as e:
        print(f"Gemini kuota habis: {e}")
        return jawaban_cadangan(req.products, "GEMINI_QUOTA_EXCEEDED")
    except gr.LayananLambat as e:
        print(f"Gemini timeout: {e}")
        return jawaban_cadangan(req.products, "GEMINI_TIMEOUT")
    except gr.LayananGagal as e:
        print(f"Gemini gagal: {e}")
        return jawaban_cadangan(req.products, "GEMINI_UNAVAILABLE")

    pembuka, items, catatan = gr.gabungkan(jawaban, req.products)
    if catatan:
        print(f"Jawaban Gemini diperbaiki: {catatan}")

    semua_cadangan = all(it["source"] == "database" for it in items)
    hasil = {
        "status": "ok",
        "pembuka": pembuka,
        "produk": items,
        "source": "cadangan" if semua_cadangan else "gemini",
        "fallback_used": semua_cadangan,
        "error_code": None,
        "waktu_detik": round(waktu, 2),
    }
    if not semua_cadangan:
        gr.simpan_cache(kunci, hasil)
    return hasil
