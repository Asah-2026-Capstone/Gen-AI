"""Pengenalan foto buket referensi dengan Gemini API (fitur generatif).

Dipakai di notebook 03_uji_fitur_foto_gemini.ipynb dan di FastAPI (/analyze-image).

Kebutuhan:
    pip install google-genai python-dotenv
    GEMINI_API_KEY di file .env (JANGAN ditulis di kode atau di-commit)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from pydantic import BaseModel, ValidationError

ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = ROOT / "app" / "prompts" / "foto_buket.txt"
ATRIBUT_PATH = ROOT / "data" / "atribut_produk.json"   # opsional, disiapkan Data Science

# Daftar nama harus SAMA dengan penulisan di data produk, agar backend bisa mencocokkan.
# Jika data/atribut_produk.json ada, isinya menggantikan daftar bawaan ini.
ATRIBUT_BAWAAN = {
    # disesuaikan dengan base_flowers / filler_flowers di catalog_recommendation_ready.csv
    "bunga": ["mawar", "matahari", "aster", "lily", "tulip", "pikok", "calimero", "suyok", "baby breath",
              "gerbera", "anggrek", "bunga lain"],   # krisan dihapus: tidak ada di katalog toko
    # disesuaikan dengan dominant_color di katalog
    "warna": ["merah", "pink", "magenta", "putih", "kuning", "ungu", "biru", "oranye", "peach", "hijau", "hitam"],
    # "gaya" = bentuk rangkaian, disesuaikan dengan kolom gaya di photo_eval_keys.csv (Revata)
    "gaya": ["buket", "buket uang", "buket snack", "bunga meja", "bunga tangkai", "papan bunga",
             "standing flower", "lainnya"],
}


class FotoBuket(BaseModel):
    is_buket: bool
    jenis_bunga: list[str]
    warna: list[str]
    gaya: str
    deskripsi: str


class KuotaHabis(Exception):
    """Kuota Gemini habis / terlalu banyak permintaan (HTTP 429)."""


class LayananGagal(Exception):
    """Gemini error, API key salah, atau output tidak valid (HTTP 503)."""


class LayananLambat(Exception):
    """Gemini melewati batas waktu (HTTP 504)."""


def muat_atribut() -> dict[str, list[str]]:
    if ATRIBUT_PATH.exists():
        data = json.loads(ATRIBUT_PATH.read_text(encoding="utf-8"))
        return {k: [s.strip().lower() for s in data.get(k, ATRIBUT_BAWAAN[k])] for k in ATRIBUT_BAWAAN}
    return ATRIBUT_BAWAAN


def susun_prompt(template: str | None = None, atribut: dict | None = None) -> str:
    atribut = atribut or muat_atribut()
    template = template if template is not None else PROMPT_PATH.read_text(encoding="utf-8")
    return template.format(
        daftar_bunga=", ".join(atribut["bunga"]),
        daftar_warna=", ".join(atribut["warna"]),
        daftar_gaya=", ".join(atribut["gaya"]),
    )


def rapikan(hasil: FotoBuket, atribut: dict | None = None) -> FotoBuket:
    """Huruf kecil, buang duplikat, dan buang nilai di luar daftar atribut."""
    atribut = atribut or muat_atribut()

    def saring(nilai, daftar, maks=None):
        out = []
        for v in nilai:
            v = v.strip().lower()
            if v in daftar and v not in out:
                out.append(v)
        return out[:maks] if maks else out

    gaya = hasil.gaya.strip().lower()
    return FotoBuket(
        is_buket=hasil.is_buket,
        jenis_bunga=saring(hasil.jenis_bunga, atribut["bunga"]) if hasil.is_buket else [],
        warna=saring(hasil.warna, atribut["warna"], maks=3) if hasil.is_buket else [],
        gaya=(gaya if gaya in atribut["gaya"] else "lainnya") if hasil.is_buket else "",
        deskripsi=hasil.deskripsi.strip(),
    )


_client = None


def _get_client(timeout_detik: int):
    global _client
    if _client is None:
        from dotenv import load_dotenv
        from google import genai
        from google.genai import types

        load_dotenv(ROOT / ".env")
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise LayananGagal("GEMINI_API_KEY belum diisi di .env")
        _client = genai.Client(api_key=api_key,
                               http_options=types.HttpOptions(timeout=timeout_detik * 1000))
    return _client


def analisis_foto(foto_bytes: bytes, mime_type: str, prompt: str | None = None,
                  model: str | None = None, timeout_detik: int = 15) -> tuple[FotoBuket, float]:
    """Kirim foto ke Gemini. Mengembalikan (hasil, waktu_detik).

    Melempar KuotaHabis, LayananLambat, atau LayananGagal jika gagal.
    """
    from google.genai import errors, types

    client = _get_client(timeout_detik)
    model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")  # cek nama model terbaru di AI Studio
    prompt = prompt or susun_prompt()

    t0 = time.time()
    try:
        resp = client.models.generate_content(
            model=model,
            contents=[types.Part.from_bytes(data=foto_bytes, mime_type=mime_type), prompt],
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=FotoBuket,
            ),
        )
    except errors.APIError as e:
        if getattr(e, "code", None) == 429:
            raise KuotaHabis(str(e)) from e
        if getattr(e, "code", None) == 504:
            raise LayananLambat(str(e)) from e
        raise LayananGagal(str(e)) from e
    except Exception as e:  # timeout jaringan, koneksi putus, dll.
        if "timeout" in type(e).__name__.lower() or "timed out" in str(e).lower():
            raise LayananLambat(str(e)) from e
        raise LayananGagal(str(e)) from e
    waktu = time.time() - t0

    hasil = getattr(resp, "parsed", None)
    if not isinstance(hasil, FotoBuket):
        try:
            hasil = FotoBuket.model_validate_json(resp.text or "")
        except ValidationError as e:
            raise LayananGagal(f"Output Gemini bukan JSON yang valid: {resp.text!r}") from e
    return rapikan(hasil), waktu
