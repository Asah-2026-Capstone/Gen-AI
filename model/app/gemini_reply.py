"""Deskripsi produk rekomendasi dengan Gemini API (fitur tambahan generatif).

Sistem hibrida:
    1. Model utama (Logistic Regression, /predict-need) menebak acara.
       Pertanyaan di luar konteks sudah dihentikan di langkah ini.
    2. Backend Express mengambil maksimal 3 produk dari database.
    3. Modul ini meminta Gemini menulis teks untuk 3 produk itu dalam SATU panggilan:
       satu kalimat pembuka + makna bunga dan alasan cocok untuk tiap produk.
       Gemini TIDAK memilih produk, hanya menulis teks.
    4. Jika Gemini gagal, lambat, atau kuota habis, dipakai deskripsi produk dari database.

Dipakai di FastAPI (/generate-reply) dan di notebook uji_balasan_gemini.ipynb.

Kebutuhan:
    pip install google-genai python-dotenv
    GEMINI_API_KEY di file .env atau environment variable
    (JANGAN ditulis di kode atau di-commit)
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = ROOT / "app" / "prompts" / "balasan_rekomendasi.txt"

# Teks cadangan jika Gemini tidak bisa dipakai. Produk tetap tampil dengan deskripsi database.
PEMBUKA_CADANGAN = "Ini rekomendasi bunga yang cocok untuk kakak:"
PEMBUKA_PRODUK_KOSONG = (
    "Maaf kak, belum ada produk yang pas dengan kebutuhan dan anggarannya. "
    "Boleh coba naikkan anggaran sedikit atau lihat katalog lengkap ya kak."
)

# Batas panjang teks dari Gemini (karakter). Teks lebih panjang dipotong di akhir kalimat.
MAKS_PEMBUKA = 200
MAKS_MAKNA = 200
MAKS_ALASAN = 350


# ---------------------------------------------------------------------------
# Bentuk data
# ---------------------------------------------------------------------------
class Produk(BaseModel):
    """Data produk yang dikirim Express (diambil dari database)."""
    id: str = Field(..., min_length=1, max_length=64, examples=["BNG-MWR-RED_01"])
    nama: str = Field(..., min_length=1, max_length=120, examples=["Buket Mawar Merah"])
    kategori: Optional[str] = Field(None, max_length=60, examples=["buket"])
    deskripsi: Optional[str] = Field(
        None, max_length=1000,
        description="Deskripsi produk dari database. Dipakai sebagai konteks dan sebagai cadangan.",
    )
    jenis_bunga: List[str] = Field(default_factory=list, examples=[["mawar", "baby breath"]])
    warna: List[str] = Field(default_factory=list, examples=[["merah", "putih"]])

    @field_validator("id", mode="before")
    @classmethod
    def id_jadi_teks(cls, v):
        return str(v) if v is not None else v   # id angka dari database diterima


class ItemAI(BaseModel):
    id: str
    makna_bunga: str
    alasan_cocok: str


class JawabanAI(BaseModel):
    """Skema JSON yang diminta dari Gemini."""
    pembuka: str
    produk: List[ItemAI]


class KuotaHabis(Exception):
    """Kuota Gemini habis / terlalu banyak permintaan (HTTP 429)."""


class LayananGagal(Exception):
    """Gemini error, API key salah, atau jawaban tidak valid."""


class LayananLambat(Exception):
    """Gemini melewati batas waktu."""


# ---------------------------------------------------------------------------
# Menyusun prompt
# ---------------------------------------------------------------------------
def format_produk(products: List[Produk]) -> str:
    baris = []
    for p in products:
        bagian = [f"id: {p.id}", f"nama: {p.nama}"]
        if p.kategori:
            bagian.append(f"kategori: {p.kategori}")
        if p.jenis_bunga:
            bagian.append("bunga: " + ", ".join(p.jenis_bunga))
        if p.warna:
            bagian.append("warna: " + ", ".join(p.warna))
        if p.deskripsi:
            bagian.append("deskripsi: " + buang_harga(" ".join(p.deskripsi.split()))[:300])
        baris.append("- " + " | ".join(bagian))
    return "\n".join(baris)


def susun_prompt(message: str, predicted_event: Optional[str], products: List[Produk],
                 template: Optional[str] = None) -> str:
    template = template if template is not None else PROMPT_PATH.read_text(encoding="utf-8")

    def aman(teks: str) -> str:   # kurung kurawal dibuang agar tidak merusak format prompt
        return teks.replace("{", "(").replace("}", ")").strip()

    return template.format(
        acara=aman(predicted_event or "tidak diketahui"),
        daftar_produk=aman(format_produk(products)),
        pesan=aman(samarkan_nominal(message)),
    )


def buang_harga(teks: str) -> str:
    """Buang info harga dari deskripsi produk database.

    Deskripsi katalog sering berisi harga, misalnya "Harga mulai Rp 50.000." atau
    "(Rp 20.000/tangkai)". Harga sudah tampil dari kolom price, jadi di teks deskripsi
    dibuang agar Gemini tidak ikut menyebut harga dan teks cadangan tetap bersih.
    Contoh: "Mawar merah melambangkan cinta (Rp 20.000/tangkai)." -> "Mawar merah melambangkan cinta."
    """
    t = samarkan_nominal(teks)
    t = re.sub(r"(?i)\s*harga (sementara |mulai (dari )?)?tertentu(/\w+)?[^.()]*\.?", "", t)
    t = re.sub(r"(?i),?\s*(biaya jasa mulai )?tertentu(/\w+)?,?", "", t)
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"\(\s*,?\s*", "(", t)
    t = re.sub(r"\s*,?\s*\)", ")", t)
    t = re.sub(r"\s+([.,])", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()


def samarkan_nominal(teks: str) -> str:
    """Ganti nominal uang di pesan pelanggan dengan kata "tertentu" sebelum dikirim ke Gemini.

    Produk sudah disaring sesuai budget oleh database, jadi Gemini tidak perlu tahu angkanya.
    Tanpa ini, Gemini sering mengulang budget di kalimat pembuka ("budget dua ratus ribu"),
    dan kalimat itu terpaksa diganti kalimat cadangan.
    Contoh: "sidang budget 200rb?" -> "sidang budget tertentu?"
    """
    return POLA_NOMINAL.sub("tertentu", teks)


# Nominal uang utuh di pesan pelanggan: "Rp400.000", "150rb", "1,5 jt", "200.000".
POLA_NOMINAL = re.compile(
    r"rp\.?\s?\d[\d.,]*(\s?(rb|ribu|k|jt|juta)\b)?"
    r"|(\d+\s?-\s?)?\d+(?:[.,]\d+)?\s?(rb|ribu|k|jt|juta)\b"
    r"|\b\d{1,3}(?:[.,]\d{3})+\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Memeriksa dan merapikan jawaban Gemini
# ---------------------------------------------------------------------------
POLA_HARGA = re.compile(
    r"(rp\.?\s?\d|\d+\s?(rb|ribu|k|jt|juta)\b|\b\d{2,3}[.,]\d{3}\b"
    r"|\b(ribu|juta|rupiah)\b)",   # juga harga yang ditulis dengan huruf, misalnya "dua ratus ribu"
    re.IGNORECASE,
)
KATA_TERLARANG = re.compile(r"\b(anda|gw|gue|lo|lu|bro)\b", re.IGNORECASE)

# Nama bunga yang dikenali untuk cek "mengarang bunga". Disesuaikan dengan katalog,
# ditambah beberapa bunga umum yang tidak dijual toko.
DAFTAR_BUNGA = [
    "mawar", "matahari", "aster", "lily", "tulip", "pikok", "calimero", "suyok", "baby breath",
    "gerbera", "anggrek", "krisan", "anyelir", "lavender", "peony", "hydrangea", "melati",
]


def bunga_asing(teks: str, bunga_produk: List[str]) -> List[str]:
    """Nama bunga yang disebut di teks tetapi tidak ada di data produk.
    Hanya dicek jika data bunga produk tersedia.

    Data bunga di katalog berupa teks bebas, misalnya
    "custom / florist's choice (aster, mawar putih, bunga suyok)" atau "bunga lily putih (1 tangkai)",
    jadi sebuah bunga dianggap ADA jika namanya muncul di mana saja dalam teks bunga produk.
    """
    if not bunga_produk:
        return []
    teks_produk = " ".join(bunga_produk).lower()
    t = teks.lower()

    def disebut(nama: str, isi: str) -> bool:
        return re.search(rf"\b{re.escape(nama)}\b", isi) is not None

    return [b for b in DAFTAR_BUNGA if disebut(b, t) and not disebut(b, teks_produk)]


def rapikan(teks: str) -> str:
    """Buang format markdown, tanda kutip pembungkus, dan spasi berlebih."""
    teks = (teks or "").replace("**", "").replace("__", "").replace("#", "")
    teks = re.sub(r"\s+", " ", teks).strip().strip('"').strip("“”").strip()
    return teks


def potong(teks: str, maks: int) -> str:
    """Potong teks panjang di akhir kalimat terakhir yang muat."""
    if len(teks) <= maks:
        return teks
    bagian = teks[:maks]
    akhir = max(bagian.rfind("."), bagian.rfind("!"), bagian.rfind("?"))
    return bagian[: akhir + 1] if akhir > 0 else bagian.rstrip() + "..."


def cek_aturan(teks: str) -> List[str]:
    """Daftar pelanggaran aturan yang bisa dicek otomatis. Kosong = aman."""
    masalah = []
    if not teks:
        masalah.append("kosong")
    if POLA_HARGA.search(teks):
        masalah.append("menyebut harga")
    if KATA_TERLARANG.search(teks):
        masalah.append("kata sapaan terlarang")
    return masalah


def deskripsi_cadangan(p: Produk) -> str:
    return buang_harga(p.deskripsi or "") or f"{p.nama}, pilihan yang cocok untuk kakak."


def item_cadangan(p: Produk) -> dict:
    return {"id": p.id, "nama": p.nama, "makna_bunga": None, "alasan_cocok": None,
            "deskripsi": deskripsi_cadangan(p), "source": "database"}


def gabungkan(jawaban: JawabanAI, products: List[Produk]) -> tuple[str, List[dict], List[str]]:
    """Mencocokkan ulang jawaban Gemini dengan produk yang dikirim.

    - Item dengan id yang tidak dikenal dibuang.
    - Produk yang tidak dijawab, atau teksnya melanggar aturan, memakai deskripsi database.
    - Teks dipotong sesuai batas panjang.
    Mengembalikan (pembuka, daftar_item, catatan_masalah).
    """
    catatan = []
    per_id = {}
    for it in jawaban.produk:
        kunci = it.id.strip()
        if kunci not in per_id:
            per_id[kunci] = it
    dikenal = {p.id for p in products}
    asing = [k for k in per_id if k not in dikenal]
    if asing:
        catatan.append(f"id tidak dikenal dibuang: {asing}")

    hasil = []
    for p in products:
        it = per_id.get(p.id)
        if it is None:
            catatan.append(f"{p.id}: tidak dijawab")
            hasil.append(item_cadangan(p))
            continue
        makna = potong(rapikan(it.makna_bunga), MAKS_MAKNA)
        alasan = potong(rapikan(it.alasan_cocok), MAKS_ALASAN)
        masalah = cek_aturan(makna) + cek_aturan(alasan)
        asing = bunga_asing(f"{makna} {alasan}", p.jenis_bunga)
        if asing:
            masalah.append(f"bunga tidak ada di produk: {asing}")
        if masalah:
            catatan.append(f"{p.id}: {masalah}")
            hasil.append(item_cadangan(p))
            continue
        hasil.append({"id": p.id, "nama": p.nama, "makna_bunga": makna, "alasan_cocok": alasan,
                      "deskripsi": f"{makna} {alasan}", "source": "gemini"})

    pembuka = potong(rapikan(jawaban.pembuka), MAKS_PEMBUKA)
    if cek_aturan(pembuka):
        catatan.append(f"pembuka: {cek_aturan(pembuka)}")
        pembuka = PEMBUKA_CADANGAN
    return pembuka, hasil, catatan


# ---------------------------------------------------------------------------
# Cache: pertanyaan yang mirip (acara + produk sama) tidak memanggil Gemini lagi
# ---------------------------------------------------------------------------
CACHE_DETIK = float(os.getenv("CACHE_JAM", "6")) * 3600
_cache: dict = {}


def kunci_cache(predicted_event: Optional[str], products: List[Produk]) -> tuple:
    return (predicted_event or "", tuple(p.id for p in products))


def ambil_cache(kunci: tuple):
    data = _cache.get(kunci)
    if data and time.time() - data[0] < CACHE_DETIK:
        return data[1]
    _cache.pop(kunci, None)
    return None


def simpan_cache(kunci: tuple, nilai) -> None:
    if len(_cache) > 1000:   # batasi memori server
        _cache.clear()
    _cache[kunci] = (time.time(), nilai)


# ---------------------------------------------------------------------------
# Memanggil Gemini
# ---------------------------------------------------------------------------
_client = None

# Gemini API menolak batas waktu di bawah 10 detik ("Minimum allowed deadline is 10s").
# Batas waktu yang lebih pendek (misalnya 8 detik) diterapkan di main.py dengan asyncio.wait_for.
MIN_TIMEOUT_API = 10

# Catatan: "thinking" TIDAK diatur. gemini-3.5-flash-lite menolak thinking_budget=0
# (400 INVALID_ARGUMENT), jadi model memakai pengaturan bawaannya.


def _get_client(timeout_detik: float):
    global _client
    if _client is None:
        from dotenv import load_dotenv
        from google import genai
        from google.genai import types

        load_dotenv(ROOT / ".env")
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise LayananGagal("GEMINI_API_KEY belum diisi")
        _client = genai.Client(api_key=api_key,
                               http_options=types.HttpOptions(
                                   timeout=int(max(timeout_detik, MIN_TIMEOUT_API) * 1000)))
    return _client


def tulis_deskripsi(message: str, predicted_event: Optional[str], products: List[Produk],
                    prompt: Optional[str] = None, model: Optional[str] = None,
                    timeout_detik: float = 10, temperature: float = 0.7) -> tuple[JawabanAI, float]:
    """Satu panggilan Gemini untuk semua produk. Mengembalikan (jawaban_mentah, waktu_detik).

    Melempar KuotaHabis, LayananLambat, atau LayananGagal jika gagal.
    Pencocokan id dan pemeriksaan aturan dilakukan oleh gabungkan().
    """
    from google.genai import errors, types

    client = _get_client(timeout_detik)
    model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")  # cek nama model di AI Studio
    prompt = prompt or susun_prompt(message, predicted_event, products)

    config = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=JawabanAI,   # Gemini dipaksa membalas JSON dengan bentuk JawabanAI
    )

    t0 = time.time()
    try:
        resp = client.models.generate_content(model=model, contents=prompt, config=config)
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

    jawaban = getattr(resp, "parsed", None)
    if not isinstance(jawaban, JawabanAI):
        try:
            jawaban = JawabanAI.model_validate_json(resp.text or "")
        except ValidationError as e:
            raise LayananGagal(f"Output Gemini bukan JSON yang valid: {resp.text!r}") from e
    return jawaban, waktu
