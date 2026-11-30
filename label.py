"""Terjemahan nama folder dataset (contoh: Apple__Rotten) dan penggabungan hasil."""

NAMA = {
    "apple": "Apel", "banana": "Pisang", "bellpepper": "Paprika", "carrot": "Wortel",
    "cucumber": "Timun", "grape": "Anggur", "guava": "Jambu biji", "jujube": "Bidara",
    "mango": "Mangga", "orange": "Jeruk", "pomegranate": "Delima", "potato": "Kentang",
    "strawberry": "Stroberi", "tomato": "Tomat",
    # Kelas tambahan yang ada di model/kelas.json
    "bittergourd": "Pare", "capsicum": "Paprika", "okra": "Okra",
}


def urai(kelas):
    """'Apple__Rotten' -> ('Apel', True)."""
    produk, _, kondisi = kelas.partition("__")
    kondisi = kondisi.strip().lower()
    if kondisi not in {"healthy", "rotten"}:
        raise ValueError(f"Nama folder kelas tidak dikenali: {kelas}")
    return NAMA.get(produk.strip().lower(), produk), kondisi == "rotten"


def simpulkan(prob, kelas):
    """Gabungkan probabilitas kelas menjadi jenis produk dan peluang busuk."""
    produk, busuk_global = {}, 0.0
    produk_busuk = {}
    for p, k in zip(prob, kelas):
        fp = float(p)
        nama, rusak = urai(k)
        produk[nama] = produk.get(nama, 0.0) + fp
        if rusak:
            busuk_global += fp
            produk_busuk[nama] = produk_busuk.get(nama, 0.0) + fp
    jenis = max(produk, key=produk.get)
    p_jenis = produk[jenis]
    busuk_jenis = produk_busuk.get(jenis, 0.0) / (p_jenis + 1e-8)
    w_cond = min(1.0, max(0.5, p_jenis * 1.25))
    busuk = w_cond * busuk_jenis + (1.0 - w_cond) * busuk_global
    rusak = busuk >= 0.5
    indeks = next((i for i, k in enumerate(kelas) if urai(k) == (jenis, rusak)), None)
    if indeks is None:
        indeks = max(range(len(kelas)), key=lambda i: prob[i])
    return {"jenis": jenis, "yakin_jenis": p_jenis, "busuk": float(busuk),
            "indeks": indeks, "top_produk": sorted(produk.items(), key=lambda x: -x[1])[:3]}
