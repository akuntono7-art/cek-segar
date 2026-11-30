"""Inti pengolahan citra + CNN Cek Segar (dipisah dari UI; TANPA Streamlit)."""

import base64

import io

import json

import math

from pathlib import Path



import cv2

import numpy as np

from PIL import Image, ImageDraw, ImageFilter, ImageOps

from scipy import ndimage
from tensorflow import keras



from label import simpulkan



FOLDER = Path(__file__).resolve().parent / "model"

UKURAN = 224

def _gambar_ke_base64(img: Image.Image, max_w: int = 720) -> str:
  salinan = img.copy()
  salinan.thumbnail((max_w, max_w))
  buf = io.BytesIO()
  salinan.save(buf, format="JPEG", quality=88)
  return base64.b64encode(buf.getvalue()).decode("utf-8")

def _rgb_ke_hsv(arr_rgb: np.ndarray) -> np.ndarray:
  rgb = arr_rgb.astype(np.float32) / 255.0
  r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
  cmax, cmin = np.max(rgb, axis=-1), np.min(rgb, axis=-1)
  delta = cmax - cmin
  h = np.zeros_like(cmax, dtype=np.float32)
  mask = delta > 1e-6
  r_eq = mask & (cmax == r)
  g_eq = mask & (cmax == g)
  b_eq = mask & (cmax == b)
  h[r_eq] = (60.0 * ((g[r_eq] - b[r_eq]) / delta[r_eq])) % 360.0
  h[g_eq] = 60.0 * (((b[g_eq] - r[g_eq]) / delta[g_eq]) + 2.0)
  h[b_eq] = 60.0 * (((r[b_eq] - g[b_eq]) / delta[b_eq]) + 4.0)
  s = np.where(cmax > 1e-6, delta / (cmax + 1e-8), 0.0).astype(np.float32)
  return np.stack([h, s, cmax.astype(np.float32)], axis=-1)

def _rgb_ke_ycrcb(arr_rgb: np.ndarray) -> np.ndarray:
  rgb = arr_rgb.astype(np.float32)
  r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
  y = 0.299 * r + 0.587 * g + 0.114 * b
  cr = (r - y) * 0.713 + 128.0
  cb = (b - y) * 0.564 + 128.0
  return np.stack([y, cr, cb], axis=-1)

def _morph_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
  m = np.asarray(mask, dtype=bool)
  h, w = m.shape
  tmp = np.zeros_like(m, dtype=bool)
  for dx in range(-radius, radius + 1):
    sx1, sx2 = max(0, -dx), min(w, w - dx)
    dx1, dx2 = max(0, dx), min(w, w + dx)
    tmp[:, dx1:dx2] = np.logical_or(tmp[:, dx1:dx2], m[:, sx1:sx2])
  out = np.zeros_like(m, dtype=bool)
  for dy in range(-radius, radius + 1):
    sy1, sy2 = max(0, -dy), min(h, h - dy)
    dy1, dy2 = max(0, dy), min(h, h + dy)
    out[dy1:dy2, :] = np.logical_or(out[dy1:dy2, :], tmp[sy1:sy2, :])
  return out

def _morph_erode(mask: np.ndarray, radius: int) -> np.ndarray:
  m = np.asarray(mask, dtype=bool)
  return np.logical_not(_morph_dilate(np.logical_not(m), radius))

def _deteksi_tepi_sobel_laplacian(
    gray: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  gp = np.pad(gray.astype(np.float32), 1, mode="edge")
  gx = (
      -gp[:-2, :-2]
      + gp[:-2, 2:]
      - 2.0 * gp[1:-1, :-2]
      + 2.0 * gp[1:-1, 2:]
      - gp[2:, :-2]
      + gp[2:, 2:]
  )
  gy = (
      -gp[:-2, :-2]
      - 2.0 * gp[:-2, 1:-1]
      - gp[:-2, 2:]
      + gp[2:, :-2]
      + 2.0 * gp[2:, 1:-1]
      + gp[2:, 2:]
  )
  gp255 = gp * 255.0
  lap = (
      gp255[:-2, 1:-1]
      + gp255[2:, 1:-1]
      + gp255[1:-1, :-2]
      + gp255[1:-1, 2:]
      - 4.0 * gp255[1:-1, 1:-1]
  )
  return np.hypot(gx, gy).astype(np.float32), lap.astype(np.float32)

def _bersihkan_jaring_untuk_cnn(crop: Image.Image) -> tuple[Image.Image, bool]:
  arr = np.array(crop, dtype=np.float32)
  rgb = arr / 255.0
  cmax = np.max(rgb, axis=-1)
  cmin = np.min(rgb, axis=-1)
  s = np.where(cmax > 1e-6, (cmax - cmin) / (cmax + 1e-8), 0.0)

  jaring_raw = (cmax > 0.78) & (s < 0.18)
  _, lbl_w = cv2.connectedComponents(jaring_raw.astype(np.uint8))
  tepi_lbl = set(
      np.unique(
          np.concatenate([lbl_w[0, :], lbl_w[-1, :], lbl_w[:, 0], lbl_w[:, -1]])
      )
  ) - {0}
  latar_putih = (
      np.isin(lbl_w, list(tepi_lbl))
      if tepi_lbl
      else np.zeros_like(jaring_raw, dtype=bool)
  )
  jaring = jaring_raw & (~latar_putih)

  rasio = float(np.mean(jaring))
  if rasio < 0.06 or rasio > 0.60:
    return crop, False

  inti_putih = _morph_erode(jaring, radius=2)
  if float(np.mean(inti_putih)) > 0.25 * rasio:
    return crop, False

  hh, ww = jaring.shape
  baris_tengah = jaring[hh // 3 : (2 * hh) // 3 : max(1, hh // 12), :]
  kol_tengah = jaring[:, ww // 3 : (2 * ww) // 3 : max(1, ww // 12)]
  trans_h = (
      np.mean(np.sum(np.diff(baris_tengah.astype(np.int8), axis=1) == 1, axis=1))
      if baris_tengah.size
      else 0.0
  )
  trans_v = (
      np.mean(np.sum(np.diff(kol_tengah.astype(np.int8), axis=0) == 1, axis=0))
      if kol_tengah.size
      else 0.0
  )
  if max(trans_h, trans_v) < 3.5:
    return crop, False

  dil = _morph_dilate(jaring, radius=3)
  kulit = (~dil) & (~latar_putih) & (cmax > 0.16)
  if int(np.sum(kulit)) < 120:
    return crop, False

  warna_kulit = np.median(arr[kulit], axis=0)
  arr_clean = arr.copy()
  arr_clean[dil] = warna_kulit
  img_clean = Image.fromarray(
      np.uint8(np.clip(arr_clean, 0, 255))
  ).filter(ImageFilter.GaussianBlur(radius=1.1))
  return img_clean, True

def _segmentasi_objek_utama(
    img_sumber: Image.Image,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
  """Segmentasi 1 objek utama di citra menggunakan Thresholding Otsu + Morfologi."""
  sz = 256
  img_sz = img_sumber.resize((sz, sz), Image.BILINEAR)
  arr = np.array(img_sz, dtype=np.uint8)

  # Abaikan padding hitam di tepi (mis. gambar dataset hasil rotasi)
  dark_pad = np.max(arr, axis=-1) < 22
  _, lbl_pad = cv2.connectedComponents(dark_pad.astype(np.uint8))
  border_labels = set(
      np.unique(
          np.concatenate([lbl_pad[0, :], lbl_pad[-1, :], lbl_pad[:, 0], lbl_pad[:, -1]])
      )
  ) - {0}
  black_border = (
      np.isin(lbl_pad, list(border_labels))
      if border_labels
      else np.zeros((sz, sz), dtype=bool)
  )
  if np.any(black_border):
    black_border = (
        cv2.dilate(black_border.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    )
  valid_px = ~black_border

  arr_sm = cv2.GaussianBlur(arr, (7, 7), 1.5)
  hsv_sm = cv2.cvtColor(arr_sm, cv2.COLOR_RGB2HSV).astype(np.float32)
  s_sm = hsv_sm[..., 1] / 255.0

  b_mask = np.zeros((sz, sz), dtype=bool)
  b_mask[:10, :] = True
  b_mask[-10:, :] = True
  b_mask[:, :10] = True
  b_mask[:, -10:] = True
  b_valid = b_mask & valid_px

  border_pts = arr_sm[b_valid].astype(np.float32)
  if len(border_pts) > 40:
    warna_bg = np.median(border_pts, axis=0)
    jarak_bg = (
        np.linalg.norm(arr_sm.astype(np.float32) - warna_bg, axis=-1) / 441.67
    )
  else:
    jarak_bg = np.ones((sz, sz), dtype=np.float32)

  s_u8 = np.clip(s_sm * 255.0, 0, 255).astype(np.uint8)
  bg_u8 = np.clip(jarak_bg * 255.0, 0, 255).astype(np.uint8)
  if np.any(valid_px):
    t_otsu_s, _ = cv2.threshold(
        s_u8[valid_px], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    t_bg_otsu, _ = cv2.threshold(
        bg_u8[valid_px], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
  else:
    t_otsu_s, t_bg_otsu = 50, 50

  t_s = max(0.18, (float(t_otsu_s) / 255.0) * 0.78)
  t_bg = max(0.16, min(0.30, (float(t_bg_otsu) / 255.0) * 0.88))

  mask_raw = ((s_sm > t_s) | (jarak_bg > t_bg)) & valid_px
  k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
  k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
  mask_fg = cv2.morphologyEx(mask_raw.astype(np.uint8), cv2.MORPH_CLOSE, k_close)
  mask_fg = cv2.morphologyEx(mask_fg, cv2.MORPH_OPEN, k_open) > 0
  mask_fg = ndimage.binary_fill_holes(mask_fg) & valid_px

  # Ambil komponen terbesar yang berada paling dekat dengan pusat citra
  n_cc, cc_map, stats, centroids = cv2.connectedComponentsWithStats(
      mask_fg.astype(np.uint8)
  )
  best_mask = mask_fg
  if n_cc > 1:
    best_score = -1.0
    for cid in range(1, n_cc):
      area = float(stats[cid, cv2.CC_STAT_AREA])
      if area < 500:
        continue
      cx, cy = centroids[cid]
      dist_center = math.hypot(cx - 128.0, cy - 128.0) / 181.0
      score = area * (1.25 - 0.5 * dist_center)
      if score > best_score:
        best_score = score
        best_mask = cc_map == cid

  if int(np.sum(best_mask)) < 500:
    best_mask = valid_px.copy()

  ys, xs = np.where(best_mask)
  if len(ys) == 0:
    return best_mask, (8, 8, 248, 248)

  return best_mask, (
      int(xs.min()),
      int(ys.min()),
      int(xs.max()) + 1,
      int(ys.max()) + 1,
  )

def _terapkan_denoise(img: Image.Image, mode: str) -> Image.Image:
  """Filter peredam derau (P02/P05)."""
  if mode == "Median":
    return img.filter(ImageFilter.MedianFilter(size=3))
  if mode == "Gaussian":
    return img.filter(ImageFilter.GaussianBlur(radius=1.1))
  return img

def _metrik_kualitas(a: Image.Image, b: Image.Image) -> dict:
  """MSE, PSNR, dan SSIM antara citra asli dan citra hasil pemrosesan (P05)."""
  x = np.array(a.convert("L"), dtype=np.float64)
  y = np.array(b.convert("L"), dtype=np.float64)
  mse = float(np.mean((x - y) ** 2))
  psnr = 99.0 if mse < 1e-9 else float(10.0 * math.log10(255.0**2 / mse))

  c1 = (0.01 * 255.0) ** 2
  c2 = (0.03 * 255.0) ** 2
  mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
  mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
  var_x = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x * mu_x
  var_y = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y * mu_y
  cov = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_x * mu_y
  peta = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / (
      (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2) + 1e-12
  )
  return {"mse": mse, "psnr": psnr, "ssim": float(np.mean(peta))}

def enhance_ringan(pil_img: Image.Image) -> Image.Image:
  rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
  lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
  l_chan, a_chan, b_chan = cv2.split(lab)
  clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
  merged = cv2.merge((clahe.apply(l_chan), a_chan, b_chan))
  return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))

def muat_model():
  folder_model = Path(__file__).resolve().parent / "model"
  model = keras.models.load_model(folder_model / "cek_segar.keras")
  with open(folder_model / "kelas.json", "r", encoding="utf-8") as f:
    kelas = json.load(f)
  return model, kelas

def analisis_citra_tunggal(
    model,
    kelas: list[str],
    gambar: Image.Image,
    ambang_dataset: float = 0.52,
    use_enhancement: bool = False,
    filter_mode: str = "Tanpa Filter",
) -> dict:
  w_asli, h_asli = gambar.size
  gambar_proses = _terapkan_denoise(gambar, filter_mode)
  img_256 = gambar_proses.resize((256, 256), Image.BILINEAR)
  img_enh_256 = enhance_ringan(img_256) if use_enhancement else img_256
  metrik_kualitas = _metrik_kualitas(img_256, img_enh_256)

  arr_rgb = np.array(img_256, dtype=np.uint8)
  hsv = _rgb_ke_hsv(arr_rgb)
  ycrcb = _rgb_ke_ycrcb(arr_rgb)
  gray = ycrcb[..., 0] / 255.0
  h_ch, s_ch, v_ch = hsv[..., 0], hsv[..., 1], hsv[..., 2]
  cr_ch = ycrcb[..., 1]

  mask_fg, (x1, y1, x2, y2) = _segmentasi_objek_utama(gambar_proses)
  mag_sobel, lap_map = _deteksi_tepi_sobel_laplacian(gray)
  mask_jaring_global = _morph_dilate((v_ch > 0.84) & (s_ch < 0.14), radius=2)
  v_blackhat = (
      cv2.morphologyEx(
          np.clip(v_ch * 255.0, 0, 255).astype(np.uint8),
          cv2.MORPH_BLACKHAT,
          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
      ).astype(np.float32)
      / 255.0
  )

  bw, bh = (x2 - x1), (y2 - y1)
  mx, my = int(bw * 0.06), int(bh * 0.06)
  ox1 = max(0, int((x1 - mx) / 256.0 * w_asli))
  oy1 = max(0, int((y1 - my) / 256.0 * h_asli))
  ox2 = min(w_asli, int((x2 + mx) / 256.0 * w_asli))
  oy2 = min(h_asli, int((y2 + my) / 256.0 * h_asli))

  bx1 = max(0, int(x1 / 256.0 * w_asli))
  by1 = max(0, int(y1 / 256.0 * h_asli))
  bx2 = min(w_asli, int(x2 / 256.0 * w_asli))
  by2 = min(h_asli, int(y2 / 256.0 * h_asli))

  crop_box = gambar_proses.crop((ox1, oy1, ox2, oy2))
  crop_clean, ada_jaring = _bersihkan_jaring_untuk_cnn(crop_box)
  img_full = gambar_proses.copy()
  if use_enhancement:
    crop_clean = enhance_ringan(crop_clean)
    img_full = enhance_ringan(img_full)

  x_crop = np.array(
      crop_clean.resize((UKURAN, UKURAN), Image.BILINEAR), dtype=np.float32
  )
  x_full = np.array(
      img_full.resize((UKURAN, UKURAN), Image.BILINEAR), dtype=np.float32
  )
  preds = model.predict(np.stack([x_full, x_crop], axis=0), verbose=0)
  prob_vec = 0.65 * preds[0] + 0.35 * preds[1]
  hasil_cnn = simpulkan(prob_vec, kelas)

  kulit_m = mask_fg & (~mask_jaring_global)
  if int(np.sum(kulit_m)) < 80:
    kulit_m = mask_fg
  kulit_interior = _morph_erode(kulit_m, radius=2)
  if int(np.sum(kulit_interior)) < 40:
    kulit_interior = kulit_m

  n_kulit = int(np.sum(kulit_m))
  v_p15 = float(np.percentile(v_ch[kulit_m], 15))
  s_med = float(np.median(s_ch[kulit_m]))
  h_med = float(np.median(h_ch[kulit_m]))
  v_med = float(np.median(v_ch[kulit_m]))

  batas_gelap = min(0.32, v_p15 * 0.75)
  if hasil_cnn["jenis"] in {"Anggur", "Delima", "Kentang"}:
    batas_gelap = min(0.20, v_p15 * 0.65)

  hijau_sehat = (h_ch >= 70.0) & (h_ch <= 170.0) & (s_ch > 0.35)
  nek_lokal = (v_ch < batas_gelap) & (v_blackhat > 0.11)
  nek_ekstrem = v_ch < min(0.14, batas_gelap * 0.65)
  nek_m = kulit_m & (nek_lokal | nek_ekstrem) & (~hijau_sehat)

  kilau = _morph_dilate(v_ch > 0.80, radius=3)
  jam_raw = (
      kulit_interior
      & (~nek_m)
      & (~kilau)
      & (s_ch < min(0.20, s_med * 0.45))
      & (v_ch >= max(0.46, v_med * 0.98))
      & (v_ch <= 0.76)
  )
  jam_m = (
      cv2.morphologyEx(
          jam_raw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
      )
      > 0
  )

  n_nek = int(np.sum(nek_m))
  n_jam = int(np.sum(jam_m))
  n_rusak = int(np.sum(np.logical_or(nek_m, jam_m)))
  p_rusak = ((n_nek + n_jam) / (float(n_kulit) + 1e-8)) * 100.0
  p_jamur = (n_jam / (float(n_kulit) + 1e-8)) * 100.0
  sobel_obj = float(np.mean(mag_sobel[kulit_interior]))

  prob_visual_busuk = float(np.clip(p_rusak / 20.0, 0.0, 1.0))
  cnn_busuk = float(hasil_cnn["busuk"])
  yakin_jenis = float(hasil_cnn["yakin_jenis"])
  if ada_jaring:
    prob_busuk_akhir = float(0.45 * cnn_busuk + 0.55 * prob_visual_busuk)
  else:
    bobot_cnn = 0.85 if yakin_jenis >= 0.70 else 0.72
    campuran = bobot_cnn * cnn_busuk + (1.0 - bobot_cnn) * prob_visual_busuk
    prob_busuk_akhir = float(
        max(campuran, cnn_busuk if cnn_busuk >= 0.50 else 0.0)
    )

  if prob_busuk_akhir < 0.38:
    status_kondisi = "Segar"
    nek_m = nek_m & (v_ch < batas_gelap * 0.70)
    jam_m = np.zeros_like(mask_fg, dtype=bool)
  elif prob_busuk_akhir >= 0.50:
    status_kondisi = "Busuk"
  else:
    status_kondisi = "Perlu Cek Ulang"

  skor_segar = int(round((1.0 - prob_busuk_akhir) * 100.0))
  if status_kondisi == "Busuk" or skor_segar < 45 or p_rusak > 25.0:
    grade = "Afkir (Tidak Layak)"
  elif status_kondisi == "Perlu Cek Ulang" or skor_segar < 70 or p_rusak >= 12.0:
    grade = "Grade B (Pasar Lokal)"
  else:
    grade = "Grade A (Layak Kirim)"

  objek_info = {
      "box": (bx1, by1, bx2, by2),
      "jenis": str(hasil_cnn["jenis"]),
      "yakin_jenis": yakin_jenis,
      "di_bawah_ambang": yakin_jenis < ambang_dataset,
      "busuk": prob_busuk_akhir,
      "status_kondisi": status_kondisi,
      "skor_segar": skor_segar,
      "grade": grade,
      "persen_rusak": float(p_rusak),
      "sobel_mean": float(sobel_obj),
      "kematangan": _estimasi_kematangan(
          str(hasil_cnn["jenis"]), h_med, s_med, v_med, p_rusak
      ),
      "diagnosis_singkat": _diagnosis_objek(
          status_kondisi, prob_busuk_akhir, p_rusak, p_jamur, sobel_obj
      ),
      "top_produk": hasil_cnn["top_produk"][:3],
  }

  vis_deteksi = _gambar_kotak_deteksi(gambar, objek_info)

  overlay_seg = arr_rgb.astype(np.float32).copy()
  overlay_seg[~kulit_m] *= 0.28
  overlay_seg[nek_m] = (
      overlay_seg[nek_m] * 0.35 + np.array([255.0, 45.0, 45.0]) * 0.65
  )
  overlay_seg[jam_m] = (
      overlay_seg[jam_m] * 0.35 + np.array([0.0, 210.0, 255.0]) * 0.65
  )
  vis_segmentasi = Image.fromarray(
      np.uint8(np.clip(overlay_seg, 0, 255))
  ).resize(gambar.size, Image.BILINEAR)

  vis_biner = Image.fromarray(np.uint8(mask_fg) * 255).resize(
      gambar.size, Image.NEAREST
  )
  sobel_norm = np.uint8(
      np.clip(
          (mag_sobel / (float(np.percentile(mag_sobel, 99)) + 1e-8)) * 255.0,
          0,
          255,
      )
  )
  vis_sobel = Image.fromarray(sobel_norm).resize(gambar.size, Image.BILINEAR)
  vis_hsv = Image.fromarray(
      np.uint8(
          np.stack(
              [h_ch / 360.0 * 255.0, s_ch * 255.0, v_ch * 255.0], axis=-1
          )
      )
  ).resize(gambar.size, Image.BILINEAR)

  return {
      "objek": objek_info,
      "n_objek": n_kulit,
      "persen_objek": (float(n_kulit) / 65536.0) * 100.0,
      "n_nekrosis": n_nek,
      "n_jamur": n_jam,
      "n_rusak": n_rusak,
      "persen_nekrosis": (float(n_nek) / (float(n_kulit) + 1e-8)) * 100.0,
      "persen_jamur": (float(n_jam) / (float(n_kulit) + 1e-8)) * 100.0,
      "persen_rusak": float(p_rusak),
      "sobel_mean": float(np.mean(mag_sobel[kulit_m])) if n_kulit > 0 else 0.0,
      "laplacian_var": float(np.var(lap_map[kulit_m])) if n_kulit > 0 else 0.0,
      "mean_h": float(np.mean(h_ch[kulit_m])) if n_kulit > 0 else 0.0,
      "mean_s": float(np.mean(s_ch[kulit_m])) * 100.0 if n_kulit > 0 else 0.0,
      "mean_v": float(np.mean(v_ch[kulit_m])) * 100.0 if n_kulit > 0 else 0.0,
      "mean_cr": float(np.mean(cr_ch[kulit_m])) if n_kulit > 0 else 0.0,
      "vis_deteksi": vis_deteksi,
      "vis_biner": vis_biner,
      "vis_segmentasi": vis_segmentasi,
      "vis_sobel": vis_sobel,
      "vis_hsv": vis_hsv,
      "metrik": metrik_kualitas,
      "filter_mode": filter_mode,
      "hist_rgb": [
          np.histogram(arr_rgb[..., 0][kulit_m], bins=64, range=(0, 256))[0],
          np.histogram(arr_rgb[..., 1][kulit_m], bins=64, range=(0, 256))[0],
          np.histogram(arr_rgb[..., 2][kulit_m], bins=64, range=(0, 256))[0],
      ],
  }

def _estimasi_kematangan(
    jenis: str, h_med: float, s_med: float, v_med: float, persen_rusak: float
) -> str:
  """Estimasi kematangan dari warna HSV (P04)."""
  if jenis == "Pisang":
    if v_med < 0.34 or persen_rusak > 18.0:
      return "Terlalu matang"
    if 38.0 <= h_med <= 62.0:
      return "Matang"
    if h_med > 62.0:
      return "Mentah"
    return "Terlalu matang"
  if jenis == "Jeruk":
    if h_med > 75.0:
      return "Mentah"
    if h_med >= 22.0:
      return "Matang"
    return "Terlalu matang"
  if jenis == "Tomat":
    if v_med < 0.32:
      return "Terlalu matang"
    if 45.0 <= h_med <= 175.0:
      return "Mentah"
    return "Matang"
  return "—"

def _diagnosis_objek(
    status_label: str,
    prob_busuk: float,
    persen_rusak: float,
    persen_jamur: float,
    sobel_val: float,
) -> str:
  if status_label == "Perlu Cek Ulang":
    return "Skor klasifikasi/kerusakan berada di area batas — cek pencahayaan & bercak"
  if prob_busuk < 0.38 and persen_rusak < 8.0:
    return "Jaringan sehat & pigmen kulit cerah"
  if prob_busuk < 0.38:
    return "Memar ringan / oksidasi permukaan"
  if persen_jamur >= 4.0:
    return "Infeksi kapang / jamur pascapanen"
  if sobel_val > 0.28 and persen_rusak < 14.0:
    return "Dehidrasi & kerutan fisiologis"
  return "Nekrosis jaringan / antraknosa / bakteri"

def _gambar_kotak_deteksi(gambar: Image.Image, hasil: dict) -> Image.Image:
  kanvas = gambar.copy()
  draw = ImageDraw.Draw(kanvas)
  w, h = kanvas.size
  tebal = max(3, int(min(w, h) * 0.006))

  x1, y1, x2, y2 = hasil["box"]
  status_lbl = hasil["status_kondisi"]
  if status_lbl == "Busuk":
    warna_box = (239, 68, 68)
    skor_txt = f"{hasil['busuk']:.0%}"
  elif status_lbl == "Perlu Cek Ulang":
    warna_box = (217, 119, 6)
    skor_txt = f"{hasil['busuk']:.0%}"
  else:
    warna_box = (22, 163, 74)
    skor_txt = f"{1.0 - hasil['busuk']:.0%}"

  label = f"{hasil['jenis']} | {status_lbl} {skor_txt}"
  draw.rectangle([x1, y1, x2, y2], outline=warna_box, width=tebal)

  bbox_txt = draw.textbbox((0, 0), label)
  tw, th = bbox_txt[2] - bbox_txt[0], bbox_txt[3] - bbox_txt[1]
  pad_x, pad_y = 6, 4
  ly1 = max(0, y1 - th - pad_y * 2)
  ly2 = ly1 + th + pad_y * 2
  lx2 = min(w, x1 + tw + pad_x * 2)
  draw.rectangle([x1, ly1, lx2, ly2], fill=warna_box)
  draw.text((x1 + pad_x, ly1 + pad_y), label, fill=(255, 255, 255))

  return kanvas
