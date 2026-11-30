import json
from pathlib import Path
import cv2
import keras
import numpy as np
from PIL import Image

from label import simpulkan

FOLDER_MODEL = Path(__file__).resolve().parent / "model"
MODEL_PATH = FOLDER_MODEL / "cek_segar.keras"
LABELS_PATH = FOLDER_MODEL / "kelas.json"
CONF_THRESHOLD = 0.65
MARGIN_THRESHOLD = 0.15

_model = None
_labels = None


def muat_aset_segar():
  global _model, _labels
  if _model is None:
    _model = keras.models.load_model(MODEL_PATH)
  if _labels is None:
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
      _labels = json.load(f)
  return _model, _labels


def enhance_ringan(pil_img: Image.Image) -> Image.Image:
  rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
  lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
  l_chan, a_chan, b_chan = cv2.split(lab)
  clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
  merged = cv2.merge((clahe.apply(l_chan), a_chan, b_chan))
  return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))


def klasifikasi_crop(crop_img: Image.Image, use_enhancement: bool = False):
  model, labels = muat_aset_segar()
  img = crop_img.convert("RGB")
  if use_enhancement:
    img = enhance_ringan(img)
  img_224 = img.resize((224, 224), Image.BILINEAR)
  x_input = np.expand_dims(np.array(img_224, dtype=np.float32), axis=0)
  probs = model.predict(x_input, verbose=0)[0]
  sorted_idx = np.argsort(probs)[::-1]
  idx1, idx2 = int(sorted_idx[0]), int(sorted_idx[1])
  conf1, conf2 = float(probs[idx1]), float(probs[idx2])
  hasil = simpulkan(probs, labels)
  is_valid = (
      hasil["yakin_jenis"] >= CONF_THRESHOLD
      and ((conf1 - conf2) >= MARGIN_THRESHOLD or abs(hasil["busuk"] - 0.5) >= 0.20)
  )
  label_utama = str(labels[hasil["indeks"]])
  if not is_valid:
    kondisi = "Perlu Cek Ulang"
  elif hasil["busuk"] < 0.5:
    kondisi = "Segar"
  else:
    kondisi = "Busuk"
  return {
      "kondisi": kondisi,
      "is_valid": bool(is_valid),
      "label": label_utama,
      "confidence": round(conf1 * 100, 2),
      "runner_up": str(labels[idx2]),
      "runner_up_confidence": round(conf2 * 100, 2),
  }