"""Script testing gambar custom (file lokal, folder, atau URL) untuk model 4 kelas IQACS."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import urllib.request
from pathlib import Path
from typing import Iterable, Union

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif")
IMG_SIZE = (256, 256)
DEFAULT_CONFIDENCE_THRESHOLD = 55.0

FOLDER_LABEL_ALIASES = {
    "miner": "miner",
    "healthy": "nodisease",
    "nodisease": "nodisease",
    "phoma": "phoma",
    "rust": "rust",
}


def resolve_project_dir() -> Path:
    """Mengembalikan root directory project untuk WSL maupun Windows."""
    for candidate in (
        Path("/mnt/d/Projects/IQACS/kopi-greenhouse-aircontrol-model"),
        Path("D:/Projects/IQACS/kopi-greenhouse-aircontrol-model"),
    ):
        if candidate.exists():
            return candidate
    return Path.cwd()


def normalize_input_path(raw_path: str) -> str:
    """Mengubah path Windows (D:\\...) ke path WSL (/mnt/d/...) jika berjalan di Linux/WSL."""
    raw_path = raw_path.strip().strip('"').strip("'")
    if os.name != "nt":
        match = re.match(r"^([A-Za-z]):[\\/](.*)$", raw_path)
        if match:
            drive = match.group(1).lower()
            rest = match.group(2).replace("\\", "/")
            return f"/mnt/{drive}/{rest}"
    return raw_path


def find_latest_4class_model(models_dir: Path) -> Path:
    """Mencari file coffee_leaf_cnn.keras terbaru di dalam folder models/4Class_*."""
    candidates = sorted(
        models_dir.glob("4Class_*/coffee_leaf_cnn.keras"),
        key=lambda p: p.parent.name,
        reverse=True,
    )
    if not candidates:
        candidates = sorted(
            models_dir.glob("4Class_*/coffee_leaf_cnn_best.keras"),
            key=lambda p: p.parent.name,
            reverse=True,
        )
    if not candidates:
        raise FileNotFoundError(f"Model 4 kelas belum ditemukan di: {models_dir}")
    return candidates[0]


def load_model_and_classes(model_path: Union[str, Path, None] = None):
    """Memuat model Keras (.keras/.h5) dan urutan class_names.json."""
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    project_dir = resolve_project_dir()
    resolved_model = (
        Path(normalize_input_path(str(model_path)))
        if model_path
        else find_latest_4class_model(project_dir / "models")
    )
    if not resolved_model.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {resolved_model}")

    class_names_file = resolved_model.parent / "class_names.json"
    if class_names_file.exists():
        class_names = json.loads(class_names_file.read_text(encoding="utf-8"))
    else:
        class_names = ["miner", "nodisease", "phoma", "rust"]

    model = tf.keras.models.load_model(resolved_model)
    return model, class_names, resolved_model


def load_image_rgb(source: str) -> Image.Image:
    """Memuat gambar dari file lokal atau URL, menangani orientasi EXIF dan alpha channel."""
    if source.startswith(("http://", "https://")):
        req = urllib.request.Request(
            source,
            headers={"User-Agent": "Mozilla/5.0 (compatible; IQACS-CoffeeTest/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw_bytes = resp.read()
        img = Image.open(io.BytesIO(raw_bytes))
    else:
        img = Image.open(source)

    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def preprocess_for_model(img: Image.Image) -> np.ndarray:
    """Mengubah PIL Image RGB menjadi tensor (1, 256, 256, 3) rentang 0..255."""
    resized = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def collect_sources(inputs: Union[str, Path, Iterable[Union[str, Path]]]) -> list[tuple[str, str | None]]:
    """Mengumpulkan daftar (source, optional_true_label) dari path/URL/folder."""
    if isinstance(inputs, (str, Path)):
        items = [str(inputs)]
    else:
        items = [str(x) for x in inputs]

    collected: list[tuple[str, str | None]] = []
    for item in items:
        norm = normalize_input_path(item)
        if norm.startswith(("http://", "https://")):
            collected.append((norm, None))
            continue

        p = Path(norm)
        if not p.exists():
            alt = resolve_project_dir() / p
            if alt.exists():
                p = alt
        if p.is_file():
            collected.append((str(p), None))
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if (
                    child.is_file()
                    and child.suffix.lower() in VALID_EXTS
                    and child.name != "custom_test_results.png"
                ):
                    parent_alias = FOLDER_LABEL_ALIASES.get(child.parent.name.lower())
                    collected.append((str(child), parent_alias))
        else:
            raise FileNotFoundError(f"Input gambar/folder tidak ditemukan: {item}")

    return collected


def predict_single(
    model,
    class_names: list[str],
    source: str,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict:
    """Memprediksi satu gambar dan mengembalikan skor tiap kelas."""
    img = load_image_rgb(source)
    batch = preprocess_for_model(img)
    probs = model.predict(batch, verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx] * 100.0)
    api_label = "NotFound" if confidence < confidence_threshold else pred_class

    prob_map = {name: float(probs[i] * 100.0) for i, name in enumerate(class_names)}
    name = source.split("/")[-1].split("?")[0] if source.startswith("http") else Path(source).name

    return {
        "name": name or source,
        "source": source,
        "image": img,
        "predicted_class": pred_class,
        "api_label": api_label,
        "confidence": confidence,
        "probs": prob_map,
    }


def save_and_show_grid(
    results: list[dict],
    save_path: Path,
    show_plot: bool = False,
) -> None:
    """Menyimpan grid visual hasil prediksi gambar custom."""
    if not results:
        return

    cols = min(3, len(results))
    rows = math.ceil(len(results) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.8 * rows))
    axes_list = np.atleast_1d(axes).ravel()

    for ax in axes_list[len(results) :]:
        ax.axis("off")

    for ax, res in zip(axes_list, results):
        ax.imshow(res["image"])
        ax.axis("off")

        top2 = sorted(res["probs"].items(), key=lambda kv: kv[1], reverse=True)[:2]
        probs_line = " | ".join(f"{k}: {v:.1f}%" for k, v in top2)
        title = f"Pred: {res['predicted_class']} ({res['confidence']:.2f}%)"
        if res["api_label"] == "NotFound":
            title += " [NotFound <55%]"
        if res.get("true_label"):
            mark = "OK" if res["true_label"] == res["predicted_class"] else "SALAH"
            title = f"[{mark}] Actual: {res['true_label']}\n{title}"

        ax.set_title(f"{res['name']}\n{title}\n{probs_line}", fontsize=10)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def run_test(
    inputs: Union[str, Path, Iterable[Union[str, Path]], None] = None,
    model_path: Union[str, Path, None] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    save_grid_path: Union[str, Path, None] = None,
    show_plot: bool = False,
) -> list[dict]:
    """Menjalankan inference untuk file, folder, atau URL gambar custom."""
    project_dir = resolve_project_dir()
    target_inputs = inputs if inputs is not None else (project_dir / "data" / "custom_test")

    if isinstance(target_inputs, (str, Path)) and not str(target_inputs).startswith(("http://", "https://")):
        norm_target = Path(normalize_input_path(str(target_inputs)))
        if norm_target.name == "custom_test":
            norm_target.mkdir(parents=True, exist_ok=True)

    sources = collect_sources(target_inputs)
    if not sources:
        print(f"Belum ada gambar di '{target_inputs}'.")
        print("Taruh gambar (.jpg/.png/.webp) ke folder tersebut atau isi path/URL gambar.")
        return []

    model, class_names, resolved_model = load_model_and_classes(model_path)
    print(f"Model  : {resolved_model}")
    print(f"Classes: {class_names}")
    print(f"Total  : {len(sources)} gambar\n" + "-" * 72)

    results = []
    labeled_total = 0
    labeled_correct = 0

    for src, true_label in sources:
        res = predict_single(model, class_names, src, confidence_threshold=confidence_threshold)
        res["true_label"] = true_label
        results.append(res)

        probs_str = " | ".join(f"{k}: {v:5.1f}%" for k, v in res["probs"].items())
        line = f"{res['name']:28s} -> {res['predicted_class']:10s} ({res['confidence']:5.2f}%)"
        if res["api_label"] == "NotFound":
            line += f" [API: NotFound < {confidence_threshold:.0f}%]"
        if true_label:
            labeled_total += 1
            if res["predicted_class"] == true_label:
                labeled_correct += 1
                line += f" | Actual: {true_label} [OK]"
            else:
                line += f" | Actual: {true_label} [SALAH]"
        print(line)
        print(f"   Skor semua kelas: {probs_str}")

    if labeled_total > 0:
        acc = (labeled_correct / labeled_total) * 100.0
        print("-" * 72)
        print(f"Akurasi subfolder berlabel: {labeled_correct}/{labeled_total} ({acc:.2f}%)")

    grid_out = (
        Path(normalize_input_path(str(save_grid_path)))
        if save_grid_path
        else (project_dir / "data" / "custom_test" / "custom_test_results.png")
    )
    save_and_show_grid(results, grid_out, show_plot=show_plot)
    print(f"\nRingkasan visual disimpan ke: {grid_out}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test model klasifikasi penyakit daun kopi (4 kelas) dengan gambar custom."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Path file gambar, folder, atau URL (default: data/custom_test)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path ke file .keras/.h5 (default: model 4Class terbaru di models/)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="Threshold confidence ala FastAPI main.py (default: 55.0)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Path output gambar grid hasil prediksi",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_test(
        inputs=args.inputs if args.inputs else None,
        model_path=args.model,
        confidence_threshold=args.threshold,
        save_grid_path=args.out,
        show_plot=False,
    )
