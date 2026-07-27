#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shlex
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageDraw
except ModuleNotFoundError as exc:
    raise SystemExit("Thiếu Pillow/PIL. Hãy chạy setup_runpod.sh và dùng /workspace/.venv-despoints-flux/bin/python hoặc source venv.") from exc

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_MIN_COUNTS = {"front": 4, "angle_45": 8, "side": 8, "macro": 4, "wearing": 6}


def read_env(path: Path) -> dict[str, str]:
    if not path.exists():
        raise SystemExit(f"Không thấy config: {path}")
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        value = value.split(" #", 1)[0].strip()
        try:
            parsed = shlex.split(value, comments=False, posix=True)
        except ValueError:
            parsed = [value.strip("\"'")]
        values[key] = parsed[0] if parsed else ""
    return values


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def avg_hash(path: Path, size: int = 8) -> int | None:
    try:
        with Image.open(path) as image:
            gray = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
            pixels = list(gray.tobytes())
    except Exception:
        return None
    mean = sum(pixels) / len(pixels)
    bits = 0
    for idx, value in enumerate(pixels):
        if value >= mean:
            bits |= 1 << idx
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def find_manifest_image(src: Path, filename: str, category: str) -> Path | None:
    raw = Path(filename)
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend([src / category / filename, src / filename, src / raw])
    if raw.suffix:
        candidates.extend(src.glob(f"*/{raw.name}"))
    else:
        for ext in IMAGE_EXTS:
            candidates.extend([src / category / f"{filename}{ext}", src / category / f"{filename}{ext.upper()}"])
    for candidate in candidates:
        if candidate.exists() and candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTS:
            return candidate
    return None


def iter_records(src: Path, categories: list[str], manifest: Path | None):
    if manifest:
        with manifest.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row_index, row in enumerate(reader, start=2):
                keep = (row.get("keep") or row.get("decision") or "yes").strip().lower()
                if keep in {"no", "reject", "false", "0", "skip"}:
                    continue
                category = (row.get("category") or "").strip()
                filename = (row.get("filename") or row.get("file_name") or row.get("image") or "").strip()
                caption = (row.get("caption") or row.get("text") or "").strip()
                yield {"category": category, "filename": filename, "caption": caption, "manifest_row": row_index}
        return

    for category in categories:
        folder = src / category
        if not folder.exists():
            continue
        for image in sorted(folder.iterdir()):
            if image.suffix.lower() in IMAGE_EXTS:
                yield {"category": category, "filename": image.name, "caption": "", "manifest_row": None}


def sidecar_caption(src: Path, image_path: Path) -> str:
    caption_path = image_path.with_suffix(".txt")
    if not caption_path.exists():
        caption_path = src / "captions" / f"{image_path.stem}.txt"
    if caption_path.exists():
        return caption_path.read_text(encoding="utf-8").strip()
    return ""


def save_contact_sheet(items: list[dict[str, Any]], output: Path, thumb_size: int = 220, max_items: int = 24) -> None:
    if not items:
        return
    selected = items[:max_items]
    cols = min(6, len(selected))
    rows = (len(selected) + cols - 1) // cols
    label_h = 42
    sheet = Image.new("RGB", (cols * thumb_size, rows * (thumb_size + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, item in enumerate(selected):
        x = (idx % cols) * thumb_size
        y = (idx // cols) * (thumb_size + label_h)
        try:
            with Image.open(item["path"]) as image:
                tile = image.convert("RGB")
                tile.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
                canvas = Image.new("RGB", (thumb_size, thumb_size), "white")
                canvas.paste(tile, ((thumb_size - tile.width) // 2, (thumb_size - tile.height) // 2))
                sheet.paste(canvas, (x, y + label_h))
        except Exception:
            draw.rectangle((x, y + label_h, x + thumb_size - 1, y + label_h + thumb_size - 1), fill=(255, 220, 220))
        draw.rectangle((x, y, x + thumb_size - 1, y + label_h - 1), fill=(245, 245, 245))
        label = Path(item["path"]).name[:32]
        draw.text((x + 6, y + 7), label, fill=(20, 20, 20))
        draw.text((x + 6, y + 24), f"{item.get('width','?')}x{item.get('height','?')}", fill=(80, 80, 80))
    sheet.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit dataset trước khi prepare/train LoRA.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None, help="Mặc định: dataset_audits/<config>/<timestamp>")
    parser.add_argument("--near-duplicate-threshold", type=int, default=4, help="aHash Hamming distance <= ngưỡng sẽ bị cảnh báo")
    parser.add_argument("--no-contact-sheets", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    env = read_env(config_path)
    src = Path(env.get("DATASET_SOURCE", "")).expanduser()
    if not src.exists():
        raise SystemExit(f"Không thấy DATASET_SOURCE: {src}")
    categories = env.get("CATEGORIES", "front angle_45 side macro wearing").split()
    allowed = set(categories)
    allow_extra = env.get("ALLOW_EXTRA_CATEGORIES", "0") == "1"
    manifest_raw = env.get("DATASET_MANIFEST", "")
    manifest = Path(manifest_raw) if manifest_raw else None
    if manifest and not manifest.exists():
        raise SystemExit(f"Không thấy DATASET_MANIFEST: {manifest}")

    project_dir = Path(__file__).resolve().parent
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.output) if args.output else project_dir / "dataset_audits" / config_path.stem / stamp
    out.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    warnings: list[str] = []
    items: list[dict[str, Any]] = []
    counts = {category: 0 for category in categories}
    hashes: dict[str, str] = {}
    ahashes: list[tuple[str, int, str]] = []
    near_duplicates: list[dict[str, Any]] = []

    trigger = env.get("TRIGGER", "").lower()
    product_class = env.get("PRODUCT_CLASS", "").lower()
    identity_words = [w for w in re.findall(r"[a-z0-9]+", env.get("PRODUCT_IDENTITY", "").lower()) if len(w) > 3]
    identity_probe = set(identity_words[:12])

    for record in iter_records(src, categories, manifest):
        category = record["category"]
        filename = record["filename"]
        if not category or not filename:
            errors.append(f"Manifest thiếu filename/category ở row {record.get('manifest_row')}")
            continue
        if category not in allowed and not allow_extra:
            errors.append(f"Category ngoài CATEGORIES: {category!r} ở row/file {record.get('manifest_row') or filename}")
            continue
        image_path = find_manifest_image(src, filename, category) if manifest else src / category / filename
        if image_path is None or not image_path.exists():
            errors.append(f"Không thấy ảnh: category={category} filename={filename}")
            continue
        caption = record["caption"] or sidecar_caption(src, image_path)
        if not caption:
            errors.append(f"Thiếu caption: {image_path}")
            continue
        if trigger and trigger not in caption.lower():
            warnings.append(f"Caption thiếu trigger {trigger}: {image_path}")
        if product_class:
            class_tokens = set(re.findall(r"[a-z0-9]+", product_class))
            caption_tokens = set(re.findall(r"[a-z0-9]+", caption.lower()))
            if class_tokens and len(class_tokens & caption_tokens) < max(1, len(class_tokens) // 2):
                warnings.append(f"Caption có vẻ thiếu product_class: {image_path}")
        if identity_probe:
            caption_tokens = set(re.findall(r"[a-z0-9]+", caption.lower()))
            if len(identity_probe & caption_tokens) < max(2, len(identity_probe) // 4):
                warnings.append(f"Caption có vẻ thiếu identity: {image_path}")
        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                width, height = image.size
        except Exception as exc:
            errors.append(f"Ảnh lỗi: {image_path}: {exc}")
            continue
        sha = digest(image_path)
        if sha in hashes:
            errors.append(f"Ảnh trùng hash: {image_path} == {hashes[sha]}")
            continue
        hashes[sha] = str(image_path)
        ah = avg_hash(image_path)
        if ah is not None:
            for other_path, other_hash, other_category in ahashes:
                distance = hamming(ah, other_hash)
                if other_category == category and distance <= args.near_duplicate_threshold:
                    near_duplicates.append({"image": str(image_path), "near": other_path, "category": category, "distance": distance})
            ahashes.append((str(image_path), ah, category))
        counts.setdefault(category, 0)
        counts[category] += 1
        items.append({"path": str(image_path), "category": category, "caption": caption, "width": width, "height": height, "sha256": sha})

    for category, minimum in DEFAULT_MIN_COUNTS.items():
        if category in allowed and counts.get(category, 0) < minimum:
            warnings.append(f"Category {category} dưới khuyến nghị: {counts.get(category, 0)}/{minimum}")
    if near_duplicates:
        warnings.append(f"Có {len(near_duplicates)} cặp near-duplicate theo aHash; xem report.json")

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_category[item["category"]].append(item)
    if not args.no_contact_sheets:
        for category, category_items in by_category.items():
            save_contact_sheet(category_items, out / f"contact_sheet_{category}.jpg")

    report = {
        "config": str(config_path),
        "dataset_source": str(src),
        "manifest": str(manifest) if manifest else None,
        "categories": categories,
        "allow_extra_categories": allow_extra,
        "image_count": len(items),
        "category_counts": counts,
        "errors": errors,
        "warnings": warnings,
        "near_duplicates": near_duplicates[:100],
        "items": items,
        "status": "error" if errors else ("warning" if warnings else "ok"),
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"items", "near_duplicates"}}, ensure_ascii=False, indent=2))
    print(f"Audit output: {out}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
