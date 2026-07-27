#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_CATEGORIES = ("front", "angle_45", "side", "macro", "wearing")
PROTECTED_OUTPUTS = {Path("/"), Path("/workspace"), Path("/workspace/datasets"), Path("/workspace/prepared"), Path("/workspace/output")}
STOPWORDS = {
    "a", "an", "and", "the", "of", "with", "to", "from", "for", "on", "in",
    "very", "same", "exact", "product", "products", "photo", "photograph",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def keyword_set(value: str) -> set[str]:
    return {token for token in norm_text(value).split() if len(token) > 2 and token not in STOPWORDS}


def parse_category_repeats(value: str) -> dict[str, int]:
    repeats: dict[str, int] = {}
    for chunk in value.split():
        if not chunk.strip():
            continue
        if ":" not in chunk:
            raise SystemExit(f"CATEGORY_REPEATS item sai định dạng: {chunk}. Dùng dạng side:2 wearing:2")
        category, raw_repeat = chunk.split(":", 1)
        try:
            repeat = int(raw_repeat)
        except ValueError as exc:
            raise SystemExit(f"Repeat không phải số nguyên trong: {chunk}") from exc
        if repeat < 1:
            raise SystemExit(f"Repeat phải >= 1 trong: {chunk}")
        repeats[category] = repeat
    return repeats


def find_manifest_image(src: Path, filename: str, category: str, image_exts: set[str]) -> Path | None:
    raw = Path(filename)
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend([src / category / filename, src / filename, src / raw])
    if raw.suffix:
        candidates.extend(src.glob(f"*/{raw.name}"))
    else:
        for ext in image_exts:
            candidates.extend([src / category / f"{filename}{ext}", src / category / f"{filename}{ext.upper()}"])
    for candidate in candidates:
        if candidate.exists() and candidate.is_file() and candidate.suffix.lower() in image_exts:
            return candidate
    return None


def iter_manifest_records(src: Path, manifest: Path, image_exts: set[str]):
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_index, row in enumerate(reader, start=2):
            keep = (row.get("keep") or row.get("decision") or "yes").strip().lower()
            if keep in {"no", "reject", "false", "0", "skip"}:
                continue
            category = (row.get("category") or "").strip()
            filename = (row.get("filename") or row.get("file_name") or row.get("image") or "").strip()
            if not category or not filename:
                raise SystemExit(f"Manifest thiếu filename/category ở dòng {row_index}: {manifest}")
            image_path = find_manifest_image(src, filename, category, image_exts)
            if image_path is None:
                raise SystemExit(f"Manifest trỏ ảnh không tồn tại ở dòng {row_index}: category={category} filename={filename}")
            caption = (row.get("caption") or row.get("text") or "").strip()
            yield category, image_path, caption, row_index


def iter_folder_records(src: Path, categories: list[str], image_exts: set[str]):
    for category in categories:
        folder = src / category
        if not folder.exists():
            print(f"[WARN] thiếu thư mục {category}: {folder}")
            continue
        for source_image in sorted(folder.iterdir()):
            if source_image.suffix.lower() not in image_exts:
                continue
            yield category, source_image, "", None


def identity_is_covered(caption: str, identity: str, token_threshold: float = 0.55, phrase_threshold: float = 0.45) -> bool:
    """Return True when caption already carries enough product identity.

    `smart` mode should prevent obvious duplicate captions. Product captions often use
    slightly different wording, so exact full-string matching is too strict. We combine
    phrase coverage and keyword coverage to decide whether appending the full identity
    would mostly repeat what is already present.
    """
    parts = [part.strip() for part in identity.split(",") if part.strip()]
    if not parts:
        return True

    caption_norm = norm_text(caption)
    phrase_hits = sum(1 for part in parts if norm_text(part) in caption_norm)
    phrase_ratio = phrase_hits / len(parts)

    identity_keywords = keyword_set(identity)
    if not identity_keywords:
        return True
    caption_keywords = keyword_set(caption)
    token_ratio = len(identity_keywords & caption_keywords) / len(identity_keywords)

    return phrase_ratio >= phrase_threshold or token_ratio >= token_threshold


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def assert_safe_output(src: Path, out: Path, overwrite: bool) -> None:
    src = src.resolve()
    out = out.resolve()
    if not overwrite:
        return
    if out in PROTECTED_OUTPUTS or out == Path.home().resolve():
        raise SystemExit(f"Refuse overwrite protected output path: {out}")
    if out == src or is_relative_to(src, out):
        raise SystemExit(f"Refuse overwrite because output would contain/delete source dataset: output={out} source={src}")
    if len(out.parts) < 4:
        raise SystemExit(f"Refuse overwrite suspiciously broad output path: {out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chuẩn bị dataset Product LoRA cho gọng kính Despoints")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trigger", required=True)
    parser.add_argument("--product-class", default="titanium eyeglasses")
    parser.add_argument("--identity-description", default="", help="Mô tả cố định đặc điểm nhận dạng sản phẩm để nối vào caption")
    parser.add_argument(
        "--identity-append-mode",
        choices=["smart", "always", "off"],
        default="smart",
        help="smart = chỉ nối identity khi caption chưa bao phủ đủ; always = luôn nối nếu chưa có nguyên chuỗi; off = không nối",
    )
    parser.add_argument("--fail-on-identity-appended", action="store_true", help="Dừng prepare nếu có caption bị nối PRODUCT_IDENTITY")
    parser.add_argument("--categories", nargs="+", default=list(DEFAULT_CATEGORIES))
    parser.add_argument("--manifest", type=Path, default=None, help="CSV manifest_train.csv làm source of truth; caption trong manifest sẽ được ưu tiên")
    parser.add_argument("--category-repeats", default="", help="Repeat metadata theo category, ví dụ: side:2 wearing:2")
    parser.add_argument("--allow-extra-categories", action="store_true", help="Cho phép manifest chứa category ngoài --categories")
    parser.add_argument("--exclude-synthetic", action="store_true")
    parser.add_argument("--max-synthetic-ratio", type=float, default=0.15)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--normalize-jpeg", action="store_true", help="Chuyển ảnh sang RGB JPEG, giữ nguyên tỷ lệ")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src = args.source.resolve()
    out = args.output.resolve()
    images = out / "images"

    if not src.exists():
        raise SystemExit(f"Không thấy dataset: {src}")
    assert_safe_output(src, out, args.overwrite)
    if out.exists() and args.overwrite:
        shutil.rmtree(out)
    images.mkdir(parents=True, exist_ok=True)

    rows = []
    seen: dict[str, str] = {}
    stats = {category: 0 for category in args.categories}
    weighted_stats = {category: 0 for category in args.categories}
    synthetic = 0
    skipped = {"duplicate": [], "missing_caption": [], "invalid": [], "synthetic": []}
    identity_appended = []
    category_repeats = parse_category_repeats(args.category_repeats)
    index = 0

    manifest_path = args.manifest.resolve() if args.manifest else None
    allowed_categories = set(args.categories)
    if manifest_path is not None and not manifest_path.exists():
        raise SystemExit(f"Không thấy manifest: {manifest_path}")
    source_records = (
        iter_manifest_records(src, manifest_path, IMAGE_EXTS)
        if manifest_path is not None
        else iter_folder_records(src, args.categories, IMAGE_EXTS)
    )

    for category, source_image, manifest_caption, manifest_row in source_records:
        if category not in allowed_categories and not args.allow_extra_categories:
            where = f"manifest row {manifest_row}" if manifest_row else str(source_image)
            raise SystemExit(
                f"Category ngoài CATEGORIES: {category!r} ở {where}. "
                "Sửa CATEGORIES hoặc set ALLOW_EXTRA_CATEGORIES=1 nếu cố ý."
            )
        if category not in stats:
            stats[category] = 0
            weighted_stats[category] = 0

        is_syn = "SYN" in source_image.stem.upper() or "SYNTH" in source_image.stem.upper()
        if is_syn and args.exclude_synthetic:
            skipped["synthetic"].append(str(source_image))
            continue

        caption_path = source_image.with_suffix(".txt")
        if not caption_path.exists():
            caption_path = src / "captions" / f"{source_image.stem}.txt"
        caption = manifest_caption
        if not caption:
            if not caption_path.exists() or not caption_path.read_text(encoding="utf-8").strip():
                skipped["missing_caption"].append(str(source_image))
                continue
            caption = caption_path.read_text(encoding="utf-8").strip()
        identity = args.identity_description.strip()
        if args.trigger.lower() not in caption.lower():
            caption = f"{args.trigger} {args.product_class}, {caption}"

        appended_identity = False
        if identity and args.identity_append_mode != "off":
            if args.identity_append_mode == "always":
                should_append = identity.lower() not in caption.lower()
            else:
                should_append = not identity_is_covered(caption, identity)
            if should_append:
                caption = f"{caption}, {identity}"
                appended_identity = True

        try:
            with Image.open(source_image) as im:
                im.verify()
            with Image.open(source_image) as im:
                width, height = im.size
        except Exception as exc:
            skipped["invalid"].append(f"{source_image}: {exc}")
            continue

        image_digest = digest(source_image)
        if image_digest in seen:
            skipped["duplicate"].append([str(source_image), seen[image_digest]])
            continue

        seen[image_digest] = str(source_image)
        index += 1
        ext = ".jpg" if args.normalize_jpeg else source_image.suffix.lower()
        name = f"{index:04d}_{category}_{source_image.stem}{ext}"
        dst = images / name
        if args.normalize_jpeg:
            with Image.open(source_image) as im:
                im.convert("RGB").save(dst, quality=95, subsampling=0)
        else:
            shutil.copy2(source_image, dst)

        repeat = category_repeats.get(category, 1)
        record = {
            "file_name": f"images/{name}",
            "text": caption,
            "category": category,
            "synthetic": is_syn,
            "width": width,
            "height": height,
            "source_image": str(source_image),
            "source_caption": str(caption_path) if caption_path.exists() else None,
            "manifest": str(manifest_path) if manifest_path else None,
            "manifest_row": manifest_row,
            "sha256": image_digest,
            "identity_appended": appended_identity,
            "repeat": repeat,
        }
        rows.append(record)
        if appended_identity:
            identity_appended.append({"source_image": str(source_image), "source_caption": str(caption_path), "text": caption})
        stats[category] += 1
        weighted_stats[category] += repeat
        synthetic += int(is_syn)

    ratio = synthetic / max(1, len(rows))
    report = {
        "trigger": args.trigger,
        "product_class": args.product_class,
        "identity_append_mode": args.identity_append_mode,
        "identity_appended_count": len(identity_appended),
        "identity_appended_examples": identity_appended[:10],
        "image_count": len(rows),
        "category_counts": stats,
        "category_repeats": category_repeats,
        "allow_extra_categories": args.allow_extra_categories,
        "weighted_image_count": sum(row["repeat"] for row in rows),
        "weighted_category_counts": weighted_stats,
        "manifest": str(manifest_path) if manifest_path else None,
        "synthetic_count": synthetic,
        "synthetic_ratio": round(ratio, 4),
        "synthetic_ratio_warning": ratio > args.max_synthetic_ratio,
        "skipped_counts": {key: len(value) for key, value in skipped.items()},
        "records": rows,
    }

    with (out / "metadata.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            for _ in range(row["repeat"]):
                handle.write(json.dumps({"file_name": row["file_name"], "text": row["text"]}, ensure_ascii=False) + "\n")
    (out / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "skipped_report.json").write_text(json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({key: value for key, value in report.items() if key != "records"}, ensure_ascii=False, indent=2))
    if args.fail_on_identity_appended and identity_appended:
        raise SystemExit(f"Có {len(identity_appended)} caption bị nối PRODUCT_IDENTITY; dừng để tránh train caption lặp.")
    if len(rows) < 30:
        print("[WARN] Dataset dưới 30 ảnh: nguy cơ underfit hoặc overfit cao.")
    if stats.get("side", 0) < 8:
        print("[WARN] Side profile dưới 8 ảnh.")
    if ratio > args.max_synthetic_ratio:
        print("[WARN] Tỷ lệ ảnh synthetic vượt ngưỡng cấu hình.")


if __name__ == "__main__":
    main()
