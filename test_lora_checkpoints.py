#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shlex
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_PROMPTS = {
    "front_token_only": "studio product photograph of {token}, exact front view, clean white background, product catalog accuracy",
    "front_identity": "studio product photograph of {base}, {identity}, exact front view, clean white background, symmetrical frame, product catalog accuracy",
    "three_quarter_left": "studio product photograph of {base}, {identity}, left 45 degree three quarter view, accurate bridge, thin temples, product catalog accuracy",
    "three_quarter_right": "studio product photograph of {base}, {identity}, right 45 degree three quarter view, accurate bridge, thin temples, product catalog accuracy",
    "side_left": "strict left side profile product photograph of {base}, {identity}, accurate hinge, temple length and ear tip, clean white background, product catalog accuracy",
    "side_right": "strict right side profile product photograph of {base}, {identity}, accurate hinge, temple length and ear tip, clean white background, product catalog accuracy",
    "wearing_token_only": "controlled studio portrait of an adult wearing {token}, eyeglasses clearly visible, neutral expression, product fit accuracy",
    "wearing_front": "controlled studio front portrait of an adult wearing the same exact {base}, {identity}, eyeglasses clearly visible, neutral expression, product fit accuracy",
    "wearing_three_quarter": "controlled studio 3/4 portrait of an adult wearing the same exact {base}, {identity}, eyeglasses clearly visible, neutral expression, product fit accuracy",
    "wearing_side": "controlled studio side profile portrait of an adult wearing the same exact {base}, {identity}, eyeglasses clearly visible, product fit accuracy",
    "macro_hinge": "macro product photograph of {base}, {identity}, hinge, clear nose pads, slim rim, realistic titanium texture, product catalog accuracy",
    "macro_temple_tip": "macro product photograph of {base}, {identity}, slim temple and black temple tip detail, realistic titanium texture, product catalog accuracy",
    "product_lifestyle": "lifestyle product photograph of {base}, {identity}, eyeglasses placed on a clean desk, natural light, preserve exact frame shape and proportions",
    "wearing_stress": "outdoor portrait of a different adult wearing the same exact {base}, {identity}, eyeglasses clearly visible, natural light, preserve exact frame shape and proportions",
}

MINIMAL_PROMPTS = {
    key: DEFAULT_PROMPTS[key]
    for key in ["front_token_only", "side_left", "wearing_token_only", "macro_hinge"]
}

BASIC_PROMPTS = {
    key: DEFAULT_PROMPTS[key]
    for key in ["front_token_only", "front_identity", "three_quarter_left", "side_left", "wearing_token_only", "wearing_three_quarter", "macro_hinge", "product_lifestyle"]
}

PROMPT_SUITES = {
    "none": {},
    "minimal": MINIMAL_PROMPTS,
    "basic": BASIC_PROMPTS,
    "full": DEFAULT_PROMPTS,
}


def load_prompt_templates(prompt_file: Path | None, suite_name: str) -> tuple[dict[str, str], str | None]:
    """Load built-in prompts or an external JSON prompt suite.

    JSON formats supported:
      {"prompts": {"name": "template"}}
      {"suites": {"minimal": {"name": "template"}, "basic": {...}}}
    """
    if prompt_file is None:
        if suite_name not in PROMPT_SUITES:
            raise SystemExit(f"Prompt suite không hợp lệ: {suite_name}. Built-in: {', '.join(PROMPT_SUITES)}")
        return PROMPT_SUITES[suite_name], None

    if not prompt_file.exists():
        raise SystemExit(f"Không thấy prompt file: {prompt_file}")
    data = json.loads(prompt_file.read_text(encoding="utf-8"))
    if "suites" in data:
        suites = data["suites"]
        if suite_name not in suites:
            raise SystemExit(f"Prompt file {prompt_file} không có suite {suite_name!r}. Có: {', '.join(sorted(suites))}")
        prompts = suites[suite_name]
    elif "prompts" in data:
        prompts = data["prompts"]
    else:
        prompts = data
    if not isinstance(prompts, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in prompts.items()):
        raise SystemExit(f"Prompt file sai định dạng: {prompt_file}")
    return dict(prompts), str(prompt_file)


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values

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


def scale_label(scale: float | None) -> str:
    if scale is None:
        return "control"
    return str(scale).replace(".", "p")


def resolve_lora_dirs(output_dir: Path, requested: list[str]) -> list[tuple[str, Path]]:
    if requested == ["all"]:
        items = sorted(
            output_dir.glob("checkpoint-*"),
            key=lambda item: int(item.name.rsplit("-", 1)[-1]) if item.name.rsplit("-", 1)[-1].isdigit() else -1,
        )
        if (output_dir / "pytorch_lora_weights.safetensors").exists():
            items.append(output_dir)
        return [(item.name if item != output_dir else "final", item) for item in items]

    resolved: list[tuple[str, Path]] = []
    for item in requested:
        if item == "final":
            path = output_dir
            name = "final"
        else:
            path = output_dir / item if not Path(item).is_absolute() else Path(item)
            name = path.name
        if not (path / "pytorch_lora_weights.safetensors").exists():
            raise SystemExit(f"Không thấy LoRA weight trong: {path}")
        resolved.append((name, path))
    return resolved


def save_contact_sheet(images: list[tuple[str, Any]], output: Path, thumb_size: int = 320) -> None:
    if not images:
        return

    from PIL import Image, ImageDraw

    label_h = 34
    width = thumb_size * len(images)
    height = thumb_size + label_h
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    for idx, (label, image) in enumerate(images):
        tile = image.convert("RGB").resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        x = idx * thumb_size
        sheet.paste(tile, (x, label_h))
        draw.rectangle((x, 0, x + thumb_size - 1, label_h - 1), fill=(245, 245, 245))
        draw.text((x + 8, 9), label[:42], fill=(20, 20, 20))

    sheet.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test nhiều checkpoint LoRA FLUX để so sánh chất lượng.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--output-dir", default=None, help="Thư mục train output chứa checkpoint-* và final LoRA.")
    parser.add_argument("--trigger", default=None)
    parser.add_argument("--product-class", default=None)
    parser.add_argument("--review-dir", default=None)
    parser.add_argument("--no-timestamp-review", action="store_true", help="Ghi trực tiếp vào review dir thay vì tạo subfolder timestamp.")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=["all"],
        help='Ví dụ: --checkpoints checkpoint-400 checkpoint-600 final. Mặc định: all = toàn bộ checkpoint-* và final nếu có.',
    )
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--scale", type=float, default=0.9, help="LoRA scale khi không truyền --scales.")
    parser.add_argument("--scales", type=float, nargs="+", default=None, help="Test nhiều LoRA scale, ví dụ --scales 0.8 1.0 1.2")
    parser.add_argument("--seed", type=int, default=None, help="Seed khi không truyền --seeds.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Test nhiều seed, ví dụ --seeds 6061 6062 6063")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1, help="Số prompt render song song mỗi lần. Với FLUX + RTX 5090 32GB, nên để 1 khi CPU offload.")
    parser.add_argument("--cpu-offload", action="store_true", help="Bật CPU offload. Giữ lại để tương thích; hiện là mặc định an toàn.")
    parser.add_argument("--full-gpu", action="store_true", help="Thử đưa toàn bộ FLUX pipeline lên GPU. Có thể OOM trên GPU 32GB.")
    parser.add_argument("--include-control", action="store_true", help="Sinh thêm ảnh FLUX gốc không gắn LoRA để làm đối chứng.")
    parser.add_argument("--prompt-suite", default=None, help="minimal=4 prompt gọn; basic=8; full=14; none=chỉ dùng --prompt custom. Có thể dùng suite trong --prompt-file.")
    parser.add_argument("--prompt-file", default=None, help="JSON prompt suite. Nếu bỏ trống, dùng REVIEW_PROMPT_SUITE trong config nếu có, rồi fallback built-in.")
    parser.add_argument("--prompt", action="append", default=[], help="Prompt custom. Có thể dùng {base}, {token}, {identity}.")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in kế hoạch và số ảnh sẽ tạo, không load model/render.")
    parser.add_argument("--no-contact-sheets", action="store_true", help="Không tạo compare_*.jpg, chỉ lưu PNG riêng lẻ và manifest.")
    args = parser.parse_args()

    if args.batch_size < 1:
        raise SystemExit("--batch-size phải >= 1")

    config_path = Path(args.config)
    env = read_env(config_path)
    model = args.model or env.get("MODEL_NAME") or "black-forest-labs/FLUX.1-dev"
    output_dir = Path(args.output_dir or env.get("OUTPUT_DIR", ""))
    trigger = args.trigger or env.get("TRIGGER") or "despoints_dp60"
    product_class = args.product_class or env.get("PRODUCT_CLASS") or "titanium eyeglasses"
    identity = env.get("PRODUCT_IDENTITY") or product_class
    default_seed = args.seed if args.seed is not None else int(env.get("SEED", "6060"))
    seeds = args.seeds or [default_seed]
    scales = args.scales or [args.scale]
    project_dir = Path(__file__).resolve().parent
    config_stem = config_path.stem
    review_root = Path(args.review_dir or project_dir / "reviews" / f"{config_stem}_checkpoint_review")
    if args.no_timestamp_review:
        review_dir = review_root
    else:
        review_dir = review_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.dry_run and args.checkpoints != ["all"]:
        lora_dirs = [(item, output_dir / item) for item in args.checkpoints]
    elif not output_dir.exists():
        raise SystemExit(f"Không thấy OUTPUT_DIR: {output_dir}")
    else:
        lora_dirs = resolve_lora_dirs(output_dir, args.checkpoints)
    base = f"{trigger} {product_class}"
    prompt_suite = args.prompt_suite or "minimal"
    prompt_file_raw = args.prompt_file or env.get("REVIEW_PROMPT_SUITE") or ""
    prompt_file = Path(prompt_file_raw) if prompt_file_raw else None
    prompt_templates, resolved_prompt_file = load_prompt_templates(prompt_file, prompt_suite)
    prompts = {key: value.format(base=base, token=trigger, identity=identity) for key, value in prompt_templates.items()}
    for idx, prompt in enumerate(args.prompt, start=1):
        prompts[f"custom_{idx}"] = prompt.format(base=base, token=trigger, identity=identity)
    if not prompts:
        raise SystemExit("Không có prompt nào để test. Dùng --prompt-suite minimal/basic/full hoặc truyền ít nhất một --prompt.")

    print(f"Model: {model}")
    print(f"Output train: {output_dir}")
    print(f"Review output: {review_dir}")
    print("Checkpoints:", ", ".join(name for name, _ in lora_dirs))
    print("Seeds:", ", ".join(map(str, seeds)))
    print("LoRA scales:", ", ".join(map(str, scales)))
    print("Prompt suite:", prompt_suite)
    if resolved_prompt_file:
        print("Prompt file:", resolved_prompt_file)
    group_count = len(lora_dirs) * len(scales) + (1 if args.include_control else 0)
    png_count = group_count * len(seeds) * len(prompts)
    compare_count = 0 if args.no_contact_sheets else len(prompts) * len(seeds) * (len(scales) + (1 if args.include_control else 0))
    print(f"Planned PNG images: {png_count}")
    print(f"Planned compare JPGs: {compare_count}")
    if args.dry_run:
        print("Dry run only; no model loaded and no files written.")
        return

    review_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from diffusers import FluxPipeline

    pipe = FluxPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
    if args.full_gpu:
        pipe.to("cuda")
        print("Inference mode: full GPU requested (nhanh hơn, nhưng có thể OOM trên 32GB)")
    else:
        pipe.enable_model_cpu_offload()
        print("Inference mode: CPU offload enabled (an toàn cho FLUX trên GPU 32GB)")

    manifest = {
        "model": model,
        "output_dir": str(output_dir),
        "trigger": trigger,
        "product_class": product_class,
        "identity": identity,
        "seeds": seeds,
        "steps": args.steps,
        "guidance": args.guidance,
        "scales": scales,
        "height": args.height,
        "width": args.width,
        "batch_size": args.batch_size,
        "cpu_offload": True and not args.full_gpu,
        "full_gpu": args.full_gpu,
        "include_control": args.include_control,
        "review_root": str(review_root),
        "review_dir": str(review_dir),
        "timestamped_review": not args.no_timestamp_review,
        "prompt_suite": prompt_suite,
        "prompt_file": resolved_prompt_file,
        "no_contact_sheets": args.no_contact_sheets,
        "planned_png_images": png_count,
        "prompts": prompts,
        "items": [],
    }
    prompt_images: dict[str, list[tuple[str, Any]]] = {}

    def render_group(group_name: str, lora_path: Path | None, scale: float | None) -> None:
        print(f"\n==> Testing {group_name}" + (f": {lora_path}" if lora_path else " (no LoRA control)"))
        group_dir = review_dir / group_name
        group_dir.mkdir(parents=True, exist_ok=True)

        if hasattr(pipe, "unload_lora_weights"):
            pipe.unload_lora_weights()
        if lora_path is not None:
            pipe.load_lora_weights(str(lora_path))

        for seed in seeds:
            prompt_items = list(prompts.items())
            for start in range(0, len(prompt_items), args.batch_size):
                batch = prompt_items[start : start + args.batch_size]
                batch_names = [name for name, _ in batch]
                batch_prompts = [prompt for _, prompt in batch]
                batch_seeds = [seed + start + idx for idx in range(len(batch))]
                generators = [torch.Generator("cpu").manual_seed(actual_seed) for actual_seed in batch_seeds]
                call_kwargs = {
                    "prompt": batch_prompts if len(batch_prompts) > 1 else batch_prompts[0],
                    "num_inference_steps": args.steps,
                    "guidance_scale": args.guidance,
                    "height": args.height,
                    "width": args.width,
                    "generator": generators if len(generators) > 1 else generators[0],
                }
                if scale is not None:
                    call_kwargs["joint_attention_kwargs"] = {"scale": scale}
                images = pipe(**call_kwargs).images

                for prompt_name, prompt, actual_seed, image in zip(batch_names, batch_prompts, batch_seeds, images):
                    scale_name = scale_label(scale)
                    filename = f"{prompt_name}_seed{actual_seed}_scale{scale_name}.png"
                    image_path = group_dir / filename
                    image.save(image_path)
                    compare_key = f"{prompt_name}_seed{actual_seed}_scale{scale_name}"
                    prompt_images.setdefault(compare_key, []).append((group_name, image))
                    manifest["items"].append(
                        {
                            "checkpoint": group_name,
                            "lora": str(lora_path) if lora_path else None,
                            "file": str(image_path),
                            "prompt_name": prompt_name,
                            "prompt": prompt,
                            "seed": seed,
                            "actual_seed": actual_seed,
                            "scale": scale,
                        }
                    )
                    print(f"Saved {image_path}")

    if args.include_control:
        render_group("control_no_lora", None, None)

    for ckpt_name, lora_path in lora_dirs:
        for scale in scales:
            group_name = ckpt_name if len(scales) == 1 else f"{ckpt_name}_scale{scale_label(scale)}"
            render_group(group_name, lora_path, scale)

    if not args.no_contact_sheets:
        for compare_key, images in prompt_images.items():
            save_contact_sheet(images, review_dir / f"compare_{compare_key}.jpg")

    (review_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone. Mở thư mục review để so sánh: {review_dir}")


if __name__ == "__main__":
    main()
