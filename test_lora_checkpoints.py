#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shlex
from pathlib import Path
from typing import Any


DEFAULT_PROMPTS = {
    "front": "studio product photograph of {base}, {identity}, exact front view, clean white background, symmetrical frame, product catalog accuracy",
    "three_quarter": "studio product photograph of {base}, {identity}, 45 degree three quarter view, accurate bridge, thin temples, product catalog accuracy",
    "side": "strict side profile product photograph of {base}, {identity}, accurate hinge, temple length and ear tip, clean white background, product catalog accuracy",
    "wearing": "controlled studio portrait of an Asian adult wearing the same exact {base}, {identity}, eyeglasses clearly visible, neutral expression, product fit accuracy",
    "macro": "macro product photograph of {base}, {identity}, hinge, clear nose pads, slim rim, realistic titanium texture, product catalog accuracy",
    "identity_stress": "lifestyle product photograph of the same exact {base}, {identity}, eyeglasses clearly visible, natural light, preserve exact frame shape and proportions",
}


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


def resolve_lora_dirs(output_dir: Path, requested: list[str]) -> list[tuple[str, Path]]:
    if requested == ["all"]:
        items = sorted(
            output_dir.glob("checkpoint-*"),
            key=lambda p: int(p.name.rsplit("-", 1)[-1]) if p.name.rsplit("-", 1)[-1].isdigit() else -1,
        )
        if (output_dir / "pytorch_lora_weights.safetensors").exists():
            items.append(output_dir)
        return [(p.name if p != output_dir else "final", p) for p in items]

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


def save_contact_sheet(images: list[tuple[str, Any]], output: Path, thumb_size: int = 384) -> None:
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
        draw.text((x + 8, 9), label, fill=(20, 20, 20))

    sheet.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test nhiều checkpoint LoRA FLUX để so sánh chất lượng.")
    parser.add_argument("--config", default="configs/dp60.env")
    parser.add_argument("--model", default=None)
    parser.add_argument("--output-dir", default=None, help="Thư mục train output chứa checkpoint-* và final LoRA.")
    parser.add_argument("--trigger", default=None)
    parser.add_argument("--product-class", default=None)
    parser.add_argument("--review-dir", default=None)
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=["checkpoint-500", "checkpoint-600", "checkpoint-700", "checkpoint-800", "final"],
        help='Ví dụ: --checkpoints checkpoint-600 checkpoint-700 final, hoặc "--checkpoints all".',
    )
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--scale", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--prompt", action="append", default=[], help="Prompt custom. Có thể dùng {base}.")
    args = parser.parse_args()

    env = read_env(Path(args.config))
    model = args.model or env.get("MODEL_NAME") or "black-forest-labs/FLUX.1-dev"
    output_dir = Path(args.output_dir or env.get("OUTPUT_DIR", ""))
    trigger = args.trigger or env.get("TRIGGER") or "despoints_dp60"
    product_class = args.product_class or env.get("PRODUCT_CLASS") or "titanium eyeglasses"
    identity = env.get("PRODUCT_IDENTITY") or product_class
    seed = args.seed if args.seed is not None else int(env.get("SEED", "6060"))
    project_dir = Path(__file__).resolve().parent
    product_code = env.get("PRODUCT_CODE", "product").lower()
    review_dir = Path(args.review_dir or project_dir / "reviews" / f"{product_code}_checkpoint_review")
    review_dir.mkdir(parents=True, exist_ok=True)

    if not output_dir.exists():
        raise SystemExit(f"Không thấy OUTPUT_DIR: {output_dir}")

    lora_dirs = resolve_lora_dirs(output_dir, args.checkpoints)
    base = f"{trigger} {product_class}"
    prompts = {k: v.format(base=base, identity=identity) for k, v in DEFAULT_PROMPTS.items()}
    for idx, prompt in enumerate(args.prompt, start=1):
        prompts[f"custom_{idx}"] = prompt.format(base=base, identity=identity)

    print(f"Model: {model}")
    print(f"Output train: {output_dir}")
    print(f"Review output: {review_dir}")
    print("Checkpoints:", ", ".join(name for name, _ in lora_dirs))

    import torch
    from diffusers import FluxPipeline

    pipe = FluxPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()

    manifest = {
        "model": model,
        "output_dir": str(output_dir),
        "trigger": trigger,
        "product_class": product_class,
        "identity": identity,
        "seed": seed,
        "steps": args.steps,
        "guidance": args.guidance,
        "scale": args.scale,
        "height": args.height,
        "width": args.width,
        "items": [],
    }
    prompt_images: dict[str, list[tuple[str, Image.Image]]] = {name: [] for name in prompts}

    for ckpt_name, lora_path in lora_dirs:
        print(f"\n==> Testing {ckpt_name}: {lora_path}")
        ckpt_dir = review_dir / ckpt_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        if hasattr(pipe, "unload_lora_weights"):
            pipe.unload_lora_weights()
        pipe.load_lora_weights(str(lora_path))

        for prompt_name, prompt in prompts.items():
            generator = torch.Generator("cpu").manual_seed(seed)
            image = pipe(
                prompt,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                height=args.height,
                width=args.width,
                generator=generator,
                joint_attention_kwargs={"scale": args.scale},
            ).images[0]

            filename = f"{prompt_name}_seed{seed}.png"
            image_path = ckpt_dir / filename
            image.save(image_path)
            prompt_images[prompt_name].append((ckpt_name, image))
            manifest["items"].append(
                {
                    "checkpoint": ckpt_name,
                    "lora": str(lora_path),
                    "file": str(image_path),
                    "prompt_name": prompt_name,
                    "prompt": prompt,
                }
            )
            print(f"Saved {image_path}")

    for prompt_name, images in prompt_images.items():
        save_contact_sheet(images, review_dir / f"compare_{prompt_name}.jpg")

    (review_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone. Mở thư mục review để so sánh: {review_dir}")


if __name__ == "__main__":
    main()
