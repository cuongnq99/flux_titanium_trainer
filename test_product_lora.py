#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Deprecated wrapper. Use test_lora_checkpoints.py for production review.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--lora", required=True, help="Checkpoint/final LoRA dir containing pytorch_lora_weights.safetensors")
    parser.add_argument("--trigger", required=True)
    parser.add_argument("--product-class", default="titanium eyeglasses")
    parser.add_argument("--output", required=True)
    parser.add_argument("--scale", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=6060)
    args = parser.parse_args()

    print("[WARN] test_product_lora.py is deprecated. Forwarding to test_lora_checkpoints.py.", file=sys.stderr)
    lora_path = Path(args.lora).resolve()
    if not (lora_path / "pytorch_lora_weights.safetensors").exists():
        raise SystemExit(f"Không thấy pytorch_lora_weights.safetensors trong: {lora_path}")
    output_dir = lora_path if lora_path.name == "final" else lora_path.parent
    checkpoint = "final" if lora_path == output_dir else lora_path.name
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "test_lora_checkpoints.py"),
        "--config",
        "configs/product.example.env",
        "--output-dir",
        str(output_dir),
        "--trigger",
        args.trigger,
        "--product-class",
        args.product_class,
        "--review-dir",
        args.output,
        "--checkpoints",
        checkpoint,
        "--scale",
        str(args.scale),
        "--seed",
        str(args.seed),
        "--prompt-suite",
        "basic",
        "--batch-size",
        "1",
    ]
    if args.model:
        cmd.extend(["--model", args.model])
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
