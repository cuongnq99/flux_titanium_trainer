#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PACKAGES = ["torch", "diffusers", "transformers", "peft", "accelerate", "bitsandbytes", "datasets", "pillow"]


def run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        return subprocess.check_output(cmd, cwd=str(cwd) if cwd else None, stderr=subprocess.STDOUT, text=True).strip()
    except Exception:
        return None


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            versions[package] = md.version(package)
        except md.PackageNotFoundError:
            versions[package] = None
    return versions


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Python/CUDA/Diffusers environment for FLUX LoRA training.")
    parser.add_argument("--diffusers-dir", default="/workspace/diffusers")
    parser.add_argument("--output", default=None, help="Mặc định: environment_reports/<timestamp>.json")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "packages": package_versions(),
        "diffusers_dir": args.diffusers_dir,
        "diffusers_commit": run(["git", "rev-parse", "HEAD"], Path(args.diffusers_dir)) if Path(args.diffusers_dir).exists() else None,
        "diffusers_status": run(["git", "status", "--short"], Path(args.diffusers_dir)) if Path(args.diffusers_dir).exists() else None,
        "nvidia_smi": run(["nvidia-smi"]),
        "checks": [],
        "warnings": [],
        "errors": [],
    }

    try:
        import torch
        report["torch"] = {
            "version": torch.__version__,
            "cuda_wheel": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report["gpu"] = {
                "name": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "vram_gib": round(props.total_memory / 1024**3, 2),
                "bf16_supported": torch.cuda.is_bf16_supported(),
            }
            if not torch.cuda.is_bf16_supported():
                report["warnings"].append("GPU/PyTorch không báo bf16_supported; mixed_precision=bf16 có thể không phù hợp.")
        else:
            message = "PyTorch không thấy CUDA GPU. CPU pod setup được, nhưng train cần GPU pod."
            (report["errors"] if args.require_gpu else report["warnings"]).append(message)
    except Exception as exc:
        report["errors"].append(f"Không import được torch: {exc}")

    for package in ["diffusers", "accelerate", "datasets", "transformers", "peft"]:
        if report["packages"].get(package) is None:
            report["errors"].append(f"Thiếu package: {package}")
    if report["packages"].get("bitsandbytes") is None:
        report["warnings"].append("Thiếu bitsandbytes; train sẽ fallback AdamW thường, chậm/tốn VRAM hơn.")
    if report["diffusers_commit"] is None:
        report["warnings"].append("Không lấy được diffusers commit; môi trường chưa đủ reproducible.")

    report["status"] = "error" if report["errors"] else ("warning" if report["warnings"] else "ok")
    out = Path(args.output) if args.output else Path(__file__).resolve().parent / "environment_reports" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "nvidia_smi"}, ensure_ascii=False, indent=2))
    print(f"Environment report: {out}")
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
