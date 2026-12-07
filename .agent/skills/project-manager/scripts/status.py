"""Minimal project & model status inspector for Space_DP.

Usage:
    python .agent/skills/project-manager/scripts/status.py
"""

from pathlib import Path
import re

try:
    import yaml
except ImportError:
    yaml = None


def _read_config_summary(cfg_path: Path) -> dict[str, str]:
    text = cfg_path.read_text(encoding="utf-8")
    if yaml is not None:
        cfg = yaml.safe_load(text) or {}
        model_cfg = cfg.get("model", {})
        dist_cfg = cfg.get("distillation", {})
        y2m = dist_cfg.get("yolo_to_mobilenet", {}).get("run_name", "cnn_from_yolov8")
        d2s = dist_cfg.get("dino_to_student", {}).get("run_name", "vit_from_foundation")
        vit_arch = model_cfg.get("vit_student", {}).get("arch", "tiny_vit")
        return {
            "type": str(model_cfg.get("type")),
            "vit_arch": str(vit_arch),
            "dist_outputs": f"{y2m}_<ts>/ | {d2s}_<ts>/",
        }

    def _find(key: str) -> str:
        m = re.search(rf"^\s*{re.escape(key)}:\s*([^\n#]+)", text, re.MULTILINE)
        return m.group(1).strip().strip('"\'') if m else "unknown"

    return {
        "type": _find("type"),
        "vit_arch": _find("arch"),
        "dist_outputs": "cnn_from_yolov8.pt | vit_from_foundation.pt",
    }


def main() -> None:
    root = Path(__file__).resolve().parents[4]
    print(f"=== Space_DP Project Status ({root}) ===\n")

    # 1. Config summary
    cfg_path = root / "config" / "config.yaml"
    if cfg_path.is_file():
        info = _read_config_summary(cfg_path)
        print("[Config] config/config.yaml")
        print(f"  model.type        : {info['type']}")
        print(f"  vit_student.arch  : {info['vit_arch']}")
        print(f"  distill outputs   : {info['dist_outputs']}")
    else:
        print("[Config] MISSING config/config.yaml")

    # 2. Kaggle xView Dataset
    xview_cfg_dir = root / "DATASET_MIDTERM" / "kaggle" / "input" / "xview-yolo-dataset" / "YOLO_cfg"
    print("\n[Dataset] Kaggle xView")
    for split in ("train", "val", "test"):
        mf = xview_cfg_dir / f"{split}.txt"
        count = sum(1 for l in mf.read_text(encoding="utf-8").splitlines() if l.strip()) if mf.is_file() else 0
        print(f"  {split:<12}: {count} images" if mf.is_file() else f"  {split:<12}: missing")

    # 3. Checkpoints
    ckpt_root = root / "checkpoints"
    print("\n[Checkpoints]")
    if ckpt_root.is_dir():
        weights = sorted(list(ckpt_root.rglob("*.pt")) + list(ckpt_root.rglob("*.tflite")) + list(ckpt_root.rglob("*.onnx")))
        if not weights:
            print("  No .pt / .onnx / .tflite files found.")
        for w in weights:
            size_kb = w.stat().st_size / 1024
            size_str = f"{size_kb / 1024:.2f} MB" if size_kb >= 1024 else f"{size_kb:.1f} KB"
            print(f"  {w.relative_to(root)} ({size_str})")
    else:
        print("  checkpoints/ directory not found.")

    # 4. Pipeline readiness
    arduino_files = list(root.glob("arduino/**/*")) if (root / "arduino").is_dir() else []
    print("\n[Pipeline Checklist]")
    yolo_best = any(ckpt_root.glob("yolov8_vehicle*/weights/best.pt"))
    cnn_dist = any(ckpt_root.glob("cnn_from_yolov8*/best.pt")) or (ckpt_root / "cnn_from_yolov8.pt").is_file()
    vit_teacher = any(ckpt_root.glob("vit_teacher_xview*/best.pt"))
    vit_dist = any(ckpt_root.glob("vit_from_foundation*/best.pt")) or (ckpt_root / "vit_from_foundation.pt").is_file()
    print(f"  1. Track A Teacher (YOLOv8)            : {'READY' if yolo_best else 'MISSING'}")
    print(f"  2. Track A Student (CNN <- YOLOv8)     : {'READY' if cnn_dist else 'TODO'}")
    print(f"  3. Track B Teacher (Foundation Model)  : {'READY' if vit_teacher else 'TODO (train.py --model vit_teacher)'}")
    print(f"  4. Track B Student (ViT <- Foundation) : {'READY' if vit_dist else 'TODO'}")
    print(f"  5. Arduino Export (.tflite / .h / .ino): {'READY' if arduino_files else 'TODO'}")


if __name__ == "__main__":
    main()
