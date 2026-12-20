"""Vitis AI 3.0 Quantization + EVK1000 DPU Compilation + Bit-Exact Reference Generator.

Converts the DPU-ready MobileNet FP32 checkpoint into:
  1) `export_onnx/mobilenet_evk1000.xmodel` compiled for EVK1000 DPUCZDX8G_ISA1_B4096
     (fingerprint `0x101000056010407`, 1 single DPU subgraph),
  2) `export_onnx/reference/` INT8 NHWC input & output tensors for `python3 inference.py --self-check` on the board,
  3) Prints exact FP32 vs INT8 PC mAP@50 & mAP@50-95 on held-out xView chips (Slide 26 table).

Run inside the official CPU-only Vitis AI 3.0 Docker container (no GPU needed, Slide 28):
    docker run --rm -it -v "$PWD":/workspace -w /workspace xilinx/vitis-ai-pytorch-cpu:latest \
        bash -lc "source /etc/profile.d/conda.sh && conda activate vitis-ai-pytorch && python scripts/compile_evk1000_xmodel.py"
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPORT_DIR = REPO_ROOT / "export_onnx"
ARCH_JSON = EXPORT_DIR / "arch_evk1000.json"
DEFAULT_CKPT = REPO_ROOT / "checkpoints" / "cnn_from_yolov8_20261214_224528" / "best_dpu_relu.pt"
FALLBACK_CKPT = REPO_ROOT / "checkpoints" / "cnn_from_yolov8_20261214_224528" / "best.pt"

BOX_PRIOR_NORM = 0.025
XVIEW_VEHICLE_IDS = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 39, 40}


# ==============================================================================
# 1. Self-Contained DPU-Pure MobileNet FPN Definition (Zero External Deps)
# ==============================================================================

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MobileNetDPU(nn.Module):
    """100% DPUCZDX8G single-subgraph MobileNet Stride-8 FPN detector (Conv2d + BN + ReLU + nearest Upsample + Add)."""

    def __init__(self, img_size: int = 640, in_channels: int = 3, width_mult: float = 1.0) -> None:
        super().__init__()
        self.img_size = int(img_size)
        c = lambda ch: max(16, int(round(ch * width_mult)))

        self.stage_s8 = nn.Sequential(
            nn.Conv2d(in_channels, c(32), kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c(32)),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv(c(32), c(64), stride=1),
            DepthwiseSeparableConv(c(64), c(96), stride=2),
            DepthwiseSeparableConv(c(96), c(96), stride=1),
            DepthwiseSeparableConv(c(96), c(128), stride=2),
            DepthwiseSeparableConv(c(128), c(128), stride=1),
        )
        self.stage_s16 = nn.Sequential(
            DepthwiseSeparableConv(c(128), c(256), stride=2),
            DepthwiseSeparableConv(c(256), c(256), stride=1),
        )
        self.stage_s32 = nn.Sequential(
            DepthwiseSeparableConv(c(256), c(384), stride=2),
            DepthwiseSeparableConv(c(384), c(384), stride=1),
        )
        self.lat32 = nn.Sequential(
            nn.Conv2d(c(384), c(128), kernel_size=1, bias=False),
            nn.BatchNorm2d(c(128)),
            nn.ReLU(inplace=True),
        )
        self.lat16 = nn.Sequential(
            nn.Conv2d(c(256), c(128), kernel_size=1, bias=False),
            nn.BatchNorm2d(c(128)),
            nn.ReLU(inplace=True),
        )
        self.fpn16 = DepthwiseSeparableConv(c(128), c(128), stride=1)
        self.fpn8 = DepthwiseSeparableConv(c(128), c(96), stride=1)
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.det_head = nn.Sequential(
            nn.Conv2d(c(96), c(96), kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c(96)),
            nn.ReLU(inplace=True),
            nn.Conv2d(c(96), 5, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s8 = self.stage_s8(x)
        s16 = self.stage_s16(s8)
        s32 = self.stage_s32(s16)
        p16 = self.fpn16(self.up2(self.lat32(s32)) + self.lat16(s16))
        p8 = self.fpn8(self.up2(p16) + s8)
        return self.det_head(p8)


# ==============================================================================
# 2. Calibration & Hold-Out Evaluation Helpers (Uses export_onnx/inference.py)
# ==============================================================================

def _import_board_inference():
    import sys

    if str(EXPORT_DIR) not in sys.path:
        sys.path.insert(0, str(EXPORT_DIR))
    import inference as inf  # type: ignore

    return inf


def load_xview_chips(split: str, n_chips: int, require_vehicles: bool = False) -> List[Tuple[torch.Tensor, Tuple[float, float, float, float], np.ndarray, str]]:
    """Load real 640x640 RGB [0, 1] xView chips + ground-truth boxes."""
    inf = _import_board_inference()
    xroot = REPO_ROOT / "DATASET_MIDTERM" / "kaggle" / "input" / "xview-yolo-dataset"
    manifest = xroot / "YOLO_cfg" / "{}.txt".format(split)
    out = []  # type: List[Tuple[torch.Tensor, Tuple[float, float, float, float], np.ndarray, str]]

    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if len(out) >= n_chips:
                break
            entry = line.strip()
            if not entry:
                continue
            img_p = xroot / "images" / Path(entry).name
            if not img_p.is_file():
                continue
            lbl_p = img_p.with_suffix(".txt")
            gt = inf.load_yolo_gt_boxes(lbl_p, raw_xview_filter=True) if lbl_p.is_file() else np.zeros((0, 4), dtype=np.float32)
            if require_vehicles and len(gt) == 0:
                continue
            rgb, _ = inf.load_raw_rgb_and_meta(img_p)
            h, w = rgb.shape[:2]
            if require_vehicles and (h, w) != (640, 640):
                continue
            if h < 16 or w < 16:
                continue
            canvas = np.zeros((640, 640, 3), dtype=np.float32)
            ch, cw = min(640, h), min(640, w)
            canvas[:ch, :cw, :] = rgb[:ch, :cw].astype(np.float32) * (1.0 / 255.0)
            pad_box = (0.0, 0.0, cw / 640.0, ch / 640.0)
            t_nchw = torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1))[None, ...])
            out.append((t_nchw, pad_box, gt, img_p.name))
        if out:
            return out

    # Fallback if xView dataset is not mounted inside Docker: crop real 640x640 tiles from export_onnx/tif_test/
    tif_dir = EXPORT_DIR / "tif_test"
    if tif_dir.is_dir():
        for tif_p in sorted(tif_dir.glob("*.tif")):
            rgb, _ = inf.load_raw_rgb_and_meta(tif_p)
            h, w = rgb.shape[:2]
            for y0 in (0, max(0, h - 640)):
                for x0 in (0, max(0, w - 640)):
                    if len(out) >= n_chips:
                        break
                    crop = rgb[y0 : y0 + 640, x0 : x0 + 640]
                    canvas = np.zeros((640, 640, 3), dtype=np.float32)
                    canvas[: crop.shape[0], : crop.shape[1]] = crop.astype(np.float32) * (1.0 / 255.0)
                    t_nchw = torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1))[None, ...])
                    out.append((t_nchw, (0.0, 0.0, 1.0, 1.0), np.zeros((0, 4), dtype=np.float32), "{}_{}_{}".format(tif_p.stem, x0, y0)))
    return out


def evaluate_pytorch_detector(mod: nn.Module, samples: List[Tuple[torch.Tensor, Tuple[float, float, float, float], np.ndarray, str]]) -> Dict[str, float]:
    inf = _import_board_inference()
    pb, ps, gts = [], [], []
    mod.eval()
    with torch.no_grad():
        for x, pad_box, gt, _ in samples:
            raw = mod(x).detach().cpu().numpy()
            boxes, scores = inf.decode_grid_numpy(raw, conf_threshold=0.01, iou_threshold=0.45)
            pb.append(inf.unpad_boxes(boxes, pad_box))
            ps.append(scores)
            gts.append(gt)
    return inf.compute_map_numpy(pb, ps, gts)


def inspect_compiled_xmodel(xmodel_path: Path) -> Tuple[int, int, List[int]]:
    """Read DPU subgraph count and (input_fix_point, output_fix_points) from compiled .xmodel via XIR."""
    import xir  # type: ignore

    g = xir.Graph.deserialize(str(xmodel_path))
    subs = g.get_root_subgraph().toposort_child_subgraph()
    dpu_subs = [c for c in subs if c.has_attr("device") and c.get_attr("device") == "DPU"]
    if not dpu_subs:
        raise RuntimeError("Compiled .xmodel contains 0 DPU subgraphs!")
    in_t = dpu_subs[0].get_input_tensors()
    out_t = dpu_subs[-1].get_output_tensors()
    # Match tensor ordering seamlessly
    fi = int(list(in_t)[0].get_attr("fix_point"))
    fos = [int(t.get_attr("fix_point")) for t in list(out_t)]
    return len(dpu_subs), fi, fos


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize & Compile MobileNetDPU -> EVK1000 .xmodel (Vitis AI 3.0)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to DPU-ready MobileNet .pt weights")
    parser.add_argument("--calib-samples", type=int, default=200, help="Number of real calibration chips (default: 200, Slide 28)")
    parser.add_argument("--eval-samples", type=int, default=200, help="Number of hold-out evaluation chips (default: 200, Slide 26)")
    parser.add_argument("--net-name", type=str, default="mobilenet_evk1000", help="Compiled .xmodel base filename")
    parser.add_argument("--export-test-npz", action="store_true", help="Also export 200 hold-out test chips to export_onnx/test_chips_200.npz")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint).resolve() if args.checkpoint else (DEFAULT_CKPT if DEFAULT_CKPT.is_file() else FALLBACK_CKPT)
    if not ckpt_path.is_file():
        raise FileNotFoundError("Checkpoint not found: {}".format(ckpt_path))

    ARCH_JSON.parent.mkdir(parents=True, exist_ok=True)
    if not ARCH_JSON.is_file():
        ARCH_JSON.write_text(json.dumps({"fingerprint": "0x101000056010407"}, indent=2) + "\n", encoding="utf-8")

    print("[1/5] Loading MobileNetDPU FP32 checkpoint: {}".format(ckpt_path), flush=True)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = MobileNetDPU(img_size=640)
    model.load_state_dict(sd, strict=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print("      Parameters: {:,}".format(n_params), flush=True)

    print("[2/5] Loading {} calibration chips & {} hold-out chips...".format(args.calib_samples, args.eval_samples), flush=True)
    calib_data = load_xview_chips("train", args.calib_samples, require_vehicles=True)
    eval_data = load_xview_chips("test", args.eval_samples, require_vehicles=False)
    if not eval_data:
        eval_data = load_xview_chips("val", args.eval_samples, require_vehicles=False)

    if eval_data and sum(len(x[2]) for x in eval_data) > 0:
        fp32_res = evaluate_pytorch_detector(model, eval_data)
        print(
            "      [Metric FP32 PC] ({} hold-out chips, GT={}): mAP@50 = {:.2%} | mAP@50-95 = {:.2%}".format(
                len(eval_data), fp32_res["total_gt"], fp32_res["map50"], fp32_res["map95"]
            ),
            flush=True,
        )

    if args.export_test_npz and eval_data:
        npz_out = EXPORT_DIR / "test_chips_200.npz"
        chips_nhwc = np.stack([x[0][0].numpy().transpose(1, 2, 0) for x in eval_data], axis=0).astype(np.float32)
        boxes_obj = np.array([x[2] for x in eval_data], dtype=object)
        np.savez_compressed(str(npz_out), chips=chips_nhwc, boxes=boxes_obj)
        print("      Saved 200 NHWC hold-out chips -> {}".format(npz_out), flush=True)

    try:
        from pytorch_nndct.apis import torch_quantizer  # type: ignore
    except ImportError:
        print(
            "\n[STOP] 'pytorch_nndct' (vai_q_pytorch) is not installed in this Python environment.\n"
            "Run this script inside the CPU-only Vitis AI 3.0 Docker container:\n\n"
            "  docker run --rm -it -v \"$PWD\":/workspace -w /workspace xilinx/vitis-ai-pytorch-cpu:latest \\\n"
            "      bash -lc \"source /etc/profile.d/conda.sh && conda activate vitis-ai-pytorch && python scripts/compile_evk1000_xmodel.py\"\n",
            flush=True,
        )
        raise SystemExit(2)

    dummy = torch.randn(1, 3, 640, 640)
    work_dir = Path(tempfile.mkdtemp(prefix="vitis_quant_"))
    try:
        print("[3/5] Running vai_q_pytorch INT8 calibration on {} real chips...".format(len(calib_data)), flush=True)
        q_calib = torch_quantizer("calib", model, (dummy,), output_dir=str(work_dir), device=torch.device("cpu"))
        with torch.no_grad():
            for x_chip, _, _, _ in calib_data:
                q_calib.quant_model(x_chip)
        q_calib.export_quant_config()

        print("[4/5] Evaluating INT8 quantized model on PC & exporting XIR graph...", flush=True)
        q_test = torch_quantizer("test", model, (dummy,), output_dir=str(work_dir), device=torch.device("cpu"))
        if eval_data and sum(len(x[2]) for x in eval_data) > 0:
            int8_res = evaluate_pytorch_detector(q_test.quant_model, eval_data)
            print(
                "      [Metric INT8 PC] ({} hold-out chips, GT={}): mAP@50 = {:.2%} | mAP@50-95 = {:.2%}".format(
                    len(eval_data), int8_res["total_gt"], int8_res["map50"], int8_res["map95"]
                ),
                flush=True,
            )

        ref_chip_nchw = calib_data[0][0]
        with torch.no_grad():
            _ = q_test.quant_model(ref_chip_nchw)
        q_test.export_xmodel(output_dir=str(work_dir), deploy_check=True)

        int_xmodels = list(work_dir.glob("*_int.xmodel"))
        if not int_xmodels:
            raise FileNotFoundError("vai_q_pytorch did not produce *_int.xmodel in {}".format(work_dir))

        print("[5/5] Compiling {} for EVK1000 DPU (fingerprint 0x101000056010407)...".format(int_xmodels[0].name), flush=True)
        cmd = [
            "vai_c_xir",
            "--xmodel",
            str(int_xmodels[0]),
            "--arch",
            str(ARCH_JSON),
            "--output_dir",
            str(EXPORT_DIR),
            "--net_name",
            args.net_name,
        ]
        subprocess.run(cmd, check=True)
        compiled_xmodel = EXPORT_DIR / "{}.xmodel".format(args.net_name)
        n_dpu_subs, fi, fos = inspect_compiled_xmodel(compiled_xmodel)
        size_kb = compiled_xmodel.stat().st_size / 1024.0
        print(
            "      Compiled -> {} ({:.1f} KB | DPU subgraphs={} | fix_point in={} out={})".format(
                compiled_xmodel, size_kb, n_dpu_subs, fi, fos
            ),
            flush=True,
        )

        # Save bit-exact INT8 NHWC reference tensors for EVK1000 --self-check (Slide 15 & 26)
        ref_dir = EXPORT_DIR / "reference"
        ref_dir.mkdir(parents=True, exist_ok=True)
        ref_nhwc_f = np.ascontiguousarray(ref_chip_nchw[0].numpy().transpose(1, 2, 0))
        ref_in_int8 = np.clip(np.round(ref_nhwc_f * (2.0 ** fi)), -128.0, 127.0).astype(np.int8)[None, ...]
        q_in_dequant_nchw = torch.from_numpy(
            np.ascontiguousarray((ref_in_int8[0].astype(np.float32) * (2.0 ** (-fi))).transpose(2, 0, 1))[None, ...]
        )
        with torch.no_grad():
            ref_out_nchw = q_test.quant_model(q_in_dequant_nchw).detach().cpu().numpy()
        ref_out_nhwc = np.ascontiguousarray(ref_out_nchw.transpose(0, 2, 3, 1))
        ref_out_int8 = np.clip(np.round(ref_out_nhwc * (2.0 ** fos[0])), -128.0, 127.0).astype(np.int8)

        np.save(str(ref_dir / "ref_input_int8_nhwc.npy"), ref_in_int8)
        np.save(str(ref_dir / "ref_output0_int8_nhwc.npy"), ref_out_int8)
        np.save(str(ref_dir / "ref_input_float_nhwc.npy"), ref_nhwc_f)
        np.save(str(ref_dir / "ref_output_float_nchw.npy"), ref_out_nchw.astype(np.float32))
        (ref_dir / "reference_meta.json").write_text(
            json.dumps(
                {
                    "model": compiled_xmodel.name,
                    "dpu_subgraphs": n_dpu_subs,
                    "input_fix_point": fi,
                    "output_fix_points": fos,
                    "num_output_values": int(ref_out_int8.size),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("      Bit-exact INT8 reference saved -> {}".format(ref_dir), flush=True)
    finally:
        shutil.rmtree(str(work_dir), ignore_errors=True)


if __name__ == "__main__":
    main()
