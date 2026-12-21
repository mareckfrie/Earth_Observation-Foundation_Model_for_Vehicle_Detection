from pathlib import Path
import numpy as np
import rasterio
from rasterio.plot import show

tiff_path = Path("export_onnx/tif_test/vegas_intersection_wv3_16bit.tif")

with rasterio.open(tiff_path) as src:
    bands = [5, 3, 2] if src.count >= 5 else [1, 2, 3]
    img = src.read(bands).astype(np.float32)

# Per-band percentile stretch for balanced 16-bit WorldView-3 RGB colors
lo = np.percentile(img, 1, axis=(1, 2), keepdims=True)
hi = np.percentile(img, 99, axis=(1, 2), keepdims=True)
img = np.clip((img - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0)
show(img)
