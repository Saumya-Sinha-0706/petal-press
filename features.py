from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ENCODER = Path(__file__).resolve().parent / "artifacts" / "mobilenetv2-12.onnx"
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def load_image(source):
    with Image.open(source) as image:
        if image.width * image.height > 24_000_000:
            raise ValueError("Image exceeds 24 megapixels.")
        return ImageOps.exif_transpose(image).convert("RGB")


def visual_features(image):
    image = image.resize((64, 64), Image.Resampling.LANCZOS)
    hsv = np.asarray(image.convert("HSV"))
    vector = []
    for region in (hsv, hsv[16:48, 16:48]):
        for channel in range(3):
            counts, _ = np.histogram(region[:, :, channel], bins=12, range=(0, 256))
            vector.extend(counts / counts.sum())
    vector.extend(np.asarray(image.resize((8, 8), Image.Resampling.BOX)).ravel() / 255)
    gray = np.asarray(image.convert("L"), dtype=float)
    for axis in (0, 1):
        edges = np.abs(np.diff(gray, axis=axis))
        vector.extend(np.percentile(edges, [25, 50, 75, 90, 99]) / 255)
    return vector


@lru_cache(maxsize=1)
def encoder():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(ENCODER), options, providers=["CPUExecutionProvider"])


def features(image):
    rgb = ImageOps.pad(image, (224, 224), method=Image.Resampling.BILINEAR,
                        color=(124, 116, 104))
    pixels = np.asarray(rgb, dtype=np.float32) / 255
    batch = ((pixels - MEAN) / STD).transpose(2, 0, 1)[None]
    session = encoder()
    scores = session.run(None, {session.get_inputs()[0].name: batch})[0].ravel()
    return np.concatenate((scores, visual_features(image)))
