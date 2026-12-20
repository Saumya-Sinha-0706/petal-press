import numpy as np
from PIL import Image, ImageOps


def load_image(source):
    with Image.open(source) as image:
        if image.width * image.height > 24_000_000:
            raise ValueError("Image exceeds 24 megapixels.")
        return ImageOps.exif_transpose(image).convert("RGB")


def features(image):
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
