import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

CONFIG = Path("models/quality.json")
MIN_SIDE = 100            # pixels
WHITE_LEVEL = 235         # pixels this bright count as white
MIN_SUBJECT_SHARE = 0.05  # at least 5% of the photo must not be white


def measure(path):
    image = Image.open(path)
    min_side = min(image.size)
    gray = np.array(image.convert("L").resize((256, 256)), dtype=np.float32)

    # Laplacian variance: a low value means few sharp edges (blurry)
    lap = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2]
           + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1])

    return {"min_side": min_side,
            "brightness": float(gray.mean()),
            "subject_share": float((gray < WHITE_LEVEL).mean()),
            "sharpness": float(lap.var())}


def build_limits():
    """Learn the normal range from the validation images."""
    files = [p for p in Path("dataset/validation").rglob("*")
             if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    values = [measure(p) for p in files]
    limits = {
        "min_sharpness": float(np.percentile([v["sharpness"] for v in values], 1)),
        "min_brightness": float(np.percentile([v["brightness"] for v in values], 0.5)),
    }
    CONFIG.write_text(json.dumps(limits, indent=2))
    print("Saved limits:", limits)


def check_quality(path):
    """Return a list of problems. An empty list means the image is fine."""
    limits = json.loads(CONFIG.read_text())
    m = measure(path)
    problems = []
    if m["min_side"] < MIN_SIDE:
        problems.append("Image is too small")
    if m["brightness"] < limits["min_brightness"]:
        problems.append("Image is too dark")
    if m["subject_share"] < MIN_SUBJECT_SHARE:
        problems.append("Image is too bright")
    if m["sharpness"] < limits["min_sharpness"]:
        problems.append("Image is blurry")
    return problems


if __name__ == "__main__":
    if len(sys.argv) == 1:
        build_limits()
    else:
        print(measure(sys.argv[1]))
        print(check_quality(sys.argv[1]) or "Image quality is OK")