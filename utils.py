"""
Shared helpers: class name mapping, IoU, association logic.

We don't hardcode class names everywhere. Instead every raw class name
coming from the model gets mapped to one of our internal tags:

    person, hardhat, no_hardhat, vest, no_vest, other

If your model uses different label text, just edit CLASS_MAP below.
"""

import os
import json
from datetime import datetime, timezone

CLASS_MAP = {
    "person": "person",
    "hardhat": "hardhat",
    "helmet": "hardhat",
    "hat": "hardhat",
    "no-hardhat": "no_hardhat",
    "no_hardhat": "no_hardhat",
    "nohardhat": "no_hardhat",
    "nohat": "no_hardhat",
    "no hat": "no_hardhat",
    "safety vest": "vest",
    "safety_vest": "vest",
    "vest": "vest",
    "no-safety vest": "no_vest",
    "no_safety_vest": "no_vest",
    "no safety vest": "no_vest",
    "nosafetyvest": "no_vest",
    "novest": "no_vest",
    "no vest": "no_vest",
}


def map_class(raw_name: str) -> str:
    key = raw_name.strip().lower()
    return CLASS_MAP.get(key, "other")


def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def center_distance(box_a, box_b):
    cax, cay = box_center(box_a)
    cbx, cby = box_center(box_b)
    return ((cax - cbx) ** 2 + (cay - cby) ** 2) ** 0.5


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
