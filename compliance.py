"""
Rule-based PPE compliance logic.

For every 'person' detection we look for hardhat/vest items that
overlap or sit close to that person's box, and decide:
    COMPLIANT / HARDHAT_VIOLATION / VEST_VIOLATION / PPE_VIOLATION / UNKNOWN

We never blindly assign a hardhat found anywhere in the image to a
person. Association only counts if boxes overlap enough (IoU) or the
PPE item's center sits close enough to the person's box.
"""

from utils import iou, box_center, now_iso

MIN_IOU_FOR_MATCH = 0.02
MAX_CENTER_DIST_RATIO = 0.6  # relative to person box diagonal


def _person_diag(box):
    x1, y1, x2, y2 = box
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5


def _is_associated(person_box, item_box):
    overlap = iou(person_box, item_box)
    if overlap >= MIN_IOU_FOR_MATCH:
        return True

    diag = _person_diag(person_box)
    if diag <= 0:
        return False

    px1, py1, px2, py2 = person_box
    icx, icy = box_center(item_box)

    nearest_x = min(max(icx, px1), px2)
    nearest_y = min(max(icy, py1), py2)
    dist = ((icx - nearest_x) ** 2 + (icy - nearest_y) ** 2) ** 0.5

    return dist <= diag * MAX_CENTER_DIST_RATIO


def evaluate_frame(detections, person_id_offset=0):
    """
    detections: list from PPEDetector.detect()
    Returns (people_results, events)
    """
    persons = [d for d in detections if d["mapped_class"] == "person"]
    ppe_items = [d for d in detections if d["mapped_class"] != "person"]

    people_results = []
    events = []

    for idx, person in enumerate(persons):
        pid = person_id_offset + idx + 1
        pbox = person["box"]

        matched = [item for item in ppe_items if _is_associated(pbox, item["box"])]

        has_hardhat = any(m["mapped_class"] == "hardhat" for m in matched)
        has_no_hardhat = any(m["mapped_class"] == "no_hardhat" for m in matched)
        has_vest = any(m["mapped_class"] == "vest" for m in matched)
        has_no_vest = any(m["mapped_class"] == "no_vest" for m in matched)

        hardhat_item = next((m for m in matched if m["mapped_class"] in ("hardhat", "no_hardhat")), None)
        vest_item = next((m for m in matched if m["mapped_class"] in ("vest", "no_vest")), None)

        hardhat_conf = hardhat_item["conf"] if hardhat_item else None
        vest_conf = vest_item["conf"] if vest_item else None
        hardhat_box = hardhat_item["box"] if hardhat_item else None
        vest_box = vest_item["box"] if vest_item else None

        violations = []
        if has_no_hardhat:
            violations.append("NO_HARDHAT")
        if has_no_vest:
            violations.append("NO_SAFETY_VEST")

        if violations:
            status = "PPE_VIOLATION" if len(violations) > 1 else violations[0]
        elif has_hardhat and has_vest:
            status = "COMPLIANT"
        elif has_hardhat or has_vest:
            status = "UNKNOWN"
        else:
            status = "UNKNOWN"

        confs = [c for c in [person["conf"], hardhat_conf, vest_conf] if c is not None]
        overall_conf = sum(confs) / len(confs) if confs else None

        people_results.append({
            "person_id": pid,
            "box": pbox,
            "status": status,
            "has_hardhat": has_hardhat,
            "has_no_hardhat": has_no_hardhat,
            "has_vest": has_vest,
            "has_no_vest": has_no_vest,
            "hardhat_conf": hardhat_conf,
            "vest_conf": vest_conf,
            "hardhat_box": hardhat_box,
            "vest_box": vest_box,
            "person_conf": person["conf"],
            "overall_conf": overall_conf,
        })

        for v in violations:
            conf = hardhat_conf if v == "NO_HARDHAT" else vest_conf
            events.append({
                "event_type": "PPE_VIOLATION",
                "violation": v,
                "confidence": round(conf, 4) if conf is not None else None,
                "timestamp": now_iso(),
                "person_id": pid,
            })

    return people_results, events


def summarize(people_results):
    total = len(people_results)
    compliant = sum(1 for p in people_results if p["status"] == "COMPLIANT")
    unknown = sum(1 for p in people_results if p["status"] == "UNKNOWN")
    no_hardhat = sum(1 for p in people_results if p["status"] in ("NO_HARDHAT", "PPE_VIOLATION"))
    no_vest = sum(1 for p in people_results if p["status"] in ("NO_SAFETY_VEST", "PPE_VIOLATION"))
    violations = sum(
        1 for p in people_results
        if p["status"] in ("NO_HARDHAT", "NO_SAFETY_VEST", "PPE_VIOLATION")
    )

    return {
        "total_people": total,
        "compliant": compliant,
        "violations": violations,
        "unknown": unknown,
        "no_hardhat_violations": no_hardhat,
        "no_vest_violations": no_vest,
    }