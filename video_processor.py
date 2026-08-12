"""
Frame-by-frame video PPE processing.

Keeps it simple: no heavy multi-object tracker. We just re-detect on
every Nth frame (frame_skip) and reuse the last drawn result on the
skipped frames to keep output video smooth without wasting compute.

Limitation (documented, not hidden): person IDs are per-frame, not
persisted across frames. Good enough for a demo overlay, not for
long-term unique-person counting.
"""

import time
import cv2
import numpy as np
import imageio.v2 as imageio

from compliance import evaluate_frame, summarize

STATUS_COLORS = {
    "COMPLIANT": (0, 200, 0),
    "NO_HARDHAT": (0, 140, 255),
    "NO_SAFETY_VEST": (0, 140, 255),
    "PPE_VIOLATION": (0, 0, 255),
    "UNKNOWN": (160, 160, 160),
}

ITEM_COLORS = {
    "hardhat": (0, 255, 100),
    "no_hardhat": (0, 0, 255),
    "vest": (255, 200, 0),
    "no_vest": (0, 0, 255),
}
ITEM_LABELS = {
    "hardhat": "Helmet",
    "no_hardhat": "NO HELMET",
    "vest": "Vest",
    "no_vest": "NO VEST",
}


def _draw_label(frame, text, x, y, color, scale=0.7, thickness=2):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(frame, (x, y - th - 10), (x + tw + 10, y), color, -1)
    cv2.putText(frame, text, (x + 5, y - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def _draw_item_box(frame, box, mapped_class, conf):
    if box is None:
        return
    x1, y1, x2, y2 = [int(v) for v in box]
    color = ITEM_COLORS.get(mapped_class, (200, 200, 200))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    label = f"{ITEM_LABELS.get(mapped_class, mapped_class)} {int(conf * 100)}%" if conf is not None else ITEM_LABELS.get(mapped_class, mapped_class)
    _draw_label(frame, label, x1, max(y1, 25), color, scale=0.6, thickness=2)


def draw_person(frame, person):
    x1, y1, x2, y2 = [int(v) for v in person["box"]]
    color = STATUS_COLORS.get(person["status"], (200, 200, 200))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)

    conf = person.get("overall_conf")
    conf_txt = f" {int(conf * 100)}%" if conf is not None else ""
    top_label = f"Person #{person['person_id']:02d}{conf_txt}"
    bottom_label = person["status"].replace("_", " ")

    _draw_label(frame, top_label, x1, max(y1, 30), color, scale=0.8, thickness=2)
    _draw_label(frame, bottom_label, x1, min(y2 + 35, frame.shape[0] - 5), color, scale=0.8, thickness=2)

    if person.get("hardhat_box") is not None:
        cls = "hardhat" if person["has_hardhat"] else "no_hardhat"
        _draw_item_box(frame, person["hardhat_box"], cls, person.get("hardhat_conf"))
    if person.get("vest_box") is not None:
        cls = "vest" if person["has_vest"] else "no_vest"
        _draw_item_box(frame, person["vest_box"], cls, person.get("vest_conf"))


def draw_overlay(frame, stats, fps):
    lines = [
        f"PERSONS: {stats['total_people']}",
        f"COMPLIANT: {stats['compliant']}",
        f"VIOLATIONS: {stats['violations']}",
        f"FPS: {fps:.1f}",
    ]
    x, y = 20, 40
    box_h = 34 * len(lines) + 20
    overlay = frame.copy()
    cv2.rectangle(overlay, (5, 5), (330, box_h), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

    for line in lines:
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        y += 34


def process_video(detector, input_path, output_path, conf_threshold=0.5, frame_skip=2, progress_cb=None):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    writer = imageio.get_writer(
        output_path, format="FFMPEG", fps=src_fps, codec="libx264",
        pixelformat="yuv420p", macro_block_size=None,
    )

    all_events = []
    last_people_results = []
    last_stats = {"total_people": 0, "compliant": 0, "violations": 0, "unknown": 0,
                  "no_hardhat_violations": 0, "no_vest_violations": 0}
    max_people_seen = 0
    max_compliant_seen = 0
    max_unknown_seen = 0

    frame_idx = 0
    processed_frames = 0
    t_start = time.time()
    measured_fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % max(1, frame_skip) == 0:
                t0 = time.time()
                detections = detector.detect(frame, conf_threshold=conf_threshold)
                people_results, events = evaluate_frame(detections)
                last_people_results = people_results
                last_stats = summarize(people_results)
                all_events.extend(events)
                max_people_seen = max(max_people_seen, last_stats["total_people"])
                max_compliant_seen = max(max_compliant_seen, last_stats["compliant"])
                max_unknown_seen = max(max_unknown_seen, last_stats["unknown"])

                processed_frames += 1
                dt = time.time() - t0
                if dt > 0:
                    measured_fps = 1.0 / dt

            for person in last_people_results:
                draw_person(frame, person)
            draw_overlay(frame, last_stats, measured_fps)

            writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frame_idx += 1

            if progress_cb and total_frames:
                progress_cb(min(frame_idx / total_frames, 1.0))

    finally:
        cap.release()
        writer.close()

    elapsed = time.time() - t_start

    no_hardhat_events = sum(1 for e in all_events if e["violation"] == "NO_HARDHAT")
    no_vest_events = sum(1 for e in all_events if e["violation"] == "NO_SAFETY_VEST")
    video_stats = {
        "total_people": max_people_seen,
        "compliant": max_compliant_seen,
        "violations": no_hardhat_events + no_vest_events,
        "unknown": max_unknown_seen,
        "no_hardhat_violations": no_hardhat_events,
        "no_vest_violations": no_vest_events,
    }

    return {
        "output_path": output_path,
        "final_stats": video_stats,
        "events": all_events,
        "last_people_results": last_people_results,
        "frames_total": frame_idx,
        "frames_processed": processed_frames,
        "elapsed_seconds": round(elapsed, 2),
    }