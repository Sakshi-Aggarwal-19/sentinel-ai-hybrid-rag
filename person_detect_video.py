"""
Real-time person tracking on a video using YOLOv8n, OpenCV, and BoT-SORT.
Only COCO class "person" (id 0) is shown, with bounding boxes, track IDs, and confidence.
A horizontal line at the vertical center detects half-plane crossings (bottom-center of
each box vs. the line) and prints person ID and timestamp for each crossing. Each crossing
is appended as one JSON object per line in ``events/line_crossings.jsonl`` (JSON Lines).

Dependencies: pip install ultralytics opencv-python
Optional (recommended for BoT-SORT association): pip install lap
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
from ultralytics import YOLO

# COCO class index for "person" in Ultralytics YOLO models
PERSON_CLASS_ID = 0
EVENTS_DIR = Path("events")
EVENTS_LOG = EVENTS_DIR / "line_crossings.jsonl"


def vertical_half(ref_y: int, y_mid: int) -> int:
    """Image coordinates: smaller y is upper half (-1), larger y is lower half (+1)."""
    if ref_y < y_mid:
        return -1
    if ref_y > y_mid:
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Track persons in a video with YOLOv8n and BoT-SORT."
    )
    p.add_argument(
        "--video",
        type=Path,
        default=Path("videos/sample.mp4"),
        help="Path to input video (default: videos/sample.mp4)",
    )
    p.add_argument(
        "--weights",
        type=str,
        default="yolov8n.pt",
        help="YOLOv8 weights file or model name (default: yolov8n.pt)",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum confidence threshold (default: 0.25)",
    )
    p.add_argument(
        "--tracker",
        type=str,
        default="botsort.yaml",
        help="Ultralytics tracker config (default: botsort.yaml for BoT-SORT)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.video.is_file():
        print(f"Error: video not found: {args.video.resolve()}", file=sys.stderr)
        return 1

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        print(f"Error: could not open video: {args.video}", file=sys.stderr)
        return 1

    window = "Person tracking (YOLOv8n + BoT-SORT)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    EVENTS_DIR.mkdir(parents=True, exist_ok=True)

    # track_id -> last half-plane (-1 upper, +1 lower) relative to mid horizontal line
    prev_half: dict[int, int] = {}

    try:
        with EVENTS_LOG.open("a", encoding="utf-8") as event_log:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                h, w = frame.shape[:2]
                y_mid = h // 2

                results = model.track(
                    source=frame,
                    classes=[PERSON_CLASS_ID],
                    conf=args.conf,
                    tracker=args.tracker,
                    persist=True,
                    verbose=False,
                )
                r = results[0]
                annotated = frame.copy()

                boxes = r.boxes
                seen_ids: set[int] = set()

                if boxes is not None and len(boxes) > 0:
                    xyxys = boxes.xyxy.cpu().numpy().astype(int)
                    confs = boxes.conf.cpu().numpy().ravel()
                    ids = boxes.id

                    for i in range(len(boxes)):
                        x1, y1, x2, y2 = xyxys[i]
                        conf = float(confs[i])
                        if ids is not None:
                            tid = int(ids[i].item())
                            label = f"ID {tid}  {conf:.2f}"
                            seen_ids.add(tid)

                            foot_y = int(y2)
                            curr = vertical_half(foot_y, y_mid)
                            if curr == 0:
                                curr = prev_half.get(tid, -1 if foot_y <= y_mid else 1)

                            if tid in prev_half and prev_half[tid] != curr:
                                ts = datetime.now(timezone.utc).isoformat()
                                print(
                                    f"LINE_CROSS person_id={tid} timestamp={ts}",
                                    flush=True,
                                )
                                record = {
                                    "event": "LINE_CROSS",
                                    "person_id": tid,
                                    "timestamp": ts,
                                }
                                event_log.write(
                                    json.dumps(record, ensure_ascii=False) + "\n"
                                )
                                event_log.flush()
                            prev_half[tid] = curr
                        else:
                            label = f"person  {conf:.2f}"

                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        (tw, th), baseline = cv2.getTextSize(
                            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                        )
                        cv2.rectangle(
                            annotated,
                            (x1, y1 - th - baseline - 8),
                            (x1 + tw + 4, y1),
                            (0, 255, 0),
                            -1,
                        )
                        cv2.putText(
                            annotated,
                            label,
                            (x1 + 2, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 0),
                            2,
                        )

                for tid in list(prev_half.keys()):
                    if tid not in seen_ids:
                        del prev_half[tid]

                cv2.line(
                    annotated,
                    (0, y_mid),
                    (w - 1, y_mid),
                    (0, 165, 255),
                    2,
                    lineType=cv2.LINE_AA,
                )

                cv2.imshow(window, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
