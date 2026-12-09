import argparse
from pathlib import Path
import cv2
from PIL import Image
from .registry import load_active_models
from .report import generate_survey_outputs

PALETTE = [
    (0, 255, 0),
    (255, 180, 0),
    (0, 165, 255),
    (255, 0, 255),
    (255, 255, 0),
    (50, 220, 255),
]


def run_video_ingestion(
    source: str | int,
    models_dir: Path = Path("models"),
    out_dir: Path = Path("outputs/hsb_survey"),
    stride: int = 3,
):
    adapters = load_active_models(models_dir)
    if not adapters:
        raise RuntimeError(f"No .pt weights found in {models_dir}/")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    out_dir.mkdir(parents=True, exist_ok=True)
    frame_idx = 0
    analyzed = 0
    live_detections = []
    findings: dict[str, dict] = {}
    colors: dict[str, tuple[int, int, int]] = {}

    print("Running HSB Video Ingestion... Press 'q' in window to stop.")

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        if frame_idx % stride == 0:
            analyzed += 1
            pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            live_detections = []

            for adapter in adapters:
                for det in adapter.predict(frame_bgr, pil_img):
                    if det.label.lower() == "pressure_gauge":
                        det.label = "Pressure Gauge"
                    live_detections.append(det)

            for det in live_detections:
                if det.label not in colors:
                    colors[det.label] = PALETTE[len(colors) % len(PALETTE)]

                entry = findings.setdefault(
                    det.label,
                    {
                        "model": det.model_name,
                        "hits": 0,
                        "max_conf": 0.0,
                        "evidence_image": None,
                    },
                )
                entry["hits"] += 1

                if det.conf > entry["max_conf"]:
                    entry["max_conf"] = det.conf
                    snap = frame_bgr.copy()
                    x1, y1, x2, y2 = det.box
                    cv2.rectangle(snap, (x1, y1), (x2, y2), colors[det.label], 3)
                    cv2.putText(
                        snap,
                        f"{det.label} ({det.conf:.1%})",
                        (x1 + 6, max(30, y1 + 26)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        colors[det.label],
                        2,
                    )
                    safe_lbl = det.label.lower().replace(" ", "_")
                    snap_path = out_dir / f"evidence_{safe_lbl}.jpg"
                    cv2.imwrite(str(snap_path), snap)
                    entry["evidence_image"] = str(snap_path)

        display = frame_bgr.copy()
        for i, det in enumerate(live_detections):
            c = colors.get(det.label, (0, 255, 0))
            x1, y1, x2, y2 = det.box
            cv2.rectangle(display, (x1, y1), (x2, y2), c, 3)
            cv2.putText(
                display,
                f"{det.label}: {det.conf:.1%}",
                (x1 + 6, max(30 + i * 26, y1 + 26)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                c,
                2,
                cv2.LINE_AA,
            )
        cv2.imshow("HSB Virtual Survey - Live Feed", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    generate_survey_outputs(out_dir, str(source), findings, analyzed)


VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def resolve_sources(raw_sources: list[str]) -> list[str | int]:
    resolved: list[str | int] = []
    for item in raw_sources:
        if item.isdigit():
            resolved.append(int(item))
            continue
        p = Path(item)
        if p.is_dir():
            vids = sorted(
                f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS
            )
            resolved.extend(str(v) for v in vids)
        elif p.is_file():
            resolved.append(str(p))
        else:
            print(f"[WARNING] Source not found: {item}")
    return resolved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HSB Multi-Model Video Ingestion")
    parser.add_argument(
        "--source",
        nargs="+",
        default=["videos"],
        help="Video file(s), folder of videos, or webcam index (0)",
    )
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--out-dir", default="outputs/hsb_survey")
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()

    sources = resolve_sources(args.source)
    if not sources:
        raise RuntimeError(
            "No valid videos found. Drop .mp4/.mov files into videos/ or pass"
            " --source 0."
        )

    for src in sources:
        run_name = "webcam" if isinstance(src, int) else Path(src).stem
        video_out_dir = Path(args.out_dir) / run_name
        print(f"\n=== Processing: {src} ===")
        run_video_ingestion(
            source=src,
            models_dir=Path(args.models_dir),
            out_dir=video_out_dir,
            stride=args.stride,
        )