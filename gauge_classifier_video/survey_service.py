from datetime import datetime
from pathlib import Path
import cv2
from fpdf import FPDF
import numpy as np
from PIL import Image
import timm
import torch
from torchvision import transforms

MODEL_PATH = Path("models/best_gauge_model.pt")
OUTPUT_DIR = Path("outputs/hsb_survey")
IMG_SIZE = 224
CONF_THRESHOLD = 0.85

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

eval_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_model(model_path: Path = MODEL_PATH) -> torch.nn.Module:
  model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
  model.load_state_dict(
      torch.load(model_path, map_location=device, weights_only=True)
  )
  return model.to(device).eval()


def get_candidate_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
  """Generates multi-scale candidate regions (full frame, center focus, and 2x2 grid)

  so your binary classifier can localize where the gauge is in the frame.
  (Can be swapped with YOLOv8 bounding boxes once trained.)
  """
  boxes = [
      (0, 0, width, height),  # Full frame
      (
          int(width * 0.2),
          int(height * 0.2),
          int(width * 0.8),
          int(height * 0.8),
      ),  # Center crop
  ]
  #2x2 overlapping tiles for smaller gauges in boiler-room shots
  mid_x, mid_y = width // 2, height // 2
  pad_x, pad_y = int(width * 0.08), int(height * 0.08)
  boxes.extend([
      (0, 0, mid_x + pad_x, mid_y + pad_y),
      (mid_x - pad_x, 0, width, mid_y + pad_y),
      (0, mid_y - pad_y, mid_x + pad_x, height),
      (mid_x - pad_x, mid_y - pad_y, width, height),
  ])
  return boxes


def generate_survey_pdf(
    pdf_path: Path,
    source_name: str,
    gauge_detected: bool,
    max_conf: float,
    hit_count: int,
    total_frames: int,
    best_frame_path: Path | None,
):
  pdf = FPDF()
  pdf.add_page()

  #Required Header
  pdf.set_font("Helvetica", "B", 18)
  pdf.cell(0, 12, "HSB Virtual Survey Results:", new_x="LMARGIN", new_y="NEXT")
  pdf.ln(2)

  #Primary Detection Verdict
  pdf.set_font("Helvetica", "B", 14)
  if gauge_detected:
    pdf.set_text_color(22, 130, 50)
    status_text = (
        f"Pressure Gauge Detected: YES (Peak Confidence: {max_conf:.1%})"
    )
  else:
    pdf.set_text_color(180, 40, 40)
    status_text = "Pressure Gauge Detected: NO"
  pdf.cell(0, 10, status_text, new_x="LMARGIN", new_y="NEXT")

  # Survey Metadata
  pdf.set_text_color(40, 40, 40)
  pdf.set_font("Helvetica", "", 11)
  pdf.ln(4)
  pdf.cell(0, 8, f"Video Source: {source_name}", new_x="LMARGIN", new_y="NEXT")
  pdf.cell(
      0,
      8,
      f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
      new_x="LMARGIN",
      new_y="NEXT",
  )
  pdf.cell(
      0,
      8,
      f"Frames Analyzed: {total_frames} | Positive Detections: {hit_count}",
      new_x="LMARGIN",
      new_y="NEXT",
  )

  #Embed best annotated frame if a gauge was found
  if gauge_detected and best_frame_path and best_frame_path.exists():
    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        0, 8, "Captured Evidence Frame:", new_x="LMARGIN", new_y="NEXT"
    )
    pdf.image(str(best_frame_path), w=170)

  pdf.output(str(pdf_path))
  print(f"PDF report generated: {pdf_path}")


def run_live_survey(
    source: str | int = "data/video1.mp4",
    sample_stride: int = 3,
    conf_threshold: float = CONF_THRESHOLD,
):
  model = load_model()
  cap = cv2.VideoCapture(source)
  if not cap.isOpened():
    raise RuntimeError(f"Unable to open video source: {source}")

  OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
  best_frame_path = OUTPUT_DIR / "best_detection.jpg"
  pdf_path = OUTPUT_DIR / "HSB_Virtual_Survey_Results.pdf"

  width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
  height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
  boxes = get_candidate_boxes(width, height)

  frame_idx = 0
  analyzed_count = 0
  positive_hits = 0
  max_confidence = 0.0
  best_box = None
  best_prob = 0.0

  print("Running live survey... Press 'q' in the video window to finish.")

  with torch.no_grad():
    while True:
      ret, frame_bgr = cap.read()
      if not ret:
        break

      if frame_idx % sample_stride == 0:
        analyzed_count += 1
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_full = Image.fromarray(frame_rgb)

        #Batch all candidate crops for this frame onto MPS/GPU at once
        crops = [
            eval_tfms(pil_full.crop((x1, y1, x2, y2)))
            for (x1, y1, x2, y2) in boxes
        ]
        batch_tensor = torch.stack(crops).to(device)
        probs = torch.sigmoid(model(batch_tensor)).cpu().numpy().flatten()

        top_idx = int(np.argmax(probs))
        best_prob = float(probs[top_idx])
        best_box = boxes[top_idx]

        if best_prob >= conf_threshold:
          positive_hits += 1
          if best_prob > max_confidence:
            max_confidence = best_prob
            annotated_save = frame_bgr.copy()
            x1, y1, x2, y2 = best_box
            cv2.rectangle(annotated_save, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.imwrite(str(best_frame_path), annotated_save)

      #Draw live bounding box and HUD overlay
      display_frame = frame_bgr.copy()
      if best_box is not None and best_prob >= conf_threshold:
        x1, y1, x2, y2 = best_box
        #Inset slightly if full-frame won so the border is clearly visible
        if (x1, y1, x2, y2) == (0, 0, width, height):
          x1, y1, x2, y2 = 15, 15, width - 15, height - 15
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(
            display_frame,
            f"PRESSURE GAUGE: {best_prob:.1%}",
            (x1 + 8, max(35, y1 + 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
      else:
        cv2.putText(
            display_frame,
            f"Scanning... ({best_prob:.1%})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (200, 200, 200),
            2,
            cv2.LINE_AA,
        )

      cv2.imshow("HSB Virtual Survey - Live Feed", display_frame)
      if cv2.waitKey(1) & 0xFF == ord("q"):
        break

      frame_idx += 1

  cap.release()
  cv2.destroyAllWindows()

  #pdf reporting
  gauge_detected = positive_hits > 0
  generate_survey_pdf(
      pdf_path=pdf_path,
      source_name=str(source),
      gauge_detected=gauge_detected,
      max_conf=max_confidence,
      hit_count=positive_hits,
      total_frames=analyzed_count,
      best_frame_path=best_frame_path if gauge_detected else None,
  )


if __name__ == "__main__":
  run_live_survey(source="data/video1.mp4", sample_stride=3)