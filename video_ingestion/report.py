from datetime import datetime
import json
from pathlib import Path
from fpdf import FPDF


def generate_survey_outputs(
    out_dir: Path,
    source_name: str,
    findings: dict[str, dict],
    total_frames: int,
):
  out_dir.mkdir(parents=True, exist_ok=True)
  pdf_path = out_dir / "HSB_Virtual_Survey_Results.pdf"
  json_path = out_dir / "survey_findings.json"

  payload = {
      "survey_title": "HSB Virtual Survey Results",
      "timestamp": datetime.now().isoformat(),
      "source": source_name,
      "frames_analyzed": total_frames,
      "pressure_gauge_detected": "Pressure Gauge" in findings,
      "findings": findings,
  }
  json_path.write_text(json.dumps(payload, indent=2))

  pdf = FPDF()
  pdf.add_page()
  pdf.oversized_images = "DOWNSCALE"

  pdf.set_font("Helvetica", "B", 18)
  pdf.cell(0, 12, "HSB Virtual Survey Results:", new_x="LMARGIN", new_y="NEXT")

  pdf.set_font("Helvetica", "", 11)
  pdf.set_text_color(70, 70, 70)
  pdf.cell(
      0,
      7,
      f"Source: {source_name} | Frames Analyzed: {total_frames} | Generated:"
      f" {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
      new_x="LMARGIN",
      new_y="NEXT",
  )
  pdf.ln(5)

  gauge = findings.get("Pressure Gauge")
  pdf.set_font("Helvetica", "B", 14)
  if gauge and gauge["hits"] > 0:
    pdf.set_text_color(20, 130, 50)
    pdf.cell(
        0,
        10,
        f"Pressure Gauge Detected: YES (Peak Confidence: {gauge['max_conf']:.1%})",
        new_x="LMARGIN",
        new_y="NEXT",
    )
  else:
    pdf.set_text_color(180, 40, 40)
    pdf.cell(0, 10, "Pressure Gauge Detected: NO", new_x="LMARGIN", new_y="NEXT")

  pdf.ln(4)
  pdf.set_text_color(20, 20, 20)
  pdf.set_font("Helvetica", "B", 12)
  pdf.cell(0, 8, "Detected Equipment & Hazards:", new_x="LMARGIN", new_y="NEXT")
  pdf.set_font("Helvetica", "", 11)

  if not findings:
    pdf.cell(
        0,
        8,
        "- No target items detected in video stream.",
        new_x="LMARGIN",
        new_y="NEXT",
    )
  else:
    for label, data in findings.items():
      pdf.cell(
          0,
          8,
          f"- {label} [{data['model']}]: {data['hits']} frames (Max Conf:"
          f" {data['max_conf']:.1%})",
          new_x="LMARGIN",
          new_y="NEXT",
      )

  for label, data in findings.items():
    snap = data.get("evidence_image")
    if snap and Path(snap).exists():
      pdf.ln(5)
      pdf.set_font("Helvetica", "B", 11)
      pdf.cell(
          0,
          8,
          f"Evidence - {label} ({data['max_conf']:.1%}):",
          new_x="LMARGIN",
          new_y="NEXT",
      )
      pdf.image(str(snap), w=155)

  pdf.output(str(pdf_path))
  print(f"[SAVED] PDF Report -> {pdf_path}")