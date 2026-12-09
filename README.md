# AI-Augmented Virtual Survey Platform

**UConn Senior Design Project — CSE Team 21 & ME Team 24**  
**Industry Sponsor:** The Hartford Steam Boiler Inspection and Insurance Company (HSB)

## Overview

This repository houses the software, computer vision models, and video ingestion pipeline for an AI-augmented virtual inspection platform developed in collaboration with The Hartford Steam Boiler Inspection and Insurance Company (HSB). The system processes live video streams and recorded mechanical room walkthroughs to automatically detect boiler equipment, subcomponents, pressure gauges, fire safety assets, and electrical hazards, generating structured inspection findings and formatted PDF survey reports.

## Key Capabilities

* **Multi-Model Video Ingestion:** Processes recorded video files and live camera streams through a configuration-driven model registry (`models.json`) supporting both object detectors and image classifiers.
* **Equipment & Component Detection:** Identifies boilers (`Boiler`) and key mechanical subassemblies (`body`, `burner_assembly`, `gas_train`, `pressure_gauge`) using Ultralytics YOLO models alongside a dedicated `timm` EfficientNet-B0 binary pressure gauge classifier.
* **Safety & Hazard Screening:** Detects fire extinguishers (`extinguisher`) and electrical hazards (`daisy_chained_power_strip`, `overloaded-socket`) to support remote risk engineering assessments.
* **Automated Survey Reporting:** Captures peak-confidence annotated evidence frames and exports both machine-readable JSON summaries (`survey_findings.json`) and formatted inspection reports (`HSB_Virtual_Survey_Results.pdf`).
* **Cross-Platform Hardware Acceleration:** Automatically selects NVIDIA CUDA, Apple Silicon Metal Performance Shaders (MPS), or CPU execution depending on the host environment.

## Active Vision Models

| Model Role | Checkpoint | Architecture / Framework | Target Detections |
| :--- | :--- | :--- | :--- |
| Pressure Gauge Classifier | `best_gauge_model.pt` | EfficientNet-B0 (`timm`) | Pressure gauges (multi-crop inference) |
| Boiler Detector | `boiler_best.pt` | Ultralytics YOLO | Boiler units |
| Boiler Part Detector | `parts_best.pt` | Ultralytics YOLO | Boiler body, burner assembly, gas train, pressure gauge |
| Fire Extinguisher Locator | `extinguisher_best.pt` | Ultralytics YOLO | Fire extinguishers |
| Electrical Hazard Detector | `daisy_best.pt` | Ultralytics YOLO | Daisy-chained power strips, overloaded sockets |

## Team & Project Sponsorship

* **University of Connecticut — School of Computing (CSE Team 21):** Garrett Sparks (Team Lead), Elliston Howells, Tyler Hubeny
* **University of Connecticut — Mechanical Engineering (ME Team 24):** Zachary Gries, Pierce Lutz
* **Industry Sponsor & Mentor:** Joshua Gemmell, The Hartford Steam Boiler Inspection and Insurance Company (HSB)

## Notes on Repository Hygiene

Large video walkthroughs, raw training datasets, and generated survey outputs are excluded via `.gitignore` to keep pull requests clean and lightweight across team branches.

**Google Drive:** [https://drive.google.com/drive/folders/1XtAQRWgPB5L5HTKfFptaWK3nfPt_br7i?usp=drive_link](https://drive.google.com/drive/u/0/folders/1s7KUyd1pFQf3B2eKBJkMHXYjlbomaW8n)