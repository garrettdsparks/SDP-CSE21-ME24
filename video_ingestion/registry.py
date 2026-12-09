from pathlib import Path
from .adapters import BaseAdapter, ImageClassifierAdapter, YOLODetectorAdapter

MODEL_SPECS = [
    {
        "name": "pressure_gauge_classifier",
        "pt_file": "best_gauge_model.pt",
        "kind": "classifier",
        "label_name": "Pressure Gauge",
        "framework": "timm",
        "arch": "efficientnet_b0",
        "num_classes": 1,
        "conf_thresh": 0.85,
        "multicrop": True,
    },
    {
        "name": "daisy_chain_classifier",
        "pt_file": "daisy_chain.pt",
        "kind": "classifier",
        "label_name": "Daisy Chain Hazard",
        "framework": "timm",
        "arch": "efficientnet_b0",
        "num_classes": 1,
        "conf_thresh": 0.80,
        "multicrop": False,
    },
    {
        "name": "fire_extinguisher_locator",
        "pt_file": "fire_extinguisher.pt",
        "kind": "yolo",
        "conf_thresh": 0.50,
    },
    {
        "name": "boiler_detector",
        "pt_file": "boiler_detector.pt",
        "kind": "yolo",
        "conf_thresh": 0.50,
    },
    {
        "name": "boiler_part_detector",
        "pt_file": "boiler_part_detector.pt",
        "kind": "yolo",
        "conf_thresh": 0.45,
    },
]


def load_active_models(models_dir: Path = Path("models")) -> list[BaseAdapter]:
  adapters: list[BaseAdapter] = []
  for spec in MODEL_SPECS:
    pt_path = models_dir / spec["pt_file"]
    if not pt_path.exists():
      print(f"[SKIP] {spec['name']} -> {pt_path} not in models/ yet.")
      continue

    if spec["kind"] == "yolo":
      adapters.append(
          YOLODetectorAdapter(
              name=spec["name"],
              pt_path=pt_path,
              conf_thresh=spec.get("conf_thresh", 0.50),
          )
      )
    elif spec["kind"] == "classifier":
      adapters.append(
          ImageClassifierAdapter(
              name=spec["name"],
              pt_path=pt_path,
              label_name=spec["label_name"],
              framework=spec.get("framework", "timm"),
              arch=spec.get("arch", "efficientnet_b0"),
              num_classes=spec.get("num_classes", 1),
              positive_idx=spec.get("positive_idx", 0),
              img_size=spec.get("img_size", 224),
              conf_thresh=spec.get("conf_thresh", 0.85),
              multicrop=spec.get("multicrop", True),
          )
      )
    print(f"[LOADED] {spec['name']} ({pt_path.name})")

  return adapters