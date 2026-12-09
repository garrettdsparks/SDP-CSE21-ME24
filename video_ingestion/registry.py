import json
from pathlib import Path
from .adapters import BaseAdapter, ImageClassifierAdapter, YOLODetectorAdapter


def load_active_models(models_dir: Path = Path("models")) -> list[BaseAdapter]:
  config_path = models_dir / "models.json"
  config = {
      "models": [],
      "auto_discover_unlisted_yolo": True,
      "default_yolo_conf": 0.50,
  }
  if config_path.exists():
    config.update(json.loads(config_path.read_text()))

  adapters: list[BaseAdapter] = []
  configured_files: set[str] = set()

  # 1. Load explicitly configured models from models/models.json
  for spec in config.get("models", []):
    pt_file = spec["pt_file"]
    configured_files.add(pt_file)
    if not spec.get("enabled", True):
      continue

    pt_path = models_dir / pt_file
    if not pt_path.exists():
      print(f"[SKIP] {spec['name']} -> {pt_path} not found.")
      continue

    kind = spec.get("kind", "yolo").lower()
    if kind == "yolo":
      adapters.append(
          YOLODetectorAdapter(
              name=spec["name"],
              pt_path=pt_path,
              conf_thresh=spec.get("conf_thresh", 0.50),
              ignore_labels=spec.get("ignore_labels", []),
          )
      )
    elif kind == "classifier":
      adapters.append(
          ImageClassifierAdapter(
              name=spec["name"],
              pt_path=pt_path,
              label_name=spec.get("label_name", spec["name"]),
              framework=spec.get("framework", "timm"),
              arch=spec.get("arch", "efficientnet_b0"),
              num_classes=spec.get("num_classes", 1),
              positive_idx=spec.get("positive_idx", 0),
              img_size=spec.get("img_size", 224),
              conf_thresh=spec.get("conf_thresh", 0.85),
              multicrop=spec.get("multicrop", True),
          )
      )
    print(f"[LOADED] {spec['name']} ({pt_file})")

  # 2. Auto-discover any new .pt files dropped into models/ after pulling dev
  if config.get("auto_discover_unlisted_yolo", True) and models_dir.exists():
    for pt_path in sorted(models_dir.glob("*.pt")):
      if pt_path.name in configured_files:
        continue
      try:
        adapters.append(
            YOLODetectorAdapter(
                name=pt_path.stem,
                pt_path=pt_path,
                conf_thresh=config.get("default_yolo_conf", 0.50),
            )
        )
        print(f"[AUTO-LOADED YOLO] {pt_path.stem} ({pt_path.name})")
      except Exception as exc:
        print(
            f"[SKIP] {pt_path.name} could not auto-load as YOLO ({exc}). "
            "Add its classifier entry to models/models.json."
        )

  return adapters