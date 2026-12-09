from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image
import timm
import torch
from torchvision import models as tv_models, transforms

try:
  from ultralytics import YOLO
except ImportError:
  YOLO = None


def get_device() -> torch.device:
  if torch.cuda.is_available():
    return torch.device("cuda")
  if torch.backends.mps.is_available():
    return torch.device("mps")
  return torch.device("cpu")


@dataclass
class Detection:
  model_name: str
  label: str
  conf: float
  box: tuple[int, int, int, int]  # (x1, y1, x2, y2)


class BaseAdapter:

  def __init__(self, name: str, conf_thresh: float):
    self.name = name
    self.conf_thresh = conf_thresh

  def predict(
      self, frame_bgr: np.ndarray, pil_img: Image.Image
  ) -> list[Detection]:
    raise NotImplementedError


class YOLODetectorAdapter(BaseAdapter):
  """For Ultralytics YOLO .pt detectors (boiler, boiler parts, fire extinguisher, daisy chain)."""

  def __init__(
      self,
      name: str,
      pt_path: Path,
      conf_thresh: float = 0.50,
      ignore_labels: list[str] | None = None,
  ):
    super().__init__(name, conf_thresh)
    if YOLO is None:
      raise ImportError("Run `pip install ultralytics` to load YOLO .pt files.")
    self.device = get_device()
    self.model = YOLO(str(pt_path))
    self.yolo_dev = "mps" if self.device.type == "mps" else self.device.type
    self.ignore_labels = set(ignore_labels or [])

  def predict(
      self, frame_bgr: np.ndarray, pil_img: Image.Image
  ) -> list[Detection]:
    result = self.model.predict(
        frame_bgr, conf=self.conf_thresh, device=self.yolo_dev, verbose=False
    )[0]
    if result.boxes is None:
      return []

    detections = []
    for box, cls_id, conf in zip(
        result.boxes.xyxy.cpu().tolist(),
        result.boxes.cls.cpu().tolist(),
        result.boxes.conf.cpu().tolist(),
    ):
      label = result.names[int(cls_id)]
      if label in self.ignore_labels:
        continue
      x1, y1, x2, y2 = map(int, box)
      detections.append(
          Detection(
              model_name=self.name,
              label=label,
              conf=float(conf),
              box=(x1, y1, x2, y2),
          )
      )
    return detections


class ImageClassifierAdapter(BaseAdapter):
  """For non-YOLO classifiers (timm, torchvision, or TorchScript .pt weights)."""

  def __init__(
      self,
      name: str,
      pt_path: Path,
      label_name: str,
      framework: str = "timm",
      arch: str = "efficientnet_b0",
      num_classes: int = 1,
      positive_idx: int = 0,
      img_size: int = 224,
      conf_thresh: float = 0.85,
      multicrop: bool = True,
  ):
    super().__init__(name, conf_thresh)
    self.device = get_device()
    self.label_name = label_name
    self.num_classes = num_classes
    self.positive_idx = positive_idx
    self.multicrop = multicrop

    self.tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    if framework == "timm":
      model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
      model.load_state_dict(
          torch.load(pt_path, map_location=self.device, weights_only=True)
      )
    elif framework == "torchvision":
      model = getattr(tv_models, arch)(weights=None, num_classes=num_classes)
      model.load_state_dict(
          torch.load(pt_path, map_location=self.device, weights_only=True)
      )
    elif framework == "torchscript":
      model = torch.jit.load(str(pt_path), map_location=self.device)
    else:
      raise ValueError(f"Unsupported framework: {framework}")

    self.model = model.to(self.device).eval()

  def _candidate_boxes(self, w: int, h: int) -> list[tuple[int, int, int, int]]:
    if not self.multicrop:
      return [(12, 12, w - 12, h - 12)]
    mx, my = w // 2, h // 2
    px, py = int(w * 0.08), int(h * 0.08)
    return [
        (12, 12, w - 12, h - 12),
        (int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8)),
        (0, 0, mx + px, my + py),
        (mx - px, 0, w, my + py),
        (0, my - py, mx + px, h),
        (mx - px, my - py, w, h),
    ]

  @torch.no_grad()
  def predict(
      self, frame_bgr: np.ndarray, pil_img: Image.Image
  ) -> list[Detection]:
    w, h = pil_img.size
    boxes = self._candidate_boxes(w, h)
    batch = torch.stack([self.tfms(pil_img.crop(b)) for b in boxes]).to(
        self.device
    )
    logits = self.model(batch)

    if self.num_classes == 1:
      probs = torch.sigmoid(logits).cpu().numpy().flatten()
    else:
      probs = (
          torch.softmax(logits, dim=-1)[:, self.positive_idx].cpu().numpy()
      )

    best_idx = int(np.argmax(probs))
    best_prob = float(probs[best_idx])
    if best_prob < self.conf_thresh:
      return []

    return [
        Detection(
            model_name=self.name,
            label=self.label_name,
            conf=best_prob,
            box=boxes[best_idx],
        )
    ]