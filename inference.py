"""Checkpoint validation, image preprocessing, and binary classification."""

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode


CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
DEFAULT_MODEL = "mobilenet_v3_large_e12"
LABELS = ("Real", "Fake")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MAX_IMAGE_MB = 10
MAX_IMAGE_BYTES = MAX_IMAGE_MB * 1024**2
MAX_IMAGE_PIXELS = 12_000_000
IMAGE_FORMATS = {
    "JPEG": ("jpg", "jpeg"),
    "PNG": ("png",),
    "WEBP": ("webp",),
    "BMP": ("bmp",),
    "GIF": ("gif",),
    "TIFF": ("tif", "tiff"),
}
IMAGE_EXTENSIONS = tuple(extension for extensions in IMAGE_FORMATS.values() for extension in extensions)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    filename: str
    epoch: int | None
    sha256: str | None
    image_size: int
    interpolation: InterpolationMode
    build: Callable[[], nn.Module]
    fake_threshold: float | None = None


def build_mobilenet() -> nn.Module:
    model = models.mobilenet_v3_large(weights=None, dropout=0.2)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(LABELS))
    return model


def build_efficientnet() -> nn.Module:
    model = models.efficientnet_b3(weights=None, dropout=0.3)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(LABELS))
    return model


def build_convnext() -> nn.Module:
    model = models.convnext_tiny(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(LABELS))
    return model


MODEL_SPECS = {
    DEFAULT_MODEL: ModelSpec(
        name="MobileNetV3-Large E12 (không KD)",
        filename="mobilenet_v3_large_e12_epoch39.pt",
        epoch=39,
        sha256="9c619522ae6d9a6b5731236e01b113386e0cbe00700735191c61c134bf751f77",
        image_size=224,
        interpolation=InterpolationMode.BILINEAR,
        build=build_mobilenet,
    ),
    "efficientnet_b3_e03ft": ModelSpec(
        name="EfficientNetB3 E03-FT",
        filename="efficientnet_b3_e03ft_epoch26.pt",
        epoch=26,
        sha256="25b19760b71812e3bca271ebf07f01239e233b08d95c51fbd5482cd8478ccc46",
        image_size=300,
        interpolation=InterpolationMode.BICUBIC,
        build=build_efficientnet,
    ),
    "convnext_tiny_e07": ModelSpec(
        name="ConvNeXt-Tiny E07",
        filename="e7_best_model.pth",
        epoch=None,
        sha256=None,
        image_size=224,
        interpolation=InterpolationMode.BILINEAR,
        build=build_convnext,
        fake_threshold=0.5,
    ),
    "mobilenet_v3_large_e13": ModelSpec(
        name="MobileNetV3-Large E13 (KD T=3)",
        filename="e13_best_model.pth",
        epoch=None,
        sha256=None,
        image_size=224,
        interpolation=InterpolationMode.BILINEAR,
        build=build_mobilenet,
        fake_threshold=0.5,
    ),
}


class CheckpointError(RuntimeError):
    pass


class ImageInputError(ValueError):
    pass


@dataclass(frozen=True)
class LoadedModel:
    model: nn.Module
    spec: ModelSpec
    device: torch.device


@dataclass(frozen=True)
class Prediction:
    class_index: int
    logits: tuple[float, float]
    scores: tuple[float, float]

    @property
    def label(self) -> str:
        return LABELS[self.class_index]


def _verify_sha256(stream: BinaryIO, spec: ModelSpec) -> None:
    if spec.sha256 is None:
        return
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec.sha256:
        raise CheckpointError(
            f"Mã SHA-256 của {spec.filename} không khớp. Mã yêu cầu {spec.sha256}, mã đọc được {digest}."
        )


def verify_checkpoint(model_key: str) -> None:
    spec = MODEL_SPECS[model_key]
    try:
        with (CHECKPOINT_DIR / spec.filename).open("rb") as stream:
            _verify_sha256(stream, spec)
    except OSError as exc:
        raise CheckpointError(f"Không đọc được {spec.filename}. {exc.strerror or exc}") from exc


def load_model(model_key: str, device: str | torch.device = "cpu") -> LoadedModel:
    """Load a raw state dict or a checkpoint with verified training metadata."""
    spec = MODEL_SPECS[model_key]
    device = torch.device(device)
    path = CHECKPOINT_DIR / spec.filename
    try:
        if spec.sha256 is None:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        else:
            with path.open("rb") as stream:
                _verify_sha256(stream, spec)
                stream.seek(0)
                checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    except FileNotFoundError as exc:
        raise CheckpointError(f"Thiếu tệp `checkpoints/{spec.filename}`.") from exc
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"Không đọc được tệp trọng số {spec.filename}. {exc}") from exc

    if not isinstance(checkpoint, dict):
        raise CheckpointError(f"Dữ liệu trong {spec.filename} không đúng cấu trúc của tệp trọng số.")
    state = checkpoint
    if spec.epoch is not None:
        epoch = checkpoint.get("epoch")
        if type(epoch) is not int or epoch != spec.epoch:
            raise CheckpointError(f"Tệp {spec.filename} cần epoch {spec.epoch}, nhưng đọc được {epoch!r}.")
        state = checkpoint.get("model_state_dict")
        if not isinstance(state, dict):
            raise CheckpointError(f"Trường model_state_dict trong {spec.filename} bị thiếu hoặc không hợp lệ.")

    model = spec.build()
    try:
        model.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise CheckpointError(f"Trọng số trong {spec.filename} không tương thích với {spec.name}. {exc}") from exc
    try:
        model.to(device).eval().requires_grad_(False)
    except (RuntimeError, ValueError) as exc:
        raise CheckpointError(f"Không khởi tạo được {spec.name} trên {device}. {exc}") from exc
    return LoadedModel(model, spec, device)


def decode_image(data: bytes) -> Image.Image:
    """Decode one bounded RGB image in memory and apply its display orientation."""
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageInputError(f"Dung lượng ảnh tối đa là {MAX_IMAGE_MB} MB.")
    pixel_limit = f"{MAX_IMAGE_PIXELS:,}".replace(",", ".")
    try:
        with Image.open(BytesIO(data), formats=tuple(IMAGE_FORMATS)) as source:
            # Pillow opens animated and multipage images at their first frame.
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ImageInputError(f"Ảnh được phép có tối đa {pixel_limit} pixel.")
            ImageOps.exif_transpose(source, in_place=True)
            return source.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ImageInputError(f"Ảnh được phép có tối đa {pixel_limit} pixel.") from exc
    except ImageInputError:
        raise
    except (OSError, SyntaxError, ValueError) as exc:
        raise ImageInputError("Không giải mã được ảnh. Hãy kiểm tra tệp và định dạng.") from exc


def prepare_image(image: Image.Image, spec: ModelSpec) -> torch.Tensor:
    preprocess = transforms.Compose(
        [
            transforms.Resize(
                (spec.image_size, spec.image_size),
                interpolation=spec.interpolation,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    return preprocess(image.convert("RGB")).unsqueeze(0)


def predict(loaded: LoadedModel, batch: torch.Tensor) -> Prediction:
    with torch.inference_mode():
        logits = loaded.model(batch.to(loaded.device))
        if logits.shape != (1, len(LABELS)) or not torch.isfinite(logits).all().item():
            raise RuntimeError("Mô hình không trả về hai giá trị logit hữu hạn.")
        scores = logits.softmax(dim=1)
        threshold = loaded.spec.fake_threshold
        if threshold is None:
            class_index = logits.argmax(dim=1).item()
        else:
            class_index = int(scores[0, 1].item() >= threshold)
        return Prediction(
            class_index=class_index,
            logits=tuple(logits[0].tolist()),
            scores=tuple(scores[0].tolist()),
        )
