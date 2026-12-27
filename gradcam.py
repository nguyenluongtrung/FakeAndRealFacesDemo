"""Compute one Grad-CAM overlay without adding hooks to the cached model."""

import numpy as np
from PIL import Image
import torch
from torchvision.models import ConvNeXt

from inference import LoadedModel, Prediction


def render_gradcam(
    loaded: LoadedModel,
    batch: torch.Tensor,
    prediction: Prediction,
    image: Image.Image,
) -> Image.Image:
    model = loaded.model
    with torch.inference_mode(False):
        with torch.no_grad():
            features = model.features(batch.to(loaded.device))
        with torch.enable_grad():
            features.requires_grad_(True)
            pooled = model.avgpool(features)
            # ConvNeXt normalizes the 4D tensor before flattening inside its classifier.
            if not isinstance(model, ConvNeXt):
                pooled = torch.flatten(pooled, 1)
            logits = model.classifier(pooled)
            expected = logits.new_tensor([prediction.logits])
            torch.testing.assert_close(logits.detach(), expected, rtol=1e-4, atol=1e-5)
            (gradients,) = torch.autograd.grad(logits[0, prediction.class_index], features)

        with torch.no_grad():
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            heatmap = (weights * features).sum(dim=1)[0].relu()
            if not torch.isfinite(heatmap).all().item():
                raise RuntimeError("Bản đồ Grad-CAM có giá trị không hữu hạn.")
            peak = heatmap.max().item()
            if peak <= 0:
                return image.copy()
            mask = (heatmap / peak * 255).round().to(torch.uint8).cpu().numpy()

    intensity = Image.fromarray(mask).resize(image.size, Image.Resampling.BILINEAR)
    # Blend through a warm color ramp. Zero intensity leaves the photo untouched.
    levels = np.arange(256)
    palette = np.array([(110, 17, 44), (225, 64, 27), (255, 224, 81), (255, 251, 207)])
    channels = [
        intensity.point(np.interp(levels, [0, 96, 207, 255], channel).round().astype(int).tolist())
        for channel in palette.T
    ]
    color = Image.merge("RGB", channels)
    opacity = intensity.point([round(0.7 * level) for level in range(256)])
    return Image.composite(color, image, opacity)
