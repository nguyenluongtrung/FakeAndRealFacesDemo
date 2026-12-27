from dataclasses import replace
import errno
from io import BytesIO
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw
import streamlit as st
from streamlit.testing.v1 import AppTest
import torch

import inference
from demo_samples import DEMO_DIR, DEMO_SAMPLES, FEATURED_SAMPLE
from gradcam import render_gradcam
from inference import (
    DEFAULT_MODEL,
    MAX_IMAGE_BYTES,
    MODEL_SPECS,
    CheckpointError,
    ImageInputError,
    LoadedModel,
    decode_image,
    load_model,
    predict,
    prepare_image,
    verify_checkpoint,
)


EFFICIENTNET = "efficientnet_b3_e03ft"
CONVNEXT = "convnext_tiny_e07"
MOBILENET_KD = "mobilenet_v3_large_e13"
APP = Path(__file__).resolve().parents[1] / "app.py"


def fixture_png(background="peachpuff"):
    with BytesIO() as stream:
        image = Image.new("RGB", (161, 103), background)
        draw = ImageDraw.Draw(image)
        draw.ellipse((42, 11, 117, 93), fill="sienna", outline="black", width=3)
        draw.ellipse((58, 39, 68, 47), fill="black")
        draw.ellipse((90, 39, 100, 47), fill="black")
        draw.arc((66, 53, 94, 76), start=10, end=170, fill="gold", width=3)
        image.save(stream, format="PNG")
        return stream.getvalue()


class CheckpointSmokeTest(unittest.TestCase):
    def test_real_checkpoint_inference_and_gradcam(self):
        image = decode_image(fixture_png())
        inputs = {DEFAULT_MODEL: (39, 224), EFFICIENTNET: (26, 300), CONVNEXT: (None, 224), MOBILENET_KD: (None, 224)}
        devices = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
        for key, (epoch, size) in inputs.items():
            for device in devices:
                with self.subTest(model=key, device=device):
                    verify_checkpoint(key)
                    loaded = load_model(key, device)
                    self.assertEqual(loaded.spec.epoch, epoch)
                    self.assertFalse(loaded.model.training)
                    batch = prepare_image(image, loaded.spec)
                    self.assertEqual(batch.shape, (1, 3, size, size))
                    prediction = predict(loaded, batch)
                    self.assertEqual(len(prediction.logits), 2)
                    self.assertTrue(all(map(math.isfinite, prediction.logits)))
                    self.assertAlmostEqual(sum(prediction.scores), 1.0, places=6)
                    if key in (CONVNEXT, MOBILENET_KD):
                        expected = int(prediction.scores[1] >= 0.5)
                    else:
                        expected = torch.tensor(prediction.logits).argmax().item()
                    self.assertEqual(prediction.class_index, expected)
                    overlay = render_gradcam(loaded, batch, prediction, image)
                    self.assertEqual(overlay.size, image.size)
                    self.assertEqual(overlay.mode, "RGB")
                    self.assertTrue(all(parameter.grad is None for parameter in loaded.model.parameters()))

    def test_equal_scores_use_each_models_decision_rule(self):
        logits = torch.zeros(1, 2)
        for key, expected in ((DEFAULT_MODEL, "Real"), (EFFICIENTNET, "Real"),
                              (CONVNEXT, "Fake"), (MOBILENET_KD, "Fake")):
            with self.subTest(model=key):
                loaded = LoadedModel(torch.nn.Identity(), MODEL_SPECS[key], torch.device("cpu"))
                prediction = predict(loaded, logits)
                self.assertEqual(prediction.scores, (0.5, 0.5))
                self.assertEqual(prediction.label, expected)

    def test_raw_checkpoint_rejects_missing_and_unexpected_keys(self):
        path = inference.CHECKPOINT_DIR / MODEL_SPECS[MOBILENET_KD].filename
        with patch("inference.torch.load", return_value={"unexpected": torch.zeros(1)}) as read:
            with self.assertRaisesRegex(CheckpointError, f"{path.name} không tương thích"):
                load_model(MOBILENET_KD)
        read.assert_called_once_with(path, map_location="cpu", weights_only=True)

    def test_empty_heatmap_keeps_original_pixels(self):
        image = decode_image(fixture_png())
        loaded = load_model(DEFAULT_MODEL)
        batch = prepare_image(image, loaded.spec)
        prediction = predict(loaded, batch)
        with patch("gradcam.torch.autograd.grad", side_effect=lambda _, x: (torch.zeros_like(x),)):
            overlay = render_gradcam(loaded, batch, prediction, image)
        self.assertEqual(overlay.tobytes(), image.tobytes())

    def test_image_limits_and_formats(self):
        with self.assertRaisesRegex(ImageInputError, "10 MB"):
            decode_image(bytes(MAX_IMAGE_BYTES + 1))
        with BytesIO() as stream:
            Image.new("1", (4001, 3000)).save(stream, format="PNG")
            with self.assertRaisesRegex(ImageInputError, r"12\.000\.000 pixel"):
                decode_image(stream.getvalue())
        for format_name in ("JPEG", "PNG", "WEBP", "BMP", "GIF", "TIFF"):
            with self.subTest(format=format_name), BytesIO() as stream:
                Image.new("RGB", (32, 41)).save(stream, format=format_name)
                decoded = decode_image(stream.getvalue())
                self.assertEqual(decoded.size, (32, 41))
                self.assertEqual(decoded.mode, "RGB")
        with self.assertRaisesRegex(ImageInputError, "Không giải mã được ảnh"):
            decode_image(b"broken image")
        with BytesIO() as stream:
            Image.new("RGB", (32, 41)).save(stream, format="PPM")
            with self.assertRaisesRegex(ImageInputError, "Không giải mã được ảnh"):
                decode_image(stream.getvalue())

    def test_multiframe_uploads_use_first_image(self):
        first = Image.new("RGB", (32, 41), "red")
        second = Image.new("RGB", first.size, "blue")
        for format_name in ("GIF", "TIFF", "WEBP"):
            with self.subTest(format=format_name), BytesIO() as stream:
                first.save(stream, format=format_name, save_all=True, append_images=[second],
                           duration=100, lossless=True)
                self.assertEqual(decode_image(stream.getvalue()).tobytes(), first.tobytes())


class AppFlowTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("FACE_APP_DEVICE", None)
        self.app = AppTest.from_file(str(APP), default_timeout=60)

    def upload(self, data=None, *, filename="sample.png", mime_type="image/png"):
        self.app.file_uploader(key="upload").upload(
            filename, fixture_png() if data is None else data, mime_type
        ).run()

    def analysis_image_count(self):
        # The hero always shows the featured demo portrait in addition to the analysis images.
        return len(self.app.get("image")) - 1

    def assert_no_prediction(self):
        self.assertFalse(self.app.exception)
        self.assertNotIn("Kết quả phân tích", [element.value for element in self.app.subheader])

    def assert_prediction(self, model_name):
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        self.assertIn("Kết quả phân tích", [element.value for element in self.app.subheader])
        self.assertIn("**Điểm mô hình**", [element.value for element in self.app.markdown])
        self.assertTrue(any(model_name in element.value for element in self.app.caption))

    def test_upload_new_formats(self):
        self.app.run()
        formats = {"webp": "WEBP", "bmp": "BMP", "gif": "GIF", "tif": "TIFF", "tiff": "TIFF"}
        for extension, format_name in formats.items():
            with self.subTest(extension=extension), BytesIO() as stream:
                Image.new("RGB", (32, 41), "skyblue").save(stream, format=format_name)
                self.app.file_uploader(key="upload").upload(
                    f"sample.{extension}", stream.getvalue(), f"image/{format_name.lower()}"
                ).run()
                self.assertFalse(self.app.error)
                self.assertFalse(self.app.button(key="analyze").disabled)
                self.assertEqual(self.analysis_image_count(), 1)
        self.app.button(key="analyze").click().run()
        self.assert_prediction(MODEL_SPECS[DEFAULT_MODEL].name)

    def test_upload_analysis_and_reruns(self):
        self.app.run()
        self.assertEqual(self.app.selectbox(key="model").value, DEFAULT_MODEL)
        self.assertEqual([selectbox.key for selectbox in self.app.selectbox], ["model"])
        self.assertTrue(self.app.button(key="analyze").disabled)
        self.upload()
        self.assertFalse(self.app.button(key="analyze").disabled)
        self.assertEqual(self.analysis_image_count(), 1)
        self.app.button(key="analyze").click().run()
        self.assert_prediction(MODEL_SPECS[DEFAULT_MODEL].name)
        self.assertTrue(any(caption.value.endswith(" · CPU") for caption in self.app.caption))
        self.assertIn("Điểm softmax được làm tròn đến hai chữ số thập phân.",
                      [el.value for el in self.app.caption])
        self.assertEqual(self.app.metric[1].value, "—")
        self.app.toggle(key="show_cam").set_value(True).run()
        self.assert_prediction(MODEL_SPECS[DEFAULT_MODEL].name)
        self.assertEqual(self.analysis_image_count(), 2)
        self.assertIn("**Vùng ảnh ảnh hưởng đến dự đoán**", [el.value for el in self.app.markdown])
        self.assertIn("Màu ấm hơn biểu thị các vùng đóng góp nhiều hơn vào lớp được dự đoán.",
                      [el.value for el in self.app.caption])
        self.assertTrue(self.app.metric[1].value.endswith(" ms"))
        self.app.toggle(key="show_cam").set_value(False).run()
        self.assert_prediction(MODEL_SPECS[DEFAULT_MODEL].name)
        self.assertEqual(self.analysis_image_count(), 1)
        self.assertEqual(self.app.metric[1].value, "—")
        self.upload(fixture_png("skyblue"))
        self.assert_no_prediction()
        self.app.button(key="analyze").click().run()
        self.assert_prediction(MODEL_SPECS[DEFAULT_MODEL].name)
        self.app.selectbox(key="model").set_value(EFFICIENTNET).run()
        self.assert_no_prediction()
        self.app.toggle(key="show_cam").set_value(True).run()
        self.app.button(key="analyze").click().run()
        self.assert_prediction(MODEL_SPECS[EFFICIENTNET].name)
        self.assertEqual(self.analysis_image_count(), 2)
        self.upload(b"broken image")
        self.assert_no_prediction()
        self.assertTrue(self.app.button(key="analyze").disabled)
        self.assertIn("Không giải mã được ảnh", self.app.error[0].value)

    def test_demo_samples_show_source_and_live_misclassifications(self):
        expected_predictions = {
            FEATURED_SAMPLE: ("Fake", "Fake", "Real", "Fake"),
            "jessica-meir.jpg": ("Real", "Real", "Real", "Real"),
            "stylegan2-portrait.jpg": ("Fake", "Real", "Real", "Real"),
            "this-person-does-not-exist.jpg": ("Real", "Real", "Real", "Real"),
        }
        models = (DEFAULT_MODEL, EFFICIENTNET, CONVNEXT, MOBILENET_KD)
        self.app.run()
        self.assert_no_prediction()
        self.assertEqual(self.app.selectbox(key="model").options, [MODEL_SPECS[key].name for key in models])
        for model_index, model_key in enumerate(models):
            self.app.selectbox(key="model").set_value(model_key).run()
            for filename, expected in expected_predictions.items():
                with self.subTest(model=model_key, sample=filename):
                    self.upload((DEMO_DIR / filename).read_bytes(), filename="imported.jpg", mime_type="image/jpeg")
                    self.assert_no_prediction()
                    self.assertEqual(self.analysis_image_count(), 1)
                    sample = DEMO_SAMPLES[filename]
                    self.assertTrue(any(sample.source_url in caption.value for caption in self.app.caption))
                    self.app.button(key="analyze").click().run()
                    self.assert_prediction(MODEL_SPECS[model_key].name)
                    label = expected[model_index]
                    display_label = {"Real": "Ảnh thật", "Fake": "Ảnh giả"}[label]
                    self.assertTrue(any(f'>{display_label}</p>' in element.value
                                        for element in self.app.markdown))
                    warnings = [warning.value for warning in self.app.warning]
                    self.assertEqual(any("Mô hình dự đoán sai ảnh mẫu này" in warning for warning in warnings),
                                     label != sample.label)

        self.app.file_uploader(key="upload").clear().run()
        self.assert_no_prediction()
        self.assertTrue(self.app.button(key="analyze").disabled)
        self.upload(filename=FEATURED_SAMPLE)
        self.assertFalse(self.app.button(key="analyze").disabled)
        self.assertFalse(any("Nhãn gốc" in caption.value for caption in self.app.caption))

    def test_cuda_request_falls_back_to_cpu_when_unavailable(self):
        os.environ["FACE_APP_DEVICE"] = "cuda"
        with patch("torch.cuda.is_available", return_value=False):
            self.app.run()
            self.assertIn("CUDA không khả dụng", self.app.warning[0].value)
            self.upload()
            self.app.button(key="analyze").click().run()
        self.assert_prediction(MODEL_SPECS[DEFAULT_MODEL].name)
        self.assertTrue(any(caption.value.endswith(" · CPU") for caption in self.app.caption))

    def test_missing_checkpoint_leaves_other_model_available(self):
        missing = inference.CHECKPOINT_DIR / MODEL_SPECS[DEFAULT_MODEL].filename
        original_stat = Path.stat

        def stat(path, *args, **kwargs):
            if path == missing:
                raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(path))
            return original_stat(path, *args, **kwargs)

        with patch.object(Path, "stat", stat):
            self.app.run()
            self.upload()
            self.assertTrue(self.app.button(key="analyze").disabled)
            self.assertIn(missing.name, self.app.error[0].value)
            listed_files = self.app.code[0].value.splitlines()
            self.assertNotIn(missing.name, listed_files)
            for key in (EFFICIENTNET, CONVNEXT, MOBILENET_KD):
                self.assertIn(MODEL_SPECS[key].filename, listed_files)
            self.app.selectbox(key="model").set_value(EFFICIENTNET).run()
            self.app.button(key="analyze").click().run()
            self.assert_prediction(MODEL_SPECS[EFFICIENTNET].name)

    def test_failed_verification_leaves_other_model_available(self):
        bad_spec = replace(MODEL_SPECS[EFFICIENTNET], sha256="0" * 64)
        st.cache_data.clear()
        try:
            with patch.dict(MODEL_SPECS, {EFFICIENTNET: bad_spec}):
                self.app.run()
                self.assertIn("SHA-256", self.app.warning[0].value)
                self.upload()
                self.app.button(key="analyze").click().run()
                self.assert_prediction(MODEL_SPECS[DEFAULT_MODEL].name)
                self.app.selectbox(key="model").set_value(EFFICIENTNET).run()
                self.assert_no_prediction()
                self.assertTrue(self.app.button(key="analyze").disabled)
                self.assertIn("SHA-256", self.app.error[0].value)
        finally:
            st.cache_data.clear()

    def test_gradcam_failure_keeps_prediction(self):
        self.app.run()
        self.upload()
        self.app.toggle(key="show_cam").set_value(True).run()
        with patch("gradcam.render_gradcam", side_effect=RuntimeError("Test Grad-CAM failure")):
            self.app.button(key="analyze").click().run()
        self.assert_prediction(MODEL_SPECS[DEFAULT_MODEL].name)
        self.assertIn("Không tạo được bản đồ Grad-CAM", self.app.warning[0].value)
        self.assertEqual(self.analysis_image_count(), 1)
