# Real and Fake Faces

A local Streamlit app for Nguyen Luong Trung's Real and Fake Faces project. The Vietnamese interface lets you upload a face image or try a bundled sample, choose a model, and see both class scores and an optional Grad-CAM overlay.

## Run on Windows

Install [64-bit Python 3.12](https://www.python.org/downloads/windows/) and the [Microsoft Visual C++ x64 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). Use these commands in PowerShell from the project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation, run the install and launch commands with `.\.venv\Scripts\python.exe` in place of `python`. The app opens at `http://127.0.0.1:8501` and defaults to CPU.

For CUDA on a compatible NVIDIA system, install the Windows CUDA builds after the main setup. This command uses the CUDA 12.8 wheels. Other builds are listed in the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/#v2110).

```powershell
python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

Set `FACE_APP_DEVICE` before starting Streamlit. If CUDA is unavailable, the app displays a warning and uses CPU. Set the variable to `cpu` to return to the default.

```powershell
$env:FACE_APP_DEVICE = 'cuda'
python -m streamlit run app.py
```

## Local checkpoints

Keep these files in the project's `checkpoints/` directory. The app verifies the SHA-256 digest and stored epoch for E12 and E03-FT. It reads E07 and E13 as raw state dictionaries. All four models load their state dictionaries with `strict=True`. If a file is missing, the app lists the files in `checkpoints/` and reports the expected filename.

| Model | Checkpoint | Epoch | Direct resize |
| --- | --- | ---: | --- |
| MobileNetV3-Large E12 (default, no KD) | `mobilenet_v3_large_e12_epoch39.pt` | 39 | 224 × 224, bilinear |
| EfficientNetB3 E03-FT | `efficientnet_b3_e03ft_epoch26.pt` | 26 | 300 × 300, bicubic |
| ConvNeXt-Tiny E07 | `e7_best_model.pth` | — | 224 × 224, bilinear |
| MobileNetV3-Large E13 (KD T=3) | `e13_best_model.pth` | — | 224 × 224, bilinear |

## Analyze an image

1. Choose a model under **Mô hình**. Drag and drop an image into the upload area or click **Chọn tệp** to browse. Supported formats include JPEG (`.jpg` or `.jpeg`), PNG, WebP, BMP, GIF, and TIFF (`.tif` or `.tiff`). The app processes the first frame or page of animated or multipage images in memory. The limits are 10 MB per file and 12 million pixels for the image analyzed.
2. Select **Phân tích ảnh**. The labels are `Real = 0` (**Ảnh thật**) and `Fake = 1` (**Ảnh giả**). E12 and E03-FT pick the highest logit. E07 and E13 predict Fake when its softmax score is at least 0.5. **Điểm mô hình** shows both softmax scores rounded to two decimals. A displayed 100,00% can result from rounding.
3. Turn on **Hiện bản đồ Grad-CAM** before or after analysis. Warmer colors indicate regions contributing more to the predicted class.

**Suy luận** covers prediction, including transfer to the selected device. **Grad-CAM** covers the attribution pass, heatmap processing, and overlay. **Tổng xử lý** includes reading and decoding the image, preprocessing, inference, and any Grad-CAM work while the toggle is on. Checkpoint verification and loading are outside these measurements.

## Demo images

Use **Tải ảnh mẫu** to download a sample, or find the JPEGs in [`assets/demo`](assets/demo). Import the file through the same upload area as your own images. When an upload matches a bundled JPEG byte for byte, the app displays the source label and compares it with the live prediction. The table records CPU results for the bundled files.

| Image | Known label | MobileNetV3-Large E12 | EfficientNetB3 E03-FT | ConvNeXt-Tiny E07 | MobileNetV3-Large E13 | Source and license |
| --- | --- | --- | --- | --- | --- | --- |
| Chân dung tổng hợp GAN | Fake | **Fake (98.60%)** | **Fake (99.02%)** | **Real (misclassification)** | **Fake (78.81%)** | bod lnga klang. Original 1,024 × 1,024 JPEG, listed as public domain on Commons. [Source](https://commons.wikimedia.org/wiki/File:GAN_deepfake_white_girl.jpg) |
| Chân dung Jessica Meir | Real | Real | Real | Real | Real | NASA/Bill Ingalls, U.S. public domain. Wikimedia crop resized to 675 × 900. [Source](https://commons.wikimedia.org/wiki/File:Jessica_Meir_%28portrait_crop%29.jpg) |
| Chân dung StyleGAN2 | Fake | Fake | **Real (misclassification)** | **Real (misclassification)** | **Real (misclassification)** | Datasciencearabic1 / StyleGAN2. Original JPEG. [Source](https://commons.wikimedia.org/wiki/File:This_person_doesn%27t_exist_Imagined_by_a_GAN_%28generative_adversarial_network%29_StyleGAN2_%28Dec_2019%29.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| This Person Does Not Exist | Fake | **Real (misclassification)** | **Real (misclassification)** | **Real (misclassification)** | **Real (misclassification)** | This Person Does Not Exist / StyleGAN2. Original JPEG, listed as public domain on Commons. [Source](https://commons.wikimedia.org/wiki/File:This_Person_Does_Not_Exist_example.jpg) |

The Grad-CAM overlay of the CC BY-SA 4.0 sample is available under the same license.

## Reuse and verify

`inference.py` contains the model registry and can be imported without Streamlit. For cross-dataset evaluation, call `load_model` once per model and device, then call `prepare_image(image, loaded.spec)` and `predict(loaded, batch)` for each PIL image. Preprocessing applies RGB conversion, direct antialiased resize, tensor conversion, and ImageNet normalization. `gradcam.py` computes the overlay and checks its logits against the plain forward. `app.py` caches loaded models by checkpoint file revision and device.

Run the real-checkpoint smoke tests and Streamlit interaction tests from the project directory.

```powershell
python -m unittest discover -s tests -v
```

The tests use generated in-memory images and the bundled demo images. They exercise all four checkpoints. CUDA inference and Grad-CAM are included in the smoke test when PyTorch reports CUDA is available.
