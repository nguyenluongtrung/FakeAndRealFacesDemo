"""Local Streamlit interface for Real and Fake Faces."""

from dataclasses import dataclass
from os import getenv
from pathlib import Path
from time import perf_counter

from PIL import Image
import streamlit as st
import torch

from demo_samples import DEMO_DIR, DEMO_SAMPLES, FEATURED_SAMPLE, DemoSample
from gradcam import render_gradcam
from inference import (
    CHECKPOINT_DIR,
    DEFAULT_MODEL,
    IMAGE_EXTENSIONS,
    LABELS,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_MB,
    MAX_IMAGE_PIXELS,
    MODEL_SPECS,
    CheckpointError,
    ImageInputError,
    LoadedModel,
    Prediction,
    decode_image,
    load_model,
    predict,
    prepare_image,
    verify_checkpoint,
)


Revision = tuple[int, int, int, int]
Selection = tuple[str, str, Revision]
ASSET_DIR = Path(__file__).resolve().parent / "assets"
DISPLAY_LABELS = dict(zip(LABELS, ("Ảnh thật", "Ảnh giả"), strict=True))
PIXEL_LIMIT = f"{MAX_IMAGE_PIXELS:,}".replace(",", ".")


@dataclass
class Analysis:
    selection: Selection
    prediction: Prediction
    batch: torch.Tensor
    inference_ms: float
    base_ms: float
    cam_ms: float | None = None
    overlay: Image.Image | None = None
    cam_error: str | None = None


@st.cache_data(show_spinner=False, max_entries=8)
def checkpoint_error(model_key: str, revision: Revision) -> str | None:
    try:
        verify_checkpoint(model_key)
    except CheckpointError as exc:
        return str(exc)
    return None


@st.cache_resource(show_spinner=False, max_entries=4)
def cached_model(model_key: str, device: str, revision: Revision) -> LoadedModel:
    return load_model(model_key, device)


@st.cache_data(show_spinner=False)
def demo_image_files() -> dict[str, bytes]:
    files = {}
    for filename in DEMO_SAMPLES:
        try:
            files[filename] = (DEMO_DIR / filename).read_bytes()
        except OSError:
            continue
    return files


def checkpoint_status(model_key: str) -> tuple[Revision | None, str | None]:
    path = CHECKPOINT_DIR / MODEL_SPECS[model_key].filename
    try:
        info = path.stat()
    except FileNotFoundError:
        return None, f"Thiếu tệp `checkpoints/{path.name}`."
    except OSError as exc:
        return None, f"Không truy cập được `{path.name}`. {exc.strerror or exc}"
    revision = (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)
    return revision, checkpoint_error(model_key, revision)


def clear_analysis() -> None:
    st.session_state.pop("analysis", None)


def format_time(value: float) -> str:
    return f"{value:.1f}".replace(".", ",") + " ms"


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def analyze(selection: Selection, image: Image.Image, read_ms: float) -> Analysis:
    loaded = cached_model(*selection)
    synchronize(loaded.device)
    start = perf_counter()
    batch = prepare_image(image, loaded.spec)
    inference_start = perf_counter()
    prediction = predict(loaded, batch)
    synchronize(loaded.device)
    end = perf_counter()
    return Analysis(
        selection, prediction, batch,
        inference_ms=(end - inference_start) * 1000,
        base_ms=read_ms + (end - start) * 1000,
    )


def add_gradcam(analysis: Analysis, image: Image.Image) -> None:
    start = None
    try:
        loaded = cached_model(*analysis.selection)
        synchronize(loaded.device)
        start = perf_counter()
        analysis.overlay = render_gradcam(loaded, analysis.batch, analysis.prediction, image)
        synchronize(loaded.device)
    except Exception as exc:
        analysis.overlay = None
        analysis.cam_error = str(exc)
    finally:
        if start is not None:
            analysis.cam_ms = (perf_counter() - start) * 1000


def render_result(
    analysis: Analysis, image: Image.Image, show_cam: bool, sample: DemoSample | None,
) -> None:
    model_key, device, _ = analysis.selection
    spec = MODEL_SPECS[model_key]
    label = analysis.prediction.label
    st.subheader("Kết quả phân tích", anchor=False)
    st.markdown(f'<p class="verdict {label.lower()}">{DISPLAY_LABELS[label]}</p>', unsafe_allow_html=True)
    model_details = [spec.name]
    if spec.epoch is not None:
        model_details.append(f"Trọng số ở epoch {spec.epoch}")
    st.caption(" · ".join([*model_details, device.upper()]))
    if sample is not None:
        if label == sample.label:
            st.success("Dự đoán khớp với nhãn gốc.", icon=":material/check_circle:")
        else:
            st.warning(f"Mô hình dự đoán sai ảnh mẫu này. Nhãn gốc là **{DISPLAY_LABELS[sample.label]}**.")
    st.markdown("**Điểm mô hình**")
    st.caption("Điểm softmax được làm tròn đến hai chữ số thập phân.")
    for label, score in zip(LABELS, analysis.prediction.scores, strict=True):
        score_text = f"{score:.2%}".replace(".", ",")
        st.progress(score, text=f"{DISPLAY_LABELS[label]} · {score_text}")

    st.divider()
    cam_ms = analysis.cam_ms if show_cam else None
    inference, cam, total = st.columns(3)
    inference.metric("Suy luận", format_time(analysis.inference_ms), border=True)
    cam.metric("Grad-CAM", format_time(cam_ms) if cam_ms is not None else "—", border=True)
    total.metric("Tổng xử lý", format_time(analysis.base_ms + (cam_ms or 0.0)), border=True)
    st.caption("Thời gian xử lý chưa tính bước kiểm tra và nạp trọng số.")

    if show_cam and analysis.overlay is not None:
        st.markdown("**Vùng ảnh ảnh hưởng đến dự đoán**")
        st.caption("Màu ấm hơn biểu thị các vùng đóng góp nhiều hơn vào lớp được dự đoán.")
        original, heatmap = st.columns(2)
        original.image(image, caption="Ảnh gốc", width="stretch", alt="Ảnh đầu vào")
        heatmap.image(analysis.overlay, caption="Bản đồ Grad-CAM", width="stretch", alt="Ảnh phủ Grad-CAM")
    else:
        if show_cam and analysis.cam_error is not None:
            st.warning(f"Không tạo được bản đồ Grad-CAM. {analysis.cam_error}")
        st.image(image, caption="Ảnh đã phân tích", width=460, alt="Ảnh đã phân tích")


def render_header(demo_files: dict[str, bytes]) -> None:
    st.html(ASSET_DIR / "theme.css")
    with st.container(key="hero"):
        summary, artwork = st.columns([1.65, 1], vertical_alignment="center", gap="medium")
        with summary:
            st.title("Ảnh thật hay ảnh giả?", anchor=False)
            st.markdown("Xem dự đoán của mô hình và vùng ảnh ảnh hưởng đến kết quả qua Grad‑CAM.")
            if demo_files:
                with st.popover("Tải ảnh mẫu", key="demo_downloads", icon=":material/download:"):
                    for filename, data in demo_files.items():
                        sample = DEMO_SAMPLES[filename]
                        st.download_button(
                            f"{DISPLAY_LABELS[sample.label]} · {sample.name}", data,
                            file_name=filename, mime="image/jpeg", key=f"download_{filename}",
                            icon=":material/download:", on_click="ignore", width="stretch",
                        )
        with artwork, st.container(key="hero_art", gap=None):
            sample_path = DEMO_DIR / FEATURED_SAMPLE
            if sample_path.is_file():
                st.image(sample_path, width="stretch", alt="Chân dung tổng hợp GAN trong bộ ảnh mẫu")


def main() -> None:
    st.set_page_config(page_title="Nhận diện ảnh thật và ảnh giả", layout="wide")
    st.html(ASSET_DIR / "upload_vi.html", unsafe_allow_javascript=True)
    demo_files = demo_image_files()
    render_header(demo_files)
    controls, workspace = st.columns([0.95, 1.55], gap="medium")
    with controls, st.container(key="controls", border=True):
        st.subheader("Thiết lập", anchor=False)
        model_key = st.selectbox(
            "Mô hình", list(MODEL_SPECS), index=list(MODEL_SPECS).index(DEFAULT_MODEL),
            format_func=lambda key: MODEL_SPECS[key].name, key="model", on_change=clear_analysis,
        )
        upload = st.file_uploader(
            "Kéo thả ảnh hoặc chọn tệp", type=IMAGE_EXTENSIONS, max_upload_size=MAX_IMAGE_MB,
            key="upload", on_change=clear_analysis,
            help="Với ảnh động hoặc ảnh nhiều trang, ứng dụng phân tích khung hình hoặc trang đầu tiên.",
        )
        st.caption(f"Tối đa {MAX_IMAGE_MB} MB và {PIXEL_LIMIT} pixel")
        show_cam = st.toggle("Hiện bản đồ Grad-CAM", key="show_cam")

        device = "cpu"
        if getenv("FACE_APP_DEVICE", "cpu").strip().lower() == "cuda":
            if torch.cuda.is_available():
                device = "cuda:0"
            else:
                st.warning("CUDA không khả dụng. Ứng dụng đang dùng CPU.")

        statuses = {key: checkpoint_status(key) for key in MODEL_SPECS}
        revision, selected_error = statuses[model_key]
        for key, (_, error) in statuses.items():
            if error:
                show_status = st.error if key == model_key else st.warning
                show_status(f"{MODEL_SPECS[key].name} — {error}")
        if any(error and error.startswith("Thiếu tệp ") for _, error in statuses.values()):
            try:
                filenames = sorted(path.name for path in CHECKPOINT_DIR.iterdir() if path.is_file())
            except OSError:
                filenames = []
            st.caption("Tệp trong checkpoints/ · Dùng tên tệp được ghi ở trên")
            st.code("\n".join(filenames) if filenames else "Không tìm thấy tệp.", language=None)

        image = None
        sample = None
        read_ms = 0.0
        if upload is not None:
            start = perf_counter()
            try:
                if upload.size > MAX_IMAGE_BYTES:
                    raise ImageInputError(f"Dung lượng ảnh tối đa là {MAX_IMAGE_MB} MB.")
                data = upload.getvalue()
                image = decode_image(data)
                read_ms = (perf_counter() - start) * 1000
                sample = next(
                    (DEMO_SAMPLES[filename] for filename, original in demo_files.items() if data == original),
                    None,
                )
            except ImageInputError as exc:
                st.error(str(exc))
            if sample is not None:
                st.caption(f"Nhãn gốc **{DISPLAY_LABELS[sample.label]}** · [{sample.credit}]({sample.source_url})")
        selection = None
        if revision is not None and selected_error is None:
            selection = (model_key, device, revision)
        clicked = st.button("Phân tích ảnh", type="primary", width="stretch", key="analyze",
                            disabled=image is None or selection is None, icon=":material/center_focus_strong:")

    with workspace, st.container(key="result", border=True):
        analysis = st.session_state.get("analysis")
        if image is None or selection is None or (analysis and analysis.selection != selection):
            clear_analysis()
            analysis = None
        if clicked and image is not None and selection is not None:
            clear_analysis()
            analysis = None
            try:
                with st.spinner("Đang phân tích ảnh…"):
                    analysis = analyze(selection, image, read_ms)
                st.session_state.analysis = analysis
            except (CheckpointError, RuntimeError, ValueError) as exc:
                st.error(f"Không thể phân tích ảnh. {exc}")

        if analysis is not None and image is not None and show_cam:
            if analysis.overlay is None and analysis.cam_error is None:
                with st.spinner("Đang tạo bản đồ Grad-CAM…"):
                    add_gradcam(analysis, image)

        if analysis is None:
            st.subheader("Ảnh xem trước", anchor=False)
            if image is None:
                st.html(
                    '<div class="preview-placeholder"><span class="preview-focus" aria-hidden="true"></span>'
                    '<p>Kéo thả ảnh hoặc chọn tệp để xem trước.</p></div>'
                )
            else:
                st.image(image, caption=f"{image.width} × {image.height} px", width=460, alt="Ảnh xem trước")

        if analysis is not None and image is not None:
            render_result(analysis, image, show_cam, sample)


if __name__ == "__main__":
    main()
