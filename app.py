

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from detector import (
    OUTPUT_FORMATS,
    DetectionResult,
    YoloOnnx,
    draw_detections,
    list_onnx_models,
    load_class_names,
)

BASE_DIR = Path(__file__).resolve().parent
FORMAT_LABELS = {
    "auto": "Otomatis",
    "v8": "YOLOv8 / v9 / 11 / v12",
    "v5": "YOLOv5 / v7",
    "e2e": "End-to-end / NMS di dalam model",
}

st.set_page_config(page_title="Perbandingan Deteksi YOLO", layout="wide")

# Kurangi ruang kosong bawaan Streamlit di atas judul dan di atas sidebar.
st.html(
    """
    <style>
    [data-testid="stMainBlockContainer"] { padding-top: 2rem; }
    [data-testid="stSidebarHeader"] { height: 2rem; margin-bottom: 0; }
    [data-testid="stSidebarUserContent"] h2 { padding-top: 0; }
    </style>
    """
)


# ---------------------------------------------------------------------------
# Fungsi bantu
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model(path: str, mtime: float, output_format: str, provider: str) -> YoloOnnx:
    """Model dimuat sekali lalu disimpan di cache.
    `mtime` ikut jadi kunci cache: jika file .onnx diganti, model dimuat ulang."""
    return YoloOnnx(
        path,
        class_names=load_class_names(path),
        output_format=output_format,
        providers=[provider],
    )


def read_image(uploaded_file) -> np.ndarray:
    img = Image.open(uploaded_file)
    img = ImageOps.exif_transpose(img)  # ikuti orientasi foto dari HP
    return np.array(img.convert("RGB"))


def summary_table(results: list[tuple[DetectionResult, float]]) -> pd.DataFrame:
    rows = []
    for r, size_mb in results:
        rows.append(
            {
                "Model": r.model_name,
                "Format": FORMAT_LABELS.get(r.output_format, r.output_format),
                "Input": f"{r.input_size[1]}×{r.input_size[0]}",
                "Ukuran file (MB)": size_mb,
                "Jumlah deteksi": len(r.detections),
                "Conf rata-rata": r.mean_confidence,
                "Preprocess (ms)": r.preprocess_ms,
                "Inferensi (ms)": r.inference_ms,
                "Std inferensi (ms)": r.inference_std_ms,
                "Postprocess (ms)": r.postprocess_ms,
                "Total (ms)": r.total_ms,
                "FPS": r.fps,
            }
        )
    return pd.DataFrame(rows)


def detail_table(results: list[tuple[DetectionResult, float]]) -> pd.DataFrame:
    rows = []
    for r, _ in results:
        for d in r.detections:
            x1, y1, x2, y2 = d.box
            rows.append(
                {
                    "Model": r.model_name,
                    "Kelas": d.class_name,
                    "Confidence": d.score,
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "x2": round(x2, 1),
                    "y2": round(y2, 1),
                }
            )
    return pd.DataFrame(rows, columns=["Model", "Kelas", "Confidence", "x1", "y1", "x2", "y2"])


# ---------------------------------------------------------------------------
# Sidebar: pengaturan
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings", icon=":material/settings:")

    models_dir_text = st.text_input(
        "Folder model",
        value="models",
        help="Folder berisi file .onnx. Path relatif dihitung dari folder app.py.",
    )
    models_dir = Path(models_dir_text)
    if not models_dir.is_absolute():
        models_dir = BASE_DIR / models_dir

    model_paths = {p.stem: p for p in list_onnx_models(models_dir)}
    if not model_paths:
        st.warning(f"Tidak ada file .onnx di `{models_dir}`.")
        st.stop()

    selected = st.multiselect(
        "Model yang dibandingkan", list(model_paths), default=list(model_paths)
    )
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider(
        "IoU threshold (NMS)", 0.10, 0.95, 0.45, 0.05,
        help="Tidak berpengaruh pada model end-to-end (YOLOv10 / YOLO26) yang tidak memakai NMS.",
    )
    n_runs = st.slider(
        "Pengulangan inferensi", 1, 20, 5,
        help="Waktu inferensi = rata-rata dari sekian kali run, setelah 1 kali warm-up yang tidak dihitung.",
    )
    n_cols = st.slider("Kolom per baris", 1, 4, 3)
    show_original = st.checkbox("Tampilkan gambar asli di grid", value=True)

    with st.expander("Lanjutan"):
        providers = ort.get_available_providers()
        provider = st.selectbox(
            "Execution provider",
            providers,
            index=providers.index("CPUExecutionProvider") if "CPUExecutionProvider" in providers else 0,
            help="Gunakan provider yang sama untuk semua model agar perbandingan waktu adil.",
        )
        st.caption("Format output per model. Biarkan *Otomatis* kecuali hasilnya terlihat salah.")
        formats = {
            name: st.selectbox(name, OUTPUT_FORMATS, format_func=FORMAT_LABELS.get, key=f"fmt_{name}")
            for name in selected
        }

st.title("Komparasi Deteksi Model YOLO")

uploaded = st.file_uploader("Upload gambar", type=["jpg", "jpeg", "png", "bmp", "webp"])
if uploaded is None:
    st.info("Klik tombol upload untuk mengunggah gambar.")
    st.stop()
if not selected:
    st.warning("Pilih minimal satu model di sidebar.")
    st.stop()

image = read_image(uploaded)
image_id = hashlib.md5(uploaded.getvalue()).hexdigest()
settings = {
    "models": tuple(selected),
    "formats": tuple(formats[n] for n in selected),
    "conf": conf,
    "iou": iou,
    "n_runs": n_runs,
    "provider": provider,
}

if st.button("▶ Jalankan deteksi", type="primary"):
    results: list[tuple[DetectionResult, float]] = []
    errors: dict[str, str] = {}
    progress = st.progress(0.0, text="Menyiapkan model...")
    for i, name in enumerate(selected):
        progress.progress(i / len(selected), text=f"Menjalankan {name} ({i + 1}/{len(selected)})...")
        path = model_paths[name]
        try:
            model = load_model(str(path), path.stat().st_mtime, formats[name], provider)
            res = model.predict(image, conf_thres=conf, iou_thres=iou, n_runs=n_runs)
            results.append((res, model.file_size_mb))
        except Exception as exc:  # tampilkan error per model tanpa menghentikan model lain
            errors[name] = f"{type(exc).__name__}: {exc}"
    progress.empty()
    st.session_state["hasil"] = {
        "image_id": image_id,
        "settings": settings,
        "results": results,
        "errors": errors,
    }

state = st.session_state.get("hasil")
if not state or state["image_id"] != image_id:
    st.image(image, caption="Gambar asli", width="stretch")
    st.stop()

if state["settings"] != settings:
    st.warning("Pengaturan berubah sejak deteksi terakhir. Tekan **Jalankan deteksi** lagi untuk memperbarui hasil.")

results: list[tuple[DetectionResult, float]] = state["results"]
for name, msg in state["errors"].items():
    st.error(f"**{name}** gagal dijalankan — {msg}")
if not results:
    st.stop()


# ---- Sorotan -------------------------------------------------------------
def highlight(col, label: str, key, fmt: str, lowest: bool = False, icon: str | None = None):
    """Tampilkan model terbaik untuk satu kriteria; sebutkan jika ada model lain yang seri."""
    values = {r.model_name: key(r) for r, _ in results}
    best_val = min(values.values()) if lowest else max(values.values())
    winners = [n for n, v in values.items() if fmt.format(v) == fmt.format(best_val)]
    note = fmt.format(best_val)
    if len(winners) > 1:
        note += f" · seri dengan {len(winners) - 1} model lain"
    col.metric(
        label, winners[0], note, delta_color="off", delta_arrow="off",
        help=("Model yang seri: " + ", ".join(winners)) if len(winners) > 1 else None,
        icon=icon,
    )


m1, m2, m3 = st.columns(3)
highlight(m1, "Inferensi tercepat", lambda r: r.inference_ms, "{:.1f} ms", lowest=True, icon=":material/speed:")
highlight(m2, "Deteksi terbanyak", lambda r: len(r.detections), "{} objek", icon=":material/center_focus_strong:")
highlight(m3, "Confidence rata-rata tertinggi", lambda r: r.mean_confidence, "{:.2f}", icon=":material/trending_up:")

# ---- Grid gambar hasil -----------------------------------------------------
st.subheader("Hasil deteksi")
cells: list[tuple[str, np.ndarray, str]] = []
if show_original:
    h, w = image.shape[:2]
    cells.append(("Gambar asli", image, f"{w}×{h} piksel"))
for r, _ in results:
    info = (
        f"{len(r.detections)} objek · inferensi {r.inference_ms:.1f} ± {r.inference_std_ms:.1f} ms "
        f"· conf rata-rata {r.mean_confidence:.2f}"
    )
    cells.append((r.model_name, draw_detections(image, r.detections), info))

for start in range(0, len(cells), n_cols):
    cols = st.columns(n_cols)
    for col, (title, img, info) in zip(cols, cells[start : start + n_cols]):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.image(img, width="stretch")
            st.caption(info)

# ---- Tabel ringkasan ------------------------------------------------------
st.subheader("Ringkasan perbandingan")
df_sum = summary_table(results)
st.dataframe(
    df_sum,
    hide_index=True,
    column_config={
        "Ukuran file (MB)": st.column_config.NumberColumn(format="%.1f"),
        "Conf rata-rata": st.column_config.NumberColumn(format="%.3f"),
        "Preprocess (ms)": st.column_config.NumberColumn(format="%.1f"),
        "Inferensi (ms)": st.column_config.NumberColumn(format="%.1f"),
        "Std inferensi (ms)": st.column_config.NumberColumn(format="%.1f"),
        "Postprocess (ms)": st.column_config.NumberColumn(format="%.1f"),
        "Total (ms)": st.column_config.NumberColumn(format="%.1f"),
        "FPS": st.column_config.NumberColumn(format="%.1f"),
    },
)
st.caption(
    "Waktu diukur di perangkat yang menjalankan aplikasi ini, jadi bisa berbeda dari FPS saat "
    "validasi/training (misalnya di GPU). FPS dihitung dari total waktu preprocess + inferensi + postprocess."
)

# ---- Grafik ---------------------------------------------------------------
g1, g2 = st.columns(2)
with g1:
    st.markdown("**Rincian waktu per model (ms)**")
    st.bar_chart(
        df_sum.set_index("Model")[["Preprocess (ms)", "Inferensi (ms)", "Postprocess (ms)"]],
        y_label="ms",
    )

df_det = detail_table(results)
with g2:
    st.markdown("**Jumlah objek per kelas**")
    if df_det.empty:
        st.info("Tidak ada objek terdeteksi oleh model mana pun.")
    else:
        counts = (
            df_det.pivot_table(index="Kelas", columns="Model", values="Confidence", aggfunc="count", fill_value=0)
            .reindex(columns=[r.model_name for r, _ in results], fill_value=0)
        )
        counts.loc["Total"] = counts.sum()
        st.dataframe(counts)
        st.caption("Baris = kelas, kolom = model. Selisih jumlah antarmodel menunjukkan objek yang terlewat atau deteksi berlebih.")

# ---- Detail per model -----------------------------------------------------
st.subheader("Detail deteksi per model")
for r, _ in results:
    with st.expander(f"{r.model_name} — {len(r.detections)} objek"):
        sub = df_det[df_det["Model"] == r.model_name].drop(columns="Model")
        if sub.empty:
            st.write("Tidak ada objek terdeteksi.")
        else:
            st.dataframe(
                sub, hide_index=True,
                column_config={"Confidence": st.column_config.NumberColumn(format="%.3f")},
            )

# ---- Unduh ----------------------------------------------------------------
d1, d2 = st.columns(2)
d1.download_button(
    "Unduh ringkasan (CSV)", df_sum.to_csv(index=False).encode("utf-8"),
    file_name="ringkasan_perbandingan.csv", mime="text/csv", icon=":material/download:"
)
d2.download_button(
    "Unduh detail deteksi (CSV)", df_det.to_csv(index=False).encode("utf-8"),
    file_name="detail_deteksi.csv", mime="text/csv", icon=":material/download:"
)
