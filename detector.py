"""
detector.py
-----------
Pembungkus (wrapper) model YOLO berformat ONNX untuk aplikasi perbandingan.

Format output yang didukung (dideteksi otomatis, bisa juga dipilih manual):
  - "v8"  : YOLOv8 / YOLOv9 / YOLO11 / YOLOv12 (ultralytics)
            output (1, 4 + nc, N)  -> [cx, cy, w, h, skor_kelas...], tanpa objectness
  - "v5"  : YOLOv5 / YOLOv7 (export standar, tanpa NMS di dalam model)
            output (1, N, 5 + nc)  -> [cx, cy, w, h, objectness, skor_kelas...]
  - "e2e" : model end-to-end tanpa NMS (YOLOv10, YOLO26)
            output (1, K, 6)       -> [x1, y1, x2, y2, skor, kelas]

Catatan: hanya untuk model DETEKSI (bukan segmentasi/pose/klasifikasi).
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

OUTPUT_FORMATS = ("auto", "v8", "v5", "e2e")


# ---------------------------------------------------------------------------
# Struktur data hasil
# ---------------------------------------------------------------------------
@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 (piksel gambar asli)
    score: float
    class_id: int
    class_name: str


@dataclass
class DetectionResult:
    model_name: str
    detections: list[Detection]
    output_format: str
    input_size: tuple[int, int]  # (tinggi, lebar) input model
    preprocess_ms: float
    inference_ms: float  # rata-rata dari beberapa kali run
    inference_std_ms: float
    postprocess_ms: float
    n_runs: int

    @property
    def total_ms(self) -> float:
        return self.preprocess_ms + self.inference_ms + self.postprocess_ms

    @property
    def fps(self) -> float:
        return 1000.0 / self.total_ms if self.total_ms > 0 else 0.0

    @property
    def mean_confidence(self) -> float:
        if not self.detections:
            return 0.0
        return float(np.mean([d.score for d in self.detections]))


# ---------------------------------------------------------------------------
# Fungsi bantu
# ---------------------------------------------------------------------------
def list_onnx_models(models_dir: str | Path) -> list[Path]:
    """Daftar file .onnx di dalam folder (diurutkan berdasarkan nama)."""
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        return []
    return sorted(models_dir.glob("*.onnx"))


def load_class_names(model_path: str | Path) -> list[str] | None:
    """
    Cari nama kelas dari file teks (satu nama per baris), urutan prioritas:
      1. <nama_model>.txt   (mis. yolov8n.txt di samping yolov8n.onnx)
      2. classes.txt        (di folder yang sama, dipakai semua model)
    Jika tidak ada, kembalikan None (nama kelas akan diambil dari metadata ONNX).
    """
    model_path = Path(model_path)
    for candidate in (model_path.with_suffix(".txt"), model_path.parent / "classes.txt"):
        if candidate.is_file():
            names = [ln.strip() for ln in candidate.read_text(encoding="utf-8").splitlines()]
            names = [n for n in names if n]
            if names:
                return names
    return None


def letterbox(img: np.ndarray, new_shape: tuple[int, int], color=(114, 114, 114)):
    """Resize dengan mempertahankan rasio, lalu beri padding (seperti di YOLO)."""
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_w, new_h = round(w * r), round(h * r)
    dw, dh = (new_shape[1] - new_w) / 2, (new_shape[0] - new_h) / 2
    if (w, h) != (new_w, new_h):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def xywh2xyxy(xywh: np.ndarray) -> np.ndarray:
    out = np.empty_like(xywh)
    out[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
    out[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
    out[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
    out[:, 3] = xywh[:, 1] + xywh[:, 3] / 2
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
    """Non-Maximum Suppression sederhana (numpy). boxes dalam format xyxy."""
    x1, y1, x2, y2 = boxes.T
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thres]
    return np.asarray(keep, dtype=int)


# ---------------------------------------------------------------------------
# Kelas utama
# ---------------------------------------------------------------------------
class YoloOnnx:
    MAX_WH = 7680  # offset koordinat agar NMS dilakukan per kelas
    MAX_NMS = 30000  # batas kandidat sebelum NMS

    def __init__(
        self,
        model_path: str | Path,
        class_names: list[str] | None = None,
        output_format: str = "auto",
        providers: list[str] | None = None,
    ):
        if output_format not in OUTPUT_FORMATS:
            raise ValueError(f"output_format harus salah satu dari {OUTPUT_FORMATS}")
        self.path = Path(model_path)
        self.name = self.path.stem
        self.output_format = output_format

        self.session = ort.InferenceSession(
            str(self.path), providers=providers or ["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if "float16" in inp.type else np.float32
        self.metadata = dict(self.session.get_modelmeta().custom_metadata_map)
        self.input_h, self.input_w = self._input_size(inp.shape)

        self.class_names = class_names or self._names_from_metadata(self.metadata)
        self.nc = len(self.class_names) if self.class_names else None

    # ---- informasi model -------------------------------------------------
    def _input_size(self, shape) -> tuple[int, int]:
        h, w = shape[2], shape[3]
        if isinstance(h, int) and isinstance(w, int):
            return h, w
        # Input dinamis: coba ambil dari metadata ultralytics, default 640
        try:
            imgsz = ast.literal_eval(self.metadata.get("imgsz", "[640, 640]"))
            return int(imgsz[0]), int(imgsz[1])
        except (ValueError, SyntaxError, TypeError, IndexError):
            return 640, 640

    @staticmethod
    def _names_from_metadata(meta: dict) -> list[str] | None:
        raw = meta.get("names")
        if not raw:
            return None
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return None
        if isinstance(parsed, dict):
            return [str(parsed[k]) for k in sorted(parsed)]
        if isinstance(parsed, (list, tuple)):
            return [str(x) for x in parsed]
        return None

    @property
    def file_size_mb(self) -> float:
        return self.path.stat().st_size / 1e6

    def class_name(self, class_id: int) -> str:
        if self.class_names and 0 <= class_id < len(self.class_names):
            return self.class_names[class_id]
        return f"kelas_{class_id}"

    # ---- deteksi format output ------------------------------------------
    def _resolve_format(self, out: np.ndarray) -> str:
        """out: array 2D (batch sudah dibuang)."""
        if self.output_format != "auto":
            return self.output_format
        if str(self.metadata.get("end2end", "")).lower() == "true":
            return "e2e"
        a, b = out.shape
        if b == 6 and self._looks_end2end(out):  # (K, 6): [x1, y1, x2, y2, skor, kelas]
            return "e2e"
        if self.nc is not None:
            if a == 4 + self.nc:
                return "v8"
            if b == 5 + self.nc:
                return "v5"
        return "v8" if a < b else "v5"

    def _looks_end2end(self, out: np.ndarray) -> bool:
        """Bedakan (K, 6) end-to-end dari YOLOv5 satu kelas (N, 6):
        pada end-to-end kolom ke-6 berisi ID kelas (bilangan bulat) dan kotak berformat x1<=x2, y1<=y2."""
        cls_col = out[:, 5]
        is_int = np.all(np.abs(cls_col - np.round(cls_col)) < 1e-3)
        in_range = self.nc is None or cls_col.max() < self.nc
        is_xyxy = np.all(out[:, 2] >= out[:, 0]) and np.all(out[:, 3] >= out[:, 1])
        return bool(is_int and in_range and is_xyxy)

    # ---- pipeline --------------------------------------------------------
    def preprocess(self, image_rgb: np.ndarray):
        img, ratio, pad = letterbox(image_rgb, (self.input_h, self.input_w))
        blob = img.transpose(2, 0, 1)[None].astype(self.input_dtype) / 255.0
        return np.ascontiguousarray(blob, dtype=self.input_dtype), ratio, pad

    def postprocess(self, raw: np.ndarray, ratio, pad, orig_shape, conf_thres, iou_thres, max_det=300):
        out = np.squeeze(raw, axis=0).astype(np.float32)
        fmt = self._resolve_format(out)

        if fmt == "e2e":
            boxes, scores, cls = out[:, :4], out[:, 4], out[:, 5].astype(int)
            mask = scores >= conf_thres
            boxes, scores, cls = boxes[mask], scores[mask], cls[mask]
        else:
            if fmt == "v8":
                pred = out.T  # (N, 4 + nc)
                cls_scores = pred[:, 4 : 4 + self.nc] if self.nc else pred[:, 4:]
                obj = 1.0
            else:  # v5
                pred = out  # (N, 5 + nc)
                cls_scores = pred[:, 5 : 5 + self.nc] if self.nc else pred[:, 5:]
                obj = pred[:, 4]
            cls = cls_scores.argmax(axis=1)
            scores = cls_scores[np.arange(len(cls)), cls] * obj
            mask = scores >= conf_thres
            boxes = xywh2xyxy(pred[mask, :4])
            scores, cls = scores[mask], cls[mask]

            if len(scores) > self.MAX_NMS:
                top = scores.argsort()[::-1][: self.MAX_NMS]
                boxes, scores, cls = boxes[top], scores[top], cls[top]
            if len(scores):
                keep = nms(boxes + (cls[:, None] * self.MAX_WH), scores, iou_thres)
                boxes, scores, cls = boxes[keep], scores[keep], cls[keep]

        # urutkan & batasi jumlah deteksi
        order = scores.argsort()[::-1][:max_det]
        boxes, scores, cls = boxes[order], scores[order], cls[order]

        # kembalikan koordinat ke ukuran gambar asli
        boxes = boxes.copy()
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / ratio
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / ratio
        h, w = orig_shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)

        detections = [
            Detection(
                box=tuple(float(v) for v in b),
                score=float(s),
                class_id=int(c),
                class_name=self.class_name(int(c)),
            )
            for b, s, c in zip(boxes, scores, cls)
        ]
        return detections, fmt

    def predict(
        self,
        image_rgb: np.ndarray,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        n_runs: int = 1,
        warmup: int = 1,
    ) -> DetectionResult:
        """
        Jalankan deteksi pada satu gambar RGB (numpy uint8, HxWx3).
        Waktu inferensi = rata-rata dari `n_runs` kali run, setelah `warmup` run
        yang tidak dihitung (run pertama biasanya lebih lambat).
        """
        t0 = time.perf_counter()
        blob, ratio, pad = self.preprocess(image_rgb)
        t1 = time.perf_counter()

        feed = {self.input_name: blob}
        for _ in range(warmup):
            self.session.run(None, feed)
        times = []
        outputs = None
        for _ in range(max(1, n_runs)):
            s = time.perf_counter()
            outputs = self.session.run(None, feed)
            times.append((time.perf_counter() - s) * 1000)

        t2 = time.perf_counter()
        detections, fmt = self.postprocess(
            outputs[0], ratio, pad, image_rgb.shape, conf_thres, iou_thres
        )
        t3 = time.perf_counter()

        return DetectionResult(
            model_name=self.name,
            detections=detections,
            output_format=fmt,
            input_size=(self.input_h, self.input_w),
            preprocess_ms=(t1 - t0) * 1000,
            inference_ms=float(np.mean(times)),
            inference_std_ms=float(np.std(times)),
            postprocess_ms=(t3 - t2) * 1000,
            n_runs=len(times),
        )


# ---------------------------------------------------------------------------
# Visualisasi
# ---------------------------------------------------------------------------
_PALETTE = [
    (230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
    (70, 200, 200), (240, 50, 230), (170, 110, 40), (128, 0, 0), (0, 128, 128),
    (0, 0, 128), (128, 128, 0), (255, 105, 180), (100, 100, 255), (34, 139, 34),
    (210, 105, 30), (75, 0, 130), (220, 20, 60), (0, 191, 255), (154, 205, 50),
]


def color_for(class_id: int) -> tuple[int, int, int]:
    """Warna tetap per kelas, sama di semua model agar mudah dibandingkan."""
    return _PALETTE[class_id % len(_PALETTE)]


def draw_detections(image_rgb: np.ndarray, detections: list[Detection]) -> np.ndarray:
    img = image_rgb.copy()
    lw = max(round(sum(img.shape[:2]) / 2 * 0.003), 2)
    font_scale = lw / 3
    thickness = max(lw - 1, 1)
    for d in detections:
        color = color_for(d.class_id)
        x1, y1, x2, y2 = (int(round(v)) for v in d.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, lw, cv2.LINE_AA)

        label = f"{d.class_name} {d.score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        outside = y1 - th - 4 >= 0
        y_top = y1 - th - 4 if outside else y1
        x_left = max(min(x1, img.shape[1] - tw - 2), 0)  # geser label agar tidak terpotong di tepi kanan
        cv2.rectangle(img, (x_left, y_top), (x_left + tw + 2, y_top + th + 4), color, -1, cv2.LINE_AA)
        cv2.putText(
            img, label, (x_left + 1, y_top + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (255, 255, 255), thickness, cv2.LINE_AA,
        )
    return img
