import base64
from io import BytesIO
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps
import uvicorn

APP_DIR = Path(__file__).resolve().parent
ONNX_FILE = APP_DIR / "weights" / "best.onnx"

ort_session = ort.InferenceSession(str(ONNX_FILE), providers=["CPUExecutionProvider"])
in_name = ort_session.get_inputs()[0].name
net_size = int(ort_session.get_inputs()[0].shape[2])

app = FastAPI(title="Поиск зачётной книжки")


def make_input(photo):
    orig_w, orig_h = photo.size
    ratio = min(net_size / orig_w, net_size / orig_h)
    scaled_w = int(round(orig_w * ratio))
    scaled_h = int(round(orig_h * ratio))
    small = photo.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)

    bg = Image.new("RGB", (net_size, net_size), (114, 114, 114))
    shift_x = (net_size - scaled_w) // 2
    shift_y = (net_size - scaled_h) // 2
    bg.paste(small, (shift_x, shift_y))

    data = np.asarray(bg, dtype=np.float32) / 255.0
    data = np.transpose(data, (2, 0, 1))
    return np.expand_dims(data, axis=0), ratio, shift_x, shift_y


def nms(rects, probs, limit=0.45):
    picked = []
    idxs = probs.argsort()[::-1]
    while len(idxs) > 0:
        cur = int(idxs[0])
        picked.append(cur)
        if len(idxs) == 1:
            break
        others = idxs[1:]
        xx1 = np.maximum(rects[cur, 0], rects[others, 0])
        yy1 = np.maximum(rects[cur, 1], rects[others, 1])
        xx2 = np.minimum(rects[cur, 2], rects[others, 2])
        yy2 = np.minimum(rects[cur, 3], rects[others, 3])
        overlap_w = np.maximum(0.0, xx2 - xx1)
        overlap_h = np.maximum(0.0, yy2 - yy1)
        overlap = overlap_w * overlap_h
        area1 = (rects[cur, 2] - rects[cur, 0]) * (rects[cur, 3] - rects[cur, 1])
        area2 = (rects[others, 2] - rects[others, 0]) * (rects[others, 3] - rects[others, 1])
        iou = overlap / (area1 + area2 - overlap + 1e-6)
        idxs = others[iou <= limit]
    return picked


def run_model(photo, threshold):
    tensor, ratio, shift_x, shift_y = make_input(photo)
    raw = ort_session.run(None, {in_name: tensor})[0][0].T

    probs = raw[:, 4:].max(axis=1)
    mask = probs >= threshold
    if not np.any(mask):
        return []

    raw = raw[mask]
    probs = probs[mask]

    mid_x, mid_y, rect_w, rect_h = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
    x1 = (mid_x - rect_w / 2.0 - shift_x) / ratio
    y1 = (mid_y - rect_h / 2.0 - shift_y) / ratio
    x2 = (mid_x + rect_w / 2.0 - shift_x) / ratio
    y2 = (mid_y + rect_h / 2.0 - shift_y) / ratio
    rects = np.stack([x1, y1, x2, y2], axis=1)

    orig_w, orig_h = photo.size
    found = []
    for idx in nms(rects, probs):
        rx1 = max(0, min(orig_w, int(round(float(rects[idx, 0])))))
        ry1 = max(0, min(orig_h, int(round(float(rects[idx, 1])))))
        rx2 = max(0, min(orig_w, int(round(float(rects[idx, 2])))))
        ry2 = max(0, min(orig_h, int(round(float(rects[idx, 3])))))
        if rx2 > rx1 and ry2 > ry1:
            found.append((rx1, ry1, rx2, ry2, round(float(probs[idx]), 3)))
    return found


@app.get("/")
def index():
    return FileResponse(APP_DIR / "templates" / "index.html")


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    confidence: float = Query(0.4, ge=0.05, le=0.95),
):
    content = await file.read()
    try:
        with Image.open(BytesIO(content), formats=("JPEG", "PNG", "WEBP")) as img:
            photo = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        raise HTTPException(400, "Нужно фото в формате JPG, PNG или WEBP")

    found = run_model(photo, confidence)
    out_img = photo.copy()
    draw = ImageDraw.Draw(out_img)
    stroke = max(3, min(out_img.size) // 160)

    for rx1, ry1, rx2, ry2, score in found:
        draw.rectangle([rx1, ry1, rx2, ry2], outline=(200, 30, 30), width=stroke)
        label = f"gradebook {int(score * 100)}%"
        draw.rectangle([rx1, max(0, ry1 - 20), rx1 + 115, ry1], fill=(200, 30, 30))
        draw.text((rx1 + 5, max(0, ry1 - 16)), label, fill=(255, 255, 255))

    out_bytes = BytesIO()
    out_img.save(out_bytes, format="JPEG", quality=88)

    return {
        "found": len(found),
        "scores": [item[4] for item in found],
        "image": base64.b64encode(out_bytes.getvalue()).decode("ascii"),
    }


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(f"Сервер запущен: http://127.0.0.1:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
