import os
from pathlib import Path
from shutil import copy2
import torch

APP_DIR = Path(__file__).resolve().parent

if __name__ == "__main__":
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(APP_DIR / "runs" / "settings"))
    from ultralytics import YOLO

    use_gpu = torch.cuda.is_available()
    device = 0 if use_gpu else "cpu"
    batch_size = 8 if use_gpu else 4

    model = YOLO(APP_DIR / "weights" / "yolo26n.pt")
    model.train(
        data=str(APP_DIR / "dataset" / "data.yaml"),
        imgsz=416,
        batch=batch_size,
        epochs=45,
        device=device,
        workers=0,
        plots=False,
        seed=42,
        degrees=25.0,
        scale=0.5,
        mosaic=0.4,
        hsv_v=0.4,
        project=str(APP_DIR / "runs"),
        name="gradebook",
    )

    best_weights = Path(model.trainer.best)
    best_model = YOLO(best_weights)
    res = best_model.val(
        data=str(APP_DIR / "dataset" / "data.yaml"),
        imgsz=416,
        batch=batch_size,
        device=device,
        workers=0,
        plots=False,
        split="test",
        project=str(APP_DIR / "runs"),
        name="gradebook_test",
    )
    print("mAP50:", round(float(res.box.map50), 3))

    copy2(best_weights, APP_DIR / "weights" / "best.pt")
    onnx_out = Path(best_model.export(format="onnx", imgsz=416, simplify=False))
    copy2(onnx_out, APP_DIR / "weights" / "best.onnx")
