import base64
import gc
import io
import os
import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
from ultralytics import YOLO

# 1. Giới hạn PyTorch chỉ dùng 1 luồng CPU để giảm RAM đột biến
torch.set_num_threads(1)

app = FastAPI(title="Mask Wearing Detection API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = YOLO("best.pt")

@app.get("/", response_class=HTMLResponse)
async def serve_home():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/predict")
async def predict_mask(file: UploadFile = File(...), conf: float = Form(0.45)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    # 2. Thu nhỏ ảnh về tối đa 640px trước khi đưa vào model
    image.thumbnail((640, 640))
    img_np = np.array(image)

    # 3. Tắt tính toán gradient và cố định imgsz=640
    with torch.no_grad():
        results = model.predict(source=img_np, conf=conf, imgsz=640, verbose=False)
    res = results[0]

    annotated_bgr = res.plot()
    _, buffer = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    img_base64 = base64.b64encode(buffer).decode("utf-8")

    boxes = res.boxes
    with_mask = sum(1 for box in boxes if int(box.cls[0]) == 0)
    without_mask = sum(1 for box in boxes if int(box.cls[0]) == 1)

    # 4. Giải phóng RAM ngay lập tức
    del image, img_np, results, res, annotated_bgr, buffer
    gc.collect()

    return JSONResponse({
        "image": f"data:image/jpeg;base64,{img_base64}",
        "total": with_mask + without_mask,
        "with_mask": with_mask,
        "without_mask": without_mask
    })

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)