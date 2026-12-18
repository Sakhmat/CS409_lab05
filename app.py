import base64
import io
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
from ultralytics import YOLO

app = FastAPI(title="Mask Wearing Detection API")

# Cho phép giao diện HTML gọi API không bị chặn CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load mô hình YOLOv8 đã huấn luyện
model = YOLO("best.pt")

@app.get("/", response_class=HTMLResponse)
async def serve_home():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/predict")
async def predict_mask(
    file: UploadFile = File(...),
    conf: float = Form(0.45)
):
    # 1. Đọc dữ liệu ảnh từ request
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    image.thumbnail((800, 800))  # Thu nhỏ ảnh nếu quá lớn
    img_np = np.array(image)

    # 2. Chạy suy luận với YOLOv8
    results = model.predict(source=img_np, conf=conf, verbose=False)
    res = results[0]

    # 3. Vẽ bounding box lên ảnh (res.plot() trả về mảng BGR)
    annotated_bgr = res.plot()
    
    # Mã hóa ảnh kết quả sang Base64 để gửi thẳng về HTML hiển thị
    _, buffer = cv2.imencode(".jpg", annotated_bgr)
    img_base64 = base64.b64encode(buffer).decode("utf-8")

    # 4. Thống kê số lượng từng lớp và chi tiết từng đối tượng
    boxes = res.boxes
    with_mask = 0
    without_mask = 0
    detections = []

    for box in boxes:
        cls_id = int(box.cls[0])
        score = float(box.conf[0])
        label = model.names[cls_id]
        if cls_id == 0:
            with_mask += 1
        elif cls_id == 1:
            without_mask += 1
        detections.append({
            "label": label,
            "confidence": round(score * 100, 1)
        })

    return JSONResponse({
        "image": f"data:image/jpeg;base64,{img_base64}",
        "total": len(boxes),
        "with_mask": with_mask,
        "without_mask": without_mask,
        "detections": detections
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=10000)