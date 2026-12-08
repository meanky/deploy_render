import json
import os
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image


ROOT = Path(__file__).absolute().parent
LABELS = {"laptop": "Ноутбук", "watch": "Наручные часы"}

session = ort.InferenceSession(
    str(ROOT / "model.onnx"), providers=["CPUExecutionProvider"]
)
input_meta = session.get_inputs()[0]
# Вход CNN: (батч, высота, ширина, каналы RGB).
_, height, width, _ = input_meta.shape
class_names = json.loads((ROOT / "classes.json").read_text(encoding="utf-8"))
app = FastAPI(title="Классификация изображений")


@app.get("/")
def home():
    return FileResponse(ROOT / "templates" / "flowers_index.html", media_type="text/html")


@app.post("/predict")
async def predict(request: Request):
    photo = await request.body()
    try:
        with Image.open(BytesIO(photo)) as image:
            rgb = image.convert("RGB")
            resized = rgb.resize((width, height), Image.Resampling.BILINEAR)
    except Exception as error:
        raise HTTPException(400, "Выберите читаемый JPG или PNG.") from error

    # Пиксели float32 в диапазоне 0..255: деление на 255 делает Rescaling внутри модели.
    pixels = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(pixels, axis=0)
    predictions = session.run(None, {input_meta.name: batch})[0]
    scores = predictions[0]
    predicted_class = int(scores.argmax())
    class_name = class_names[predicted_class]
    return {"class": class_name, "label": LABELS.get(class_name, class_name)}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
