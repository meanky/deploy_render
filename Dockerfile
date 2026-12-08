FROM python:3.12-slim

WORKDIR /app

COPY requirements-onnx.txt .
RUN pip install --no-cache-dir -r requirements-onnx.txt

COPY app_onnx.py classes.json model.onnx ./
COPY templates ./templates

EXPOSE 8000
CMD ["python", "app_onnx.py"]
