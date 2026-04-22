from ultralytics import YOLO

model = YOLO('runs/detect/train/weights/best.pt')

# Μετατροπή σε ONNX

model.export(format='onnx', imgsz=960) # η 640