from ultralytics import YOLO
import cv2

# Load a lightweight but accurate YOLOv8 model
model = YOLO('yolov8s.pt')  # yolov8n.pt = fastest, yolov8s.pt = balanced, yolov8m.pt = more accurate

# Path to your image (use raw string or forward slashes)
image_path = "C:/Users/lenovo/OneDrive/Pictures/room.png"
# Read image
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"Image not found at {image_path}")

# --- LIGHT ENHANCEMENT (for slightly blurred or low-contrast images) ---
# Convert to LAB color and apply CLAHE for gentle contrast enhancement
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
l, a, b = cv2.split(lab)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
l_enhanced = clahe.apply(l)
lab = cv2.merge((l_enhanced, a, b))
enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

# Run YOLO detection (faster inference)
results = model.predict(enhanced, imgsz=640, conf=0.5, device='cpu', verbose=False)

# Draw detection results
annotated = results[0].plot()

# Show result live
cv2.imshow("Fast Object Detection", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Print detected classes with confidence
print("\nDetected objects:")
for box in results[0].boxes:
    cls = int(box.cls)
    label = model.names[cls]
    conf = float(box.conf)
    print(f"{label} ({conf:.2f})")
