import cv2
import os
from ultralytics import YOLO

model = YOLO("model.pt")


os.makedirs("cropped/broadcast", exist_ok=True)
os.makedirs("cropped/tacticam", exist_ok=True)

def detect_and_crop(video_path, save_dir, prefix):
    cap = cv2.VideoCapture(video_path)
    frame_id = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        results = model.predict(frame, imgsz=640, conf=0.3)
        for result in results:
            boxes = result.boxes
            for idx, box in enumerate(boxes):
                cls = int(box.cls[0])
                if cls == 0:  
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                     continue  

                      
                    crop = cv2.resize(crop, (224, 224))


                    filename = f"{prefix}_f{frame_id:04d}_p{idx}.jpg"
                    filepath = os.path.join(save_dir, filename)
                    cv2.imwrite(filepath, crop)

        frame_id += 1
    cap.release()
    print(f" Done cropping: {video_path}")

detect_and_crop("broadcast.mp4", "cropped/broadcast", "b")
detect_and_crop("tacticam.mp4", "cropped/tacticam", "t")
