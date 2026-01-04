import cv2
import numpy as np
import torch
from rfdetr import RFDETRLarge
from ultralytics import YOLO
import supervision as sv
from tqdm import tqdm

def main():
    video_path = "project_video.mp4"
    output_path = "comparison_results/rfdetr_large_vs_yolo11l_video.mp4"
    
    # Initialize models
    print("Loading RF-DETR Large...")
    rfdetr_model = RFDETRLarge()
    # Optimize for inference to speed up (optional but recommended)
    # rfdetr_model.optimize_for_inference(compile=True) 
    
    print("Loading YOLO11 Large...")
    yolo_model = YOLO("yolo11l.pt")

    # Video setup
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Output video (side by side)
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width * 2, height))

    # Annotators
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    print(f"Processing {total_frames} frames...")
    
    for _ in tqdm(range(total_frames)):
        ret, frame = cap.read()
        if not ret:
            break

        # RF-DETR Inference
        # RF-DETR expects RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rfdetr_result = rfdetr_model.predict(frame_rgb)
        
        # YOLO Inference
        # Ultralytics handles BGR images from cv2 directly
        yolo_result = yolo_model(frame, verbose=False)[0]
        yolo_detections = sv.Detections.from_ultralytics(yolo_result)

        # Annotation - RF-DETR
        rfdetr_frame = frame.copy()
        rfdetr_labels = [
            f"{rfdetr_model.class_names[class_id]} {confidence:.2f}"
            for class_id, confidence
            in zip(rfdetr_result.class_id, rfdetr_result.confidence)
        ]
        rfdetr_frame = box_annotator.annotate(scene=rfdetr_frame, detections=rfdetr_result)
        rfdetr_frame = label_annotator.annotate(scene=rfdetr_frame, detections=rfdetr_result, labels=rfdetr_labels)
        
        # Add Title
        cv2.putText(rfdetr_frame, "RF-DETR Large", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

        # Annotation - YOLO
        yolo_frame = frame.copy()
        yolo_labels = [
            f"{yolo_model.names[class_id]} {confidence:.2f}"
            for class_id, confidence
            in zip(yolo_detections.class_id, yolo_detections.confidence)
        ]
        yolo_frame = box_annotator.annotate(scene=yolo_frame, detections=yolo_detections)
        yolo_frame = label_annotator.annotate(scene=yolo_frame, detections=yolo_detections, labels=yolo_labels)
        
        # Add Title
        cv2.putText(yolo_frame, "YOLO11 Large", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

        # Combine
        combined_frame = np.hstack((rfdetr_frame, yolo_frame))
        out.write(combined_frame)

    cap.release()
    out.release()
    print(f"Comparison video saved to {output_path}")

if __name__ == "__main__":
    main()
