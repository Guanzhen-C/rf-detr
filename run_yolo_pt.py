import cv2
import time
import os
import numpy as np
from ultralytics import YOLO

def process_video_pt(model_name, video_path, output_path):
    print(f"Processing {video_path} with {model_name}.pt (PyTorch)...")
    model = YOLO(f"{model_name}.pt")
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (orig_w * 2, orig_h))
    
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        start_time = time.time()
        # 显式使用 device=0 (GPU)
        results = model(frame, verbose=False, device=0)
        end_time = time.time()
        fps_val = 1.0 / (end_time - start_time)
        
        annotated_frame = results[0].plot()
        cv2.putText(annotated_frame, f"FPS: {fps_val:.1f} (PyTorch)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        out.write(np.hstack((frame, annotated_frame)))
        
        frame_count += 1
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames...")
            
    cap.release()
    out.release()
    print(f"Saved {output_path}")

if __name__ == "__main__":
    os.makedirs("comparison_results", exist_ok=True)
    process_video_pt("yolo11l", "project_video.mp4", "comparison_results/yolo11l_pt_video.mp4")
    process_video_pt("yolo11l-seg", "project_video.mp4", "comparison_results/yolo11l-seg_pt_video.mp4")
