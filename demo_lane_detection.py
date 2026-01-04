import cv2
import torch
import os
import sys
import numpy as np
from pathlib import Path

# Add YOLOP to path
sys.path.append(os.path.abspath("lane_detection/YOLOP"))

def run_yolop(video_path, output_path, weights_path):
    print(f"Loading YOLOP with weights: {weights_path}")
    
    # Import YOLOP modules dynamically
    try:
        from lib.config import cfg
        from lib.models import get_net
        from lib.utils.utils import select_device
        import torchvision.transforms as transforms
        from lib.core.postprocess import morphological_process
    except ImportError as e:
        print(f"Failed to import YOLOP modules: {e}")
        return

    # Config
    device = select_device(None, '0')
    model = get_net(cfg)
    checkpoint = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device).eval()
    
    # Preprocess
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    transform = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # YOLOP requires 640x640 input usually
    img_size = 640
    
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    print("Starting inference...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # Preprocess
        img = cv2.resize(frame, (img_size, img_size))
        img = transform(img).to(device).unsqueeze(0)
        
        # Inference
        with torch.no_grad():
            # det_out, da_seg_out, ll_seg_out
            det_out, da_seg_out, ll_seg_out = model(img)
            
        # Postprocess Lane Lines (ll_seg_out)
        # ll_seg_out shape: (B, 2, H, W)
        ll_predict = ll_seg_out[:, :, :, :]
        ll_seg_mask = torch.nn.functional.interpolate(ll_predict, size=(height, width), mode='bilinear')
        _, ll_seg_mask = torch.max(ll_seg_mask, 1)
        ll_seg_mask = ll_seg_mask.int().squeeze().cpu().numpy()
        
        # Postprocess Drivable Area (da_seg_out)
        da_predict = da_seg_out[:, :, :, :]
        da_seg_mask = torch.nn.functional.interpolate(da_predict, size=(height, width), mode='bilinear')
        _, da_seg_mask = torch.max(da_seg_mask, 1)
        da_seg_mask = da_seg_mask.int().squeeze().cpu().numpy()
        
        # Visualize
        # Lane: Red, Drivable: Green
        color_lane = np.array([0, 0, 255])
        color_area = np.array([0, 255, 0])
        
        res_img = frame.copy()
        
        # Apply masks
        # Drivable Area
        res_img[da_seg_mask == 1] = res_img[da_seg_mask == 1] * 0.7 + color_area * 0.3
        # Lane Lines
        res_img[ll_seg_mask == 1] = res_img[ll_seg_mask == 1] * 0.5 + color_lane * 0.5
        
        out.write(res_img)
        
    cap.release()
    out.release()
    print(f"Saved {output_path}")

def run_fallback_yolo(video_path, output_path):
    print("Running fallback: YOLOv11 Segmentation (General Purpose)...")
    from ultralytics import YOLO
    
    # Download a segmentation model if not exists
    model = YOLO("yolo11n-seg.pt") 
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        results = model(frame, verbose=False)
        annotated_frame = results[0].plot()
        out.write(annotated_frame)
        
    cap.release()
    out.release()
    print(f"Saved {output_path}")

if __name__ == "__main__":
    video_path = "project_video.mp4"
    output_path = "comparison_results/lane_detection_video.mp4"
    
    # Check for YOLOP weights
    weights = "lane_detection/YOLOP/weights/End-to-end.pth"
    if os.path.exists(weights):
        run_yolop(video_path, output_path, weights)
    else:
        print("YOLOP weights not found.")
        print("For best lane detection, please download 'End-to-end.pth' from YOLOP repo.")
        print("Falling back to YOLOv11 Segmentation...")
        run_fallback_yolo(video_path, output_path)
