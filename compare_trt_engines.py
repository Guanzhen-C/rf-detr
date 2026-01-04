import cv2
import numpy as np
import torch
import tensorrt as trt
import time
import os
import gc
import torchvision
from collections import namedtuple, OrderedDict
from ultralytics import YOLO
from rfdetr.util.coco_classes import COCO_CLASSES

# --- RF-DETR Optimizations ---

class TRTInference(object):
    def __init__(self, engine_path, device='cuda:0'):
        self.device = device
        self.engine_path = engine_path
        self.logger = trt.Logger(trt.Logger.INFO)
        trt.init_libnvinfer_plugins(self.logger, '')
        with open(engine_path, 'rb') as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        
        # Pre-allocate output bindings only. Inputs will be dynamic (Zero-Copy).
        self.bindings = OrderedDict()
        self.output_names = []
        self.input_names = []
        
        for i, name in enumerate(self.engine):
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)
                shape = self.engine.get_tensor_shape(name)
                dtype = trt.nptype(self.engine.get_tensor_dtype(name))
                data = torch.from_numpy(np.empty(shape, dtype=dtype)).to(device)
                self.bindings[name] = data

        self.binding_addrs = [0] * self.engine.num_io_tensors

    def __call__(self, inputs):
        # inputs: dict of {name: torch.Tensor}
        # Zero-Copy: Place input pointers directly into the binding list
        for i, name in enumerate(self.engine):
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.binding_addrs[i] = inputs[name].data_ptr()
            else:
                self.binding_addrs[i] = self.bindings[name].data_ptr()
        
        self.context.execute_v2(self.binding_addrs)
        return self.bindings

def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)

# Pre-allocate normalization constants on GPU
MEAN = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 3, 1, 1)

def preprocess_stretch(image, target_shape=(560, 560)):
    """
    Official RF-DETR Preprocessing: Resize (Stretch) to target shape.
    No padding/letterboxing.
    """
    # 1. Resize (Stretch)
    # cv2.resize expects (width, height)
    image = cv2.resize(image, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
    
    # 2. To Tensor & Normalize (GPU optimized)
    tensor = torch.from_numpy(image).to('cuda', non_blocking=True)
    tensor = tensor.permute(2, 0, 1) # [3, H, W]
    
    # BGR -> RGB
    tensor = tensor[[2, 1, 0], :, :]
    
    tensor = tensor.unsqueeze(0).float().div_(255.0)
    tensor.sub_(MEAN).div_(STD)
    
    return tensor

def post_process_official(outputs, orig_h, orig_w, threshold=0.50):
    """
    Official RF-DETR Postprocessing: 
    - No NMS.
    - Simple scaling from normalized coords to original image dimensions.
    """
    if 'labels' in outputs: out_logits = outputs['labels']
    else: out_logits = next(v for k, v in outputs.items() if v.dim() == 3 and v.shape[2] > 4)
    if 'dets' in outputs: out_bbox = outputs['dets']
    else: out_bbox = next(v for k, v in outputs.items() if v.dim() == 3 and v.shape[2] == 4)

    # Slice background (keep this for valid visualization, assuming last class is BG)
    if out_logits.shape[-1] == 91:
         out_logits = out_logits[..., :-1]

    prob = out_logits.sigmoid()
    topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), 300, dim=1)
    scores = topk_values
    topk_boxes = topk_indexes // out_logits.shape[2]
    labels = topk_indexes % out_logits.shape[2]
    
    boxes = box_cxcywh_to_xyxy(out_bbox)
    boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))
    
    # Flatten batch
    boxes = boxes[0]
    scores = scores[0]
    labels = labels[0]

    # Filter by Confidence
    keep = scores > threshold
    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]

    # Scale to original image size directly (Stretch logic)
    # Boxes are normalized [0, 1]
    scale_fct = torch.tensor([orig_w, orig_h, orig_w, orig_h], device='cuda')
    boxes = boxes * scale_fct

    return boxes, labels, scores

# --- Sequential Passes ---

def run_rfdetr_pass(engine_path, video_path, output_path):
    print(f"\n>>> Running RF-DETR Pass (Official Logic): {engine_path}")
    model = TRTInference(engine_path)
    input_name = model.input_names[0]
    input_shape = model.engine.get_tensor_shape(input_name)
    target_size = (input_shape[3], input_shape[2])

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    # Warmup
    dummy = torch.randn(tuple(input_shape)).cuda()
    for _ in range(5): model({input_name: dummy})
    torch.cuda.synchronize()

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret: break

        torch.cuda.synchronize()
        t0 = time.time()

        # 1. Preprocess (Stretch)
        tensor_in = preprocess_stretch(frame, target_size)
        
        # 2. Inference
        outputs = model({input_name: tensor_in})

        # 3. Postprocess (Official, No NMS)
        boxes, labels, scores = post_process_official(outputs, h, w, threshold=0.50)
        
        torch.cuda.synchronize()
        t1 = time.time()
        
        # End-to-End FPS (Pre + Infer + Post)
        fps_val = 1.0 / (t1 - t0 + 1e-6)

        # Draw
        annotated = frame.copy()
        for box, lbl, scr in zip(boxes.cpu().numpy(), labels.cpu().numpy(), scores.cpu().numpy()):
            x1, y1, x2, y2 = box.astype(int)
            label_text = f"{COCO_CLASSES.get(lbl, str(lbl))} {scr:.2f}"
            
            # Draw BBox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw Label Background
            (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw, y1), (0, 255, 0), -1)
            
            # Draw Text
            cv2.putText(annotated, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.putText(annotated, "RF-DETR Large (E2E Stretch)", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
        cv2.putText(annotated, f"E2E FPS: {fps_val:.1f}", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,255), 3)
        
        out.write(annotated)
        frame_idx += 1
        if frame_idx % 20 == 0:
            print(f"RF-DETR Frame {frame_idx} | E2E FPS: {fps_val:.1f}")

    cap.release()
    out.release()
    del model
    torch.cuda.empty_cache()
    gc.collect()

def run_yolo_pass(engine_path, video_path, output_path):
    print(f"\n>>> Running YOLO Pass: {engine_path}")
    model = YOLO(engine_path, task='detect')
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret: break

        # Inference
        results = model(frame, verbose=False, conf=0.50)
        
        # End-to-End FPS = 1000 / (Pre + Inf + Post)
        total_time_ms = results[0].speed['preprocess'] + results[0].speed['inference'] + results[0].speed['postprocess']
        fps_val = 1000.0 / (total_time_ms + 1e-6)

        # Draw
        annotated = results[0].plot()
        cv2.putText(annotated, "YOLO11 Large (TRT FP16)", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
        cv2.putText(annotated, f"E2E FPS: {fps_val:.1f}", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,255), 3)

        out.write(annotated)
        frame_idx += 1
        if frame_idx % 20 == 0:
            print(f"YOLO Frame {frame_idx} | E2E FPS: {fps_val:.1f}")

    cap.release()
    out.release()
    del model
    torch.cuda.empty_cache()
    gc.collect()

def merge_videos(path1, path2, output_path):
    print("\n>>> Merging videos...")
    cap1 = cv2.VideoCapture(path1)
    cap2 = cv2.VideoCapture(path2)
    
    fps = cap1.get(cv2.CAP_PROP_FPS)
    w = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w * 2, h))
    
    cnt = 0
    while True:
        r1, f1 = cap1.read()
        r2, f2 = cap2.read()
        if not r1 or not r2: break
        
        combined = np.hstack((f1, f2))
        out.write(combined)
        cnt += 1
    
    cap1.release()
    cap2.release()
    out.release()
    print(f"Merged {cnt} frames. Saved to {output_path}")

# --- Main ---

def main():
    rfdetr_engine = "export_out/rfdetr_large.engine"
    yolo_engine = "yolo11l.engine"
    video_src = "project_video.mp4"
    final_out = "comparison_results/rfdetr_large_vs_yolo11l_engine_comparison.mp4"
    
    temp_rf = "temp_rf_pass.mp4"
    temp_yolo = "temp_yolo_pass.mp4"

    os.makedirs(os.path.dirname(final_out), exist_ok=True)

    # 1. Run RF-DETR
    run_rfdetr_pass(rfdetr_engine, video_src, temp_rf)
    
    # 2. Run YOLO
    run_yolo_pass(yolo_engine, video_src, temp_yolo)
    
    # 3. Merge
    merge_videos(temp_rf, temp_yolo, final_out)
    
    # Cleanup
    if os.path.exists(temp_rf): os.remove(temp_rf)
    if os.path.exists(temp_yolo): os.remove(temp_yolo)

if __name__ == "__main__":
    main()