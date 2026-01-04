import cv2
import numpy as np
import torch
import tensorrt as trt
import time
import os
import gc
from collections import namedtuple, OrderedDict
from ultralytics import YOLO
from rfdetr.util.coco_classes import COCO_CLASSES

# --- 1. Shared TRT Utility Class (Same as before) ---
class TRTInference(object):
    def __init__(self, engine_path, device='cuda:0'):
        self.engine_path = engine_path
        self.device = device
        self.logger = trt.Logger(trt.Logger.INFO)
        trt.init_libnvinfer_plugins(self.logger, '')
        with open(engine_path, 'rb') as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.bindings = self.get_bindings(self.engine, self.context, self.device)
        self.bindings_addr = OrderedDict((n, v.ptr) for n, v in self.bindings.items())
        self.input_names = [name for name in self.engine if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT]
        self.output_names = [name for name in self.engine if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT]

    def get_bindings(self, engine, context, device):
        Binding = namedtuple('Binding', ('name', 'dtype', 'shape', 'data', 'ptr'))
        bindings = OrderedDict()
        for i, name in enumerate(engine):
            shape = engine.get_tensor_shape(name)
            dtype = trt.nptype(engine.get_tensor_dtype(name))
            data = torch.from_numpy(np.empty(shape, dtype=dtype)).to(device)
            bindings[name] = Binding(name, dtype, shape, data, data.data_ptr())
        return bindings

    def __call__(self, blob):
        for n in self.input_names:
            if n in blob:
                if blob[n].data_ptr() != self.bindings[n].ptr:
                    self.bindings[n].data.copy_(blob[n])
        self.context.execute_v2(list(self.bindings_addr.values()))
        return {n: self.bindings[n].data for n in self.output_names}

def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w.clamp(min=0.0)), (y_c - 0.5 * h.clamp(min=0.0)),
         (x_c + 0.5 * w.clamp(min=0.0)), (y_c + 0.5 * h.clamp(min=0.0))]
    return torch.stack(b, dim=-1)

def preprocess_rfdetr(frame, target_size):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    img = img.transpose(2, 0, 1)
    return torch.from_numpy(img).unsqueeze(0).cuda()

def post_process_rfdetr(outputs, target_sizes, threshold=0.45):
    if 'labels' in outputs: out_logits = outputs['labels']
    else: out_logits = next(v for k, v in outputs.items() if v.dim() == 3 and v.shape[2] > 4)
    
    if 'dets' in outputs: out_bbox = outputs['dets']
    else: out_bbox = next(v for k, v in outputs.items() if v.dim() == 3 and v.shape[2] == 4)

    # Slice off the last class (background/no-object) if it exists (e.g., 91 classes)
    if out_logits.shape[-1] == 91:
        out_logits = out_logits[..., :-1]

    prob = out_logits.sigmoid()
    topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), 100, dim=1)
    scores = topk_values
    topk_boxes = topk_indexes // out_logits.shape[2]
    labels = topk_indexes % out_logits.shape[2]
    
    boxes = box_cxcywh_to_xyxy(out_bbox)
    boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))
    
    img_h, img_w = target_sizes.unbind(1)
    scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
    boxes = boxes * scale_fct[:, None, :]

    keep = scores[0] > threshold
    return boxes[0][keep], labels[0][keep], scores[0][keep]

# --- 2. Process Functions ---

def run_rfdetr(video_path, output_path, engine_path):
    print(f"\n>>> Processing RF-DETR Separate Run: {engine_path}")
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

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret: break

        # Preprocess
        tensor_in = preprocess_rfdetr(frame, target_size)
        target_sizes = torch.tensor([[h, w]]).cuda()
        
        torch.cuda.synchronize()
        start = time.time()
        
        # Infer
        outputs = model({input_name: tensor_in})
        
        torch.cuda.synchronize()
        end = time.time()
        fps_val = 1.0 / (end - start + 1e-6)

        # Postprocess
        boxes, labels, scores = post_process_rfdetr(outputs, target_sizes, threshold=0.5)

        # Draw
        annotated = frame.copy()
        for box, lbl, scr in zip(boxes.cpu().numpy(), labels.cpu().numpy(), scores.cpu().numpy()):
            x1, y1, x2, y2 = box.astype(int)
            label_text = f"{COCO_CLASSES.get(lbl, str(lbl))} {scr:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.putText(annotated, "RF-DETR Large (TRT FP16) - Inference Only", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        cv2.putText(annotated, f"FPS: {fps_val:.1f}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
        
        out.write(annotated)
        frame_count += 1
        if frame_count % 10 == 0:
             print(f"RF-DETR Frame {frame_count} | Inference FPS: {fps_val:.1f}")

    cap.release()
    out.release()
    del model
    torch.cuda.empty_cache()
    gc.collect()

def run_yolo(video_path, output_path, engine_path):
    print(f"\n>>> Processing YOLO Separate Run: {engine_path}")
    model = YOLO(engine_path, task='detect')
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret: break

        # Ultralytics inference
        results = model(frame, verbose=False)
        
        # Extract Inference Speed
        # speed is a dict: {'preprocess': x, 'inference': y, 'postprocess': z} (in ms)
        inference_time_ms = results[0].speed['inference']
        fps_val = 1000.0 / (inference_time_ms + 1e-6)

        # Draw
        annotated = results[0].plot()
        cv2.putText(annotated, "YOLO11 Large (TRT FP16) - Inference Only", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        cv2.putText(annotated, f"FPS: {fps_val:.1f}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

        out.write(annotated)
        frame_count += 1
        if frame_count % 10 == 0:
             print(f"YOLO Frame {frame_count} | Inference FPS: {fps_val:.1f}")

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
    
    # Double width
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w * 2, h))
    
    cnt = 0
    while True:
        r1, f1 = cap1.read()
        r2, f2 = cap2.read()
        
        if not r1 or not r2:
            break
            
        combined = np.hstack((f1, f2))
        out.write(combined)
        cnt += 1
        if cnt % 200 == 0: print(f"Merged {cnt} frames")
        
    cap1.release()
    cap2.release()
    out.release()
    print(f"Final video saved: {output_path}")

# --- 3. Main ---

if __name__ == "__main__":
    video_src = "project_video.mp4"
    rf_out = "temp_rfdetr.mp4"
    yolo_out = "temp_yolo.mp4"
    final_out = "comparison_results/final_comparison_separate_runs.mp4"
    
    rf_engine = "export_out/rfdetr_large.engine"
    yolo_engine = "yolo11l.engine"

    # Step 1: Run RF-DETR
    run_rfdetr(video_src, rf_out, rf_engine)
    
    # Step 2: Run YOLO
    run_yolo(video_src, yolo_out, yolo_engine)
    
    # Step 3: Merge
    merge_videos(rf_out, yolo_out, final_out)
    
    # Cleanup
    if os.path.exists(rf_out): os.remove(rf_out)
    if os.path.exists(yolo_out): os.remove(yolo_out)
