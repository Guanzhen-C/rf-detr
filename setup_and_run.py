import os
import time
import cv2
import numpy as np
import torch
import tensorrt as trt
from collections import namedtuple, OrderedDict
from rfdetr.util.coco_classes import COCO_CLASSES
from ultralytics import YOLO

# ==================== RF-DETR Utils ====================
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
        self.input_names = []
        self.output_names = []
        for name in self.engine:
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            elif self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                self.output_names.append(name)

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
        outputs = {n: self.bindings[n].data for n in self.output_names}
        return outputs

def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w.clamp(min=0.0)), (y_c - 0.5 * h.clamp(min=0.0)),
         (x_c + 0.5 * w.clamp(min=0.0)), (y_c + 0.5 * h.clamp(min=0.0))]
    return torch.stack(b, dim=-1)

def preprocess(frame, target_size=(640, 640)):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    img = img.transpose(2, 0, 1)
    return torch.from_numpy(img).unsqueeze(0).cuda()

def post_process(outputs, target_sizes, threshold=0.5):
    # Based on engine probe: 
    # dets: (1, 200, 4), labels: (1, 200, 91), masks: (1, 200, 108, 108)
    
    out_logits = outputs['labels'] # (1, 200, 91)
    out_bbox = outputs['dets']     # (1, 200, 4)
    out_masks = outputs.get('masks') # (1, 200, 108, 108) or None

    # DETR outputs are often already sigmoid-ed or pre-filtered during export.
    # We check if labels are probabilities or logits.
    # Usually, if it's from export.py, they are logits.
    prob = out_logits.sigmoid()
    
    # Get scores and label indices
    # prob is (1, 200, 91)
    scores, labels = prob.max(-1) # (1, 200)
    
    # Filtering
    keep = scores[0] > threshold
    
    # Boxes
    # If the engine already outputted box_cxcywh, we need to convert.
    # If it's already xyxy, we don't. DETR typically outputs cxcywh [0, 1].
    boxes = box_cxcywh_to_xyxy(out_bbox)
    
    # Scale boxes to target size
    img_h, img_w = target_sizes.unbind(1)
    scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
    boxes = boxes * scale_fct[:, None, :]

    final_boxes = boxes[0][keep]
    final_labels = labels[0][keep]
    final_scores = scores[0][keep]
    final_masks = out_masks[0][keep].sigmoid() if out_masks is not None else None

    return final_boxes, final_labels, final_scores, final_masks

def process_rfdetr_video(engine_path, video_path, output_path):
    print(f"Processing {video_path} with RF-DETR engine {engine_path}")
    model = TRTInference(engine_path)
    input_name = model.input_names[0]
    input_shape = model.engine.get_tensor_shape(input_name)
    target_size = (input_shape[3], input_shape[2]) 
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w = orig_w * 2
    out_h = orig_h
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
    
    dummy_input = torch.randn(tuple(input_shape)).cuda()
    for _ in range(10): model({input_name: dummy_input})
    torch.cuda.synchronize()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        start_time = time.time()
        input_tensor = preprocess(frame, target_size)
        target_sizes = torch.tensor([[orig_h, orig_w]]).cuda()
        
        with torch.no_grad():
            outputs = model({input_name: input_tensor})
            boxes, labels, scores, masks = post_process(outputs, target_sizes, threshold=0.45)
            
        torch.cuda.synchronize()
        fps_val = 1.0 / (time.time() - start_time)
        
        annotated_frame = frame.copy()
        
        # Draw masks first
        if masks is not None:
            masks_np = masks.cpu().numpy()
            for i, mask in enumerate(masks_np):
                # Resize mask to original image size
                # mask is (Mh, Mw), value 0-1
                mask_resized = cv2.resize(mask, (orig_w, orig_h))
                mask_bin = mask_resized > 0.5
                
                # Get color based on label (using simple logic or class logic)
                # Here we just use green with some variation
                color = (0, 255, 0)
                
                # Overlay
                roi = annotated_frame[mask_bin]
                blended = (0.5 * roi + 0.5 * np.array(color)).astype(np.uint8)
                annotated_frame[mask_bin] = blended

        for box, label_idx, score in zip(boxes.cpu().numpy(), labels.cpu().numpy(), scores.cpu().numpy()):
            x1, y1, x2, y2 = box.astype(int)
            class_name = COCO_CLASSES.get(label_idx, f"Class {label_idx}")
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label_text = f"{class_name} {score:.2f}"
            (w, h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated_frame, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)
            cv2.putText(annotated_frame, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        cv2.putText(annotated_frame, f"FPS: {fps_val:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        out.write(np.hstack((frame, annotated_frame)))

    cap.release()
    out.release()
    print(f"Saved {output_path}")

# ==================== YOLO Utils ====================
def export_yolo_if_needed(model_name, output_dir="export_out"):
    possible_paths = [f"{model_name}.engine", f"{output_dir}/{model_name}.engine"]
    for p in possible_paths:
        if os.path.exists(p):
            print(f"YOLO Engine {p} already exists.")
            return p
    
    print(f"Exporting {model_name} on GPU...")
    model = YOLO(f"{model_name}.pt")
    exported_path = model.export(format="engine", half=True, dynamic=False, device=0) 
    return exported_path

def process_yolo_video(engine_path, video_path, output_path):
    print(f"Processing {video_path} with YOLO engine {engine_path} on GPU")
    model = YOLO(engine_path, task='detect' if 'seg' not in engine_path else 'segment')
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (orig_w * 2, orig_h))
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        start_time = time.time()
        # Use device=0 for inference
        results = model(frame, verbose=False, device=0)
        end_time = time.time()
        fps_val = 1.0 / (end_time - start_time)
        
        annotated_frame = results[0].plot()
        cv2.putText(annotated_frame, f"FPS: {fps_val:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        out.write(np.hstack((frame, annotated_frame)))
        
    cap.release()
    out.release()
    print(f"Saved {output_path}")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, help="Specific model to run (e.g., rfdetr_large, yolo11l)")
    args = parser.parse_args()

    os.makedirs("comparison_results", exist_ok=True)
    video_path = "project_video.mp4"
    
    # Map names to actions
    rf_models = {
        "rfdetr_small": "export_out/rfdetr_small.engine",
        "rfdetr_medium": "export_out/rfdetr_medium.engine",
        "rfdetr_base": "export_out/rfdetr_base.engine",
        "rfdetr_large": "export_out/rfdetr_large.engine",
        "rfdetr_seg_preview": "export_out/rfdetr_seg_preview.engine"
    }
    
    yolo_models = ["yolo11l", "yolo11l-seg"]

    models_to_run = []
    if args.model:
        if args.model in rf_models:
            models_to_run.append(("rf", args.model, rf_models[args.model]))
        elif args.model in yolo_models:
            models_to_run.append(("yolo", args.model, None))
        else:
            print(f"Unknown model: {args.model}")
            return
    else:
        for k, v in rf_models.items():
            models_to_run.append(("rf", k, v))
        for k in yolo_models:
            models_to_run.append(("yolo", k, None))

    for m_type, name, path in models_to_run:
        print(f"\n=== Running {name} ===")
        try:
            output_video = f"comparison_results/{name}_video.mp4"
            if m_type == "rf":
                if os.path.exists(path):
                    process_rfdetr_video(path, video_path, output_video)
                else:
                    print(f"Engine {path} not found.")
            elif m_type == "yolo":
                engine_path = export_yolo_if_needed(name)
                process_yolo_video(engine_path, video_path, output_video)
        except Exception as e:
            print(f"Error running {name}: {e}")

if __name__ == "__main__":
    main()
