
import os
import time
import cv2
import numpy as np
import torch
import tensorrt as trt
from collections import namedtuple, OrderedDict
from rfdetr.util.coco_classes import COCO_CLASSES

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
    # outputs keys: 'labels' (logits), 'dets' (boxes)
    # Check if keys exist, if not try to guess by shape or name
    if 'labels' in outputs:
        out_logits = outputs['labels']
    else:
        # Fallback: assume the one with 3 dims and last dim > 4 is logits
        for k, v in outputs.items():
            if v.dim() == 3 and v.shape[2] > 4:
                out_logits = v
                break
    
    if 'dets' in outputs:
        out_bbox = outputs['dets']
    else:
        # Fallback: assume the one with 3 dims and last dim == 4 is boxes
        for k, v in outputs.items():
            if v.dim() == 3 and v.shape[2] == 4:
                out_bbox = v
                break

    assert len(out_logits) == len(target_sizes)
    assert target_sizes.shape[1] == 2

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

    # Filter by threshold
    keep = scores[0] > threshold
    return boxes[0][keep], labels[0][keep], scores[0][keep]

def main():
    engine_path = "export_out/rfdetr_large.engine"
    video_path = "project_video.mp4"
    output_path = "project_video_comparison.mp4"
    
    if not os.path.exists(engine_path):
        print(f"Engine not found: {engine_path}")
        return
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        return

    print(f"Loading engine: {engine_path}")
    model = TRTInference(engine_path)
    
    input_name = model.input_names[0]
    input_shape = model.engine.get_tensor_shape(input_name)
    target_size = (input_shape[3], input_shape[2]) # W, H
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Output video will be double width for side-by-side
    out_w = orig_w * 2
    out_h = orig_h
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
    
    print("Starting processing...")
    
    # Warmup
    dummy_input = torch.randn(tuple(input_shape)).cuda()
    for _ in range(10):
        model({input_name: dummy_input})
    torch.cuda.synchronize()

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        start_time = time.time()
        
        input_tensor = preprocess(frame, target_size)
        target_sizes = torch.tensor([[orig_h, orig_w]]).cuda()
        
        with torch.no_grad():
            outputs = model({input_name: input_tensor})
            boxes, labels, scores = post_process(outputs, target_sizes, threshold=0.45)
            
        torch.cuda.synchronize()
        end_time = time.time()
        fps_val = 1.0 / (end_time - start_time)
        
        # Draw detections
        annotated_frame = frame.copy()
        for box, label_idx, score in zip(boxes.cpu().numpy(), labels.cpu().numpy(), scores.cpu().numpy()):
            x1, y1, x2, y2 = box.astype(int)
            class_name = COCO_CLASSES.get(label_idx, f"Class {label_idx}")
            
            # Draw box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label_text = f"{class_name} {score:.2f}"
            (w, h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated_frame, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)
            cv2.putText(annotated_frame, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Draw FPS
        cv2.putText(annotated_frame, f"FPS: {fps_val:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
        # Combine frames
        combined_frame = np.hstack((frame, annotated_frame))
        out.write(combined_frame)
        
        frame_count += 1
        if frame_count % 50 == 0:
            print(f"Processed {frame_count} frames")

    cap.release()
    out.release()
    print(f"Saved comparison video to {output_path}")

if __name__ == "__main__":
    main()
