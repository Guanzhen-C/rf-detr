
import os
import time
import cv2
import numpy as np
import torch
import tensorrt as trt
from collections import namedtuple, OrderedDict

class TRTInference(object):
    def __init__(self, engine_path, device='cuda:0'):
        self.engine_path = engine_path
        self.device = device
        self.logger = trt.Logger(trt.Logger.INFO)
        
        # Initialize plugins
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
            # Create torch tensor for binding
            data = torch.from_numpy(np.empty(shape, dtype=dtype)).to(device)
            bindings[name] = Binding(name, dtype, shape, data, data.data_ptr())
        return bindings

    def __call__(self, blob):
        # blob: dict of {name: torch.Tensor}
        for n in self.input_names:
            if n in blob:
                # Copy data to binding if it's not the same pointer
                if blob[n].data_ptr() != self.bindings[n].ptr:
                    self.bindings[n].data.copy_(blob[n])
        
        self.context.execute_v2(list(self.bindings_addr.values()))
        outputs = {n: self.bindings[n].data for n in self.output_names}
        return outputs

def preprocess(frame, target_size=(640, 640)):
    # Simple square resize and normalization
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img.astype(np.float32) / 255.0
    # Mean and std for ImageNet
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    img = img.transpose(2, 0, 1) # HWC to CHW
    return torch.from_numpy(img).unsqueeze(0).cuda()

def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w.clamp(min=0.0)), (y_c - 0.5 * h.clamp(min=0.0)),
         (x_c + 0.5 * w.clamp(min=0.0)), (y_c + 0.5 * h.clamp(min=0.0))]
    return torch.stack(b, dim=-1)

def post_process(outputs, target_sizes, threshold=0.5):
    # outputs keys: 'labels' (logits), 'dets' (boxes)
    if 'labels' in outputs:
        out_logits = outputs['labels']
    else:
        for k, v in outputs.items():
            if v.dim() == 3 and v.shape[2] > 4:
                out_logits = v
                break
    
    if 'dets' in outputs:
        out_bbox = outputs['dets']
    else:
        for k, v in outputs.items():
            if v.dim() == 3 and v.shape[2] == 4:
                out_bbox = v
                break

    # Slice logic for background class if necessary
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

from rfdetr.util.coco_classes import COCO_CLASSES

def main():
    engine_path = "export_out/rfdetr_large.engine"
    video_path = "project_video.mp4"
    output_path = "test_large_engine_output.mp4"
    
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
    print(f"Engine input shape: {input_shape}")
    target_size = (input_shape[3], input_shape[2]) # W, H
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    frame_count = 0
    total_time = 0
    
    print("Starting video processing...")
    
    dummy_input = torch.randn(tuple(input_shape)).cuda()
    for _ in range(10):
        model({input_name: dummy_input})
    torch.cuda.synchronize()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        input_tensor = preprocess(frame, target_size)
        target_sizes = torch.tensor([[h, w]]).cuda()
        
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        
        with torch.no_grad():
            outputs = model({input_name: input_tensor})
        
        torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        # Post-process for visualization
        boxes, labels, scores = post_process(outputs, target_sizes, threshold=0.45)
        
        total_time += (end_time - start_time)
        fps_val = 1.0 / (end_time - start_time + 1e-6)
        
        # Draw
        annotated = frame.copy()
        for box, lbl, scr in zip(boxes.cpu().numpy(), labels.cpu().numpy(), scores.cpu().numpy()):
            x1, y1, x2, y2 = box.astype(int)
            label_text = f"{COCO_CLASSES.get(lbl, str(lbl))} {scr:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.putText(annotated, f"FPS: {fps_val:.1f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        out.write(annotated)

        frame_count += 1
        
        if frame_count % 50 == 0:
            avg_fps = frame_count / total_time
            print(f"Processed {frame_count} frames, Current Avg FPS: {avg_fps:.2f}")

    cap.release()
    out.release()
    
    if frame_count > 0:
        avg_latency = (total_time / frame_count) * 1000
        avg_fps = frame_count / total_time
        print(f"\nFinal Results:")
        print(f"Total frames: {frame_count}")
        print(f"Average Latency: {avg_latency:.2f} ms")
        print(f"Average FPS: {avg_fps:.2f}")
        print(f"Video saved to {output_path}")
    else:
        print("No frames processed.")

if __name__ == "__main__":
    main()
