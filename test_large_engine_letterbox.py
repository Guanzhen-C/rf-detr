import cv2
import numpy as np
import torch
import tensorrt as trt
import time
import os
from collections import namedtuple, OrderedDict
from rfdetr.util.coco_classes import COCO_CLASSES

class TRTInference(object):
    def __init__(self, engine_path, device='cuda:0'):
        self.device = device  # <--- Added missing assignment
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
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)

# --- KEY CHANGE: Letterbox Resize ---
def preprocess_letterbox(image, target_shape=(560, 560), color=(127.5, 127.5, 127.5)):
    """
    Resize image with unchanged aspect ratio using padding.
    """
    shape = image.shape[:2]  # current shape [height, width]
    
    # Scale ratio (new / old)
    r = min(target_shape[0] / shape[0], target_shape[1] / shape[1])
    
    # Compute padding
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = target_shape[1] - new_unpad[0], target_shape[0] - new_unpad[1]  # wh padding

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    
    # Add border
    img = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    
    # Standard Normalization
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    img = img.transpose(2, 0, 1)
    
    return torch.from_numpy(img).unsqueeze(0).cuda(), r, (dw, dh)

def post_process_letterbox(outputs, ratio, padding, threshold=0.45):
    # Retrieve outputs
    if 'labels' in outputs: out_logits = outputs['labels']
    else: out_logits = next(v for k, v in outputs.items() if v.dim() == 3 and v.shape[2] > 4)
    
    if 'dets' in outputs: out_bbox = outputs['dets']
    else: out_bbox = next(v for k, v in outputs.items() if v.dim() == 3 and v.shape[2] == 4)

    # Slice background
    if out_logits.shape[-1] == 91:
         out_logits = out_logits[..., :-1]

    # Decode
    prob = out_logits.sigmoid()
    topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), 100, dim=1)
    scores = topk_values
    topk_boxes = topk_indexes // out_logits.shape[2]
    labels = topk_indexes % out_logits.shape[2]
    
    # Boxes are normalized [0, 1] relative to the PADDED 560x560 image
    boxes = box_cxcywh_to_xyxy(out_bbox)
    boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))
    
    # Scale to 560x560 pixels
    boxes = boxes * 560.0 
    
    # Remove Padding (Shift back)
    dw, dh = padding
    boxes[:, :, [0, 2]] -= dw
    boxes[:, :, [1, 3]] -= dh
    
    # Scale back to original image size
    boxes[:, :, :4] /= ratio
    
    keep = scores[0] > threshold
    return boxes[0][keep], labels[0][keep], scores[0][keep]

def main():
    engine_path = "export_out/rfdetr_large.engine"
    video_path = "project_video.mp4"
    output_path = "test_large_engine_letterbox_output.mp4"
    
    print(f"Loading engine: {engine_path}")
    model = TRTInference(engine_path)
    input_shape = model.engine.get_tensor_shape(model.input_names[0]) # (1, 3, 560, 560)
    target_size = (input_shape[3], input_shape[2]) 
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    frame_count = 0
    
    # Warmup
    dummy = torch.randn(tuple(input_shape)).cuda()
    for _ in range(5): model({model.input_names[0]: dummy})
    torch.cuda.synchronize()

    print("Starting processing with Letterbox (Aspect Ratio Preserved)...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # 1. Preprocess with Letterbox
        tensor_in, ratio, padding = preprocess_letterbox(frame, target_size)
        
        # 2. Inference
        start = time.time()
        outputs = model({model.input_names[0]: tensor_in})
        torch.cuda.synchronize()
        end = time.time()
        fps_val = 1.0 / (end - start + 1e-6)
        
        # 3. Postprocess
        boxes, labels, scores = post_process_letterbox(outputs, ratio, padding, threshold=0.45)
        
        # 4. Draw
        annotated = frame.copy()
        for box, lbl, scr in zip(boxes.cpu().numpy(), labels.cpu().numpy(), scores.cpu().numpy()):
            x1, y1, x2, y2 = box.astype(int)
            label_text = f"{COCO_CLASSES.get(lbl, str(lbl))} {scr:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
        cv2.putText(annotated, f"FPS: {fps_val:.1f} (Letterbox)", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        out.write(annotated)
        
        frame_count += 1
        if frame_count % 50 == 0: print(f"Processed {frame_count} frames...")

    cap.release()
    out.release()
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    main()
