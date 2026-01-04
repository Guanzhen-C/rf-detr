import cv2
import numpy as np
import torch
import tensorrt as trt
import time
import os
import threading
import queue
import torchvision
from collections import namedtuple, OrderedDict
from rfdetr.util.coco_classes import COCO_CLASSES

# --- 1. TensorRT Backend ---
class TRTInference(object):
    def __init__(self, engine_path, device='cuda:0'):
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

# --- 2. Advanced Pre/Post Processing ---

def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)

def preprocess_letterbox(image, target_shape=(560, 560), color=(127.5, 127.5, 127.5)):
    shape = image.shape[:2] 
    r = min(target_shape[0] / shape[0], target_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = target_shape[1] - new_unpad[0], target_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    
    img = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    img = img.transpose(2, 0, 1)
    
    return torch.from_numpy(img).unsqueeze(0).cuda(), r, (dw, dh)

def post_process_refined(outputs, ratio, padding, threshold=0.5, iou_threshold=0.65):
    # Retrieve outputs
    if 'labels' in outputs: out_logits = outputs['labels']
    else: out_logits = next(v for k, v in outputs.items() if v.dim() == 3 and v.shape[2] > 4)
    
    if 'dets' in outputs: out_bbox = outputs['dets']
    else: out_bbox = next(v for k, v in outputs.items() if v.dim() == 3 and v.shape[2] == 4)

    # 1. Slice background (if 91 classes)
    if out_logits.shape[-1] == 91:
         out_logits = out_logits[..., :-1]

    # 2. Decode
    prob = out_logits.sigmoid()
    # Take more candidates initially for NMS
    topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), 300, dim=1)
    scores = topk_values
    topk_boxes = topk_indexes // out_logits.shape[2]
    labels = topk_indexes % out_logits.shape[2]
    
    boxes = box_cxcywh_to_xyxy(out_bbox)
    boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))
    
    # 3. Restore Coordinates
    boxes = boxes * 560.0 
    dw, dh = padding
    boxes[:, :, [0, 2]] -= dw
    boxes[:, :, [1, 3]] -= dh
    boxes[:, :, :4] /= ratio
    
    # Flatten batch
    boxes = boxes[0]
    scores = scores[0]
    labels = labels[0]

    # 4. Confidence Threshold
    keep_conf = scores > threshold
    boxes = boxes[keep_conf]
    scores = scores[keep_conf]
    labels = labels[keep_conf]

    # 5. NMS (Safety Net for overlapping duplicates)
    if boxes.numel() > 0:
        keep_nms = torchvision.ops.nms(boxes, scores, iou_threshold)
        boxes = boxes[keep_nms]
        scores = scores[keep_nms]
        labels = labels[keep_nms]

    return boxes, labels, scores

# --- 3. Threaded Pipeline ---

class VideoReader(threading.Thread):
    def __init__(self, path, queue):
        super().__init__()
        self.cap = cv2.VideoCapture(path)
        self.queue = queue
        self.stop_event = threading.Event()
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def run(self):
        while not self.stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                break
            try:
                self.queue.put(frame, timeout=1)
            except queue.Full:
                if self.stop_event.is_set(): break
                continue
        self.cap.release()
        self.queue.put(None) # Signal EOF

class VideoWriter(threading.Thread):
    def __init__(self, path, fps, size, queue):
        super().__init__()
        self.out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
        self.queue = queue
        self.stop_event = threading.Event()

    def run(self):
        while not self.stop_event.is_set():
            try:
                frame = self.queue.get(timeout=1)
            except queue.Empty:
                continue
            
            if frame is None: # EOF
                break
            
            self.out.write(frame)
            self.queue.task_done()
        self.out.release()

def main():
    engine_path = "export_out/rfdetr_large.engine"
    video_path = "project_video.mp4"
    output_path = "optimized_result.mp4"
    
    print(f">>> Loading Engine: {engine_path}")
    model = TRTInference(engine_path)
    input_shape = model.engine.get_tensor_shape(model.input_names[0])
    target_size = (input_shape[3], input_shape[2]) 

    # Queues
    frame_queue = queue.Queue(maxsize=4)
    result_queue = queue.Queue(maxsize=4)

    # Threads
    reader = VideoReader(video_path, frame_queue)
    writer = VideoWriter(output_path, reader.fps, (reader.width, reader.height), result_queue)

    print(">>> Starting Async Pipeline...")
    reader.start()
    writer.start()

    frame_idx = 0
    total_infer_time = 0

    try:
        while True:
            frame = frame_queue.get()
            if frame is None:
                result_queue.put(None)
                break
            
            # --- Inference Pipeline ---
            # 1. Preprocess
            tensor_in, ratio, padding = preprocess_letterbox(frame, target_size)
            
            # 2. Infer
            torch.cuda.synchronize()
            t0 = time.time()
            outputs = model({model.input_names[0]: tensor_in})
            torch.cuda.synchronize()
            t1 = time.time()
            total_infer_time += (t1 - t0)
            fps_cur = 1.0 / (t1 - t0 + 1e-6)

            # 3. Postprocess (Refined)
            boxes, labels, scores = post_process_refined(outputs, ratio, padding, threshold=0.50, iou_threshold=0.65)

            # 4. Annotate
            annotated = frame.copy() # Operate on CPU copy
            for box, lbl, scr in zip(boxes.cpu().numpy(), labels.cpu().numpy(), scores.cpu().numpy()):
                x1, y1, x2, y2 = box.astype(int)
                label_text = f"{COCO_CLASSES.get(lbl, str(lbl))} {scr:.2f}"
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.putText(annotated, f"Inf FPS: {fps_cur:.1f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(annotated, "Optimized: Letterbox + NMS", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)

            result_queue.put(annotated)
            frame_idx += 1
            
            if frame_idx % 20 == 0:
                print(f"Processed {frame_idx} frames | Current Inference FPS: {fps_cur:.1f}")

    except KeyboardInterrupt:
        print("Stopping...")
        reader.stop_event.set()
        writer.stop_event.set()

    reader.join()
    writer.join()
    
    avg_fps = frame_idx / total_infer_time if total_infer_time > 0 else 0
    print(f"\nDone! Average Inference FPS: {avg_fps:.2f}")
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    main()
