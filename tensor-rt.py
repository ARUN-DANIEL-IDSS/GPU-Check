import asyncio
import base64
import json
from typing import Tuple, List

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit


# ============================================================
# FASTAPI APP
# ============================================================
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# LOAD TENSORRT ENGINE
# ============================================================
ENGINE_PATH = "yolo11n-seg.engine"
print("🔄 Loading TensorRT Engine:", ENGINE_PATH)

logger = trt.Logger(trt.Logger.INFO)
with open(ENGINE_PATH, "rb") as f, trt.Runtime(logger) as runtime:
    engine = runtime.deserialize_cuda_engine(f.read())

if engine is None:
    raise RuntimeError("❌ Failed to load TensorRT engine")

context = engine.create_execution_context()
print("✅ TensorRT Engine Loaded")

# Tensor names
INPUT_NAME = "images"
DET_NAME = "output0"
PROTO_NAME = "output1"

input_shape = engine.get_tensor_shape(INPUT_NAME)
det_shape = engine.get_tensor_shape(DET_NAME)
proto_shape = engine.get_tensor_shape(PROTO_NAME)

INPUT_H = input_shape[-2]
INPUT_W = input_shape[-1]

print(f"📐 Input: {INPUT_W}x{INPUT_H}")

def vol(shape): return int(np.prod([max(1, d) for d in shape]))

d_inputs = cuda.mem_alloc(vol(input_shape) * 4)
d_det = cuda.mem_alloc(vol(det_shape) * 4)
d_proto = cuda.mem_alloc(vol(proto_shape) * 4)

stream = cuda.Stream()


# ============================================================
# COCO CLASSES
# ============================================================
CLASS_NAMES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird",
    "cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe",
    "backpack","umbrella","handbag","tie","suitcase","frisbee","skis",
    "snowboard","sports ball","kite","baseball bat","baseball glove",
    "skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork",
    "knife","spoon","bowl","banana","apple","sandwich","orange","broccoli",
    "carrot","hot dog","pizza","donut","cake","chair","couch","potted plant",
    "bed","dining table","toilet","tv","laptop","mouse","remote","keyboard",
    "cell phone","microwave","oven","toaster","sink","refrigerator","book",
    "clock","vase","scissors","teddy bear","hair drier","toothbrush"
]


# ============================================================
# PREPROCESS (FIXED — RETURNS CONTIGUOUS ARRAY)
# ============================================================
def preprocess(frame: np.ndarray):
    img = cv2.resize(frame, (INPUT_W, INPUT_H))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))       # (3,H,W)
    img = np.expand_dims(img, 0)             # (1,3,H,W)
    return np.ascontiguousarray(img, dtype=np.float32)   # 🔥 REQUIRED


# ============================================================
# TRT INFERENCE
# ============================================================
def trt_forward(blob: np.ndarray):

    # 🔥 FIX — ensure blob is contiguous before memcpy
    blob = np.ascontiguousarray(blob, dtype=np.float32)

    if -1 in engine.get_tensor_shape(INPUT_NAME):
        context.set_input_shape(INPUT_NAME, blob.shape)

    cuda.memcpy_htod_async(d_inputs, blob, stream)

    context.set_tensor_address(INPUT_NAME, int(d_inputs))
    context.set_tensor_address(DET_NAME, int(d_det))
    context.set_tensor_address(PROTO_NAME, int(d_proto))

    context.execute_async_v3(stream.handle)

    det = np.empty(context.get_tensor_shape(DET_NAME), dtype=np.float32)
    proto = np.empty(context.get_tensor_shape(PROTO_NAME), dtype=np.float32)

    cuda.memcpy_dtoh_async(det, d_det, stream)
    cuda.memcpy_dtoh_async(proto, d_proto, stream)
    stream.synchronize()

    return det, proto


# ============================================================
# HELPERS
# ============================================================
def sigmoid(x): return 1 / (1 + np.exp(-x))


# ============================================================
# DECODE BOXES
# ============================================================
def decode_boxes(det, W, H):
    det = det.squeeze(0)
    if det.shape[0] == 116:
        det = det.T

    boxes = []

    for row in det:
        x, y, w, h = row[:4]
        cls_scores = row[4:84]
        mask_coeff = row[84:116]

        cls_id = int(np.argmax(cls_scores))
        conf = float(cls_scores[cls_id])
        if conf < 0.5:
            continue

        x1 = int((x - w/2) * W / INPUT_W)
        y1 = int((y - h/2) * H / INPUT_H)
        x2 = int((x + w/2) * W / INPUT_W)
        y2 = int((y + h/2) * H / INPUT_H)

        boxes.append({
            "x1": x1, "y1": y1,
            "x2": x2, "y2": y2,
            "cls": cls_id,
            "conf": conf,
            "mask_coeff": mask_coeff
        })

    return boxes


# ============================================================
# DECODE MASKS
# ============================================================
def decode_masks(proto, boxes, W, H):
    proto = proto.squeeze(0)

    if proto.shape[0] != 32:
        proto = np.transpose(proto, (2, 0, 1))

    polys = []

    for b in boxes:
        coeff = b["mask_coeff"].reshape(32, 1, 1)
        mask = (proto * coeff).sum(0)
        mask = sigmoid(mask)
        mask = cv2.resize(mask, (W, H))

        binary = (mask > 0.5).astype(np.uint8)
        cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not cnts:
            continue

        largest = max(cnts, key=cv2.contourArea)
        poly = [[int(x), int(y)] for [x, y] in largest.reshape(-1, 2)]

        polys.append((poly, b["cls"]))

    return polys


# ============================================================
# PROCESS FRAME
# ============================================================
def process_frame(frame):
    H, W, _ = frame.shape
    blob = preprocess(frame)

    det, proto = trt_forward(blob)

    boxes = decode_boxes(det, W, H)
    masklist = decode_masks(proto, boxes, W, H)

    preds = []

    # Rectangles
    for b in boxes:
        preds.append({
            "confidence": b["conf"],
            "tagId": CLASS_NAMES[b["cls"]],
            "type": "rectanglelabels",
            "originalHeight": H,
            "originalWidth": W,
            "points": json.dumps([b["x1"], b["y1"], b["x2"]-b["x1"], b["y2"]-b["y1"]])
        })

    # Polygons
    for poly, cls_id in masklist:
        preds.append({
            "confidence": None,
            "tagId": CLASS_NAMES[cls_id],
            "type": "polygonlabels",
            "originalHeight": H,
            "originalWidth": W,
            "points": json.dumps(poly)
        })

    return preds


# ============================================================
# GPU WORKER
# ============================================================
async def gpu_worker(queue: asyncio.Queue):
    print("🚀 TensorRT GPU Worker Ready")

    while True:
        ws, frame = await queue.get()

        preds = process_frame(frame)

        _, jpg = cv2.imencode(".jpg", frame)
        b64 = "data:image/jpeg;base64," + base64.b64encode(jpg).decode()

        await ws.send_text(json.dumps({
            "frame": b64,
            "predictions": preds
        }))


# ============================================================
# WEBSOCKET ENDPOINT
# ============================================================
@app.on_event("startup")
async def startup():
    app.state.queue = asyncio.Queue()
    asyncio.create_task(gpu_worker(app.state.queue))


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    print("🟢 Client Connected")

    while True:
        try:
            msg = await ws.receive_text()
            data = json.loads(msg)

            raw = base64.b64decode(data["frame"].split(",")[1])
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

            await app.state.queue.put((ws, frame))

        except Exception as e:
            print("🔴 Client disconnected", e)
            await ws.close()
            break


# ============================================================
# RUN SERVER
# ============================================================
if __name__ == "__main__":
    uvicorn.run("tensor-rt:app", host="0.0.0.0", port=5000, reload=False)
