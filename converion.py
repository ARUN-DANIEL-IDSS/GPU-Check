# export_engine.py
from ultralytics import YOLO

def export_trt():
    model = YOLO("yolo11n-seg.pt")

    # Export to ONNX with static input size and opset 17
    model.export(
        format="onnx",
        opset=17,          # Best for TensorRT 10.1
        dynamic=False,     # Required for static-shape TRT engine
        imgsz=640          # Must match your trtexec shape
    )
    
if __name__ == "__main__":
    export_trt()
