from ultralytics import YOLO

def run_training():
    model = YOLO("yolov8m.pt")  # LIGHT MODEL for 4GB VRAM

    model.train(
        data="data.yaml",
        epochs=100,
        imgsz=512,
        batch=4,
        device="cpu",
        workers=2,
        amp=False,
        close_mosaic=5
    )

if __name__ == "__main__":
    run_training()
