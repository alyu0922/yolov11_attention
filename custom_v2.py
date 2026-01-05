from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolo11s.pt')

    results = model.train(
        data='VisDrone.yaml',
        epochs=50,
        imgsz=640,
        batch=32,
        device=0,
        patience=30,
        name='yolov11s_visdrone_baseline_v1',
        cache='disk',
        workers=4,
    )