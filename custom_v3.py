from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolo11s.pt')

    results = model.train(
        data='VisDrone.yaml',
        epochs=100,
        imgsz=640,
        batch=32,
        device=0,
        patience=30,
        name='yolov11s_visdrone_baseline_v2',
        cache='disk',
        cls=1.0,
        mosaic=1.0,
        mixup=0.5,
        copy_paste=0.3,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0,
        translate=0.2,
        scale=0.9,
        fliplr=0.5,
    )