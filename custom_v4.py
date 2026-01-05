import torch
torch.cuda.empty_cache()

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

from ultralytics import YOLO

import torch
import random
import numpy as np

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(42)

if __name__ == '__main__':
    model = YOLO('yolo11s.pt')
    model = YOLO('custom_yolo11s.yaml')

    results = model.train(
        data='VisDrone.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        patience=30,
        name='yolov11s_visdrone_custom_v1',
        cache='disk',
        amp=True,
        cls=1.0,
        mosaic=0.5,
        mixup=0.3,
        copy_paste=0.1,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0,
        translate=0.2,
        scale=0.9,
        fliplr=0.5,
        close_mosaic=10,
    )