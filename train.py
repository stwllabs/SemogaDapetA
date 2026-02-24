import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import functools

torch.load = functools.partial(torch.load, weights_only=False)

from ultralytics import YOLOv10

def main():
    model = YOLOv10("yolov10n.pt")

    model.train(
        data="datasets/data.yaml", 
        epochs=10,                
        imgsz=640,                 
        batch=8, 
        workers=2,                
        device='cpu',             
        name='eksperimen_coco_1'   
    )

if __name__ == '__main__':
    main()