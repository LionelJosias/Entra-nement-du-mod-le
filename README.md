# Entra-nement-du-mod-le
from ultralytics import YOLO  model = YOLO("yolov8n.pt")  
model.train(     
           data="/kaggle/working/malaria_bbox_yolo_clean/data.yaml",     
           epochs=100,     
           imgsz=800,     
           batch=16,     
           device=0,    
           workers=2,     
           patience=20,     
           project="runs",     
           name="malaria_bbox_yolov8n_aug_img800"
)
