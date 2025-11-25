from ultralytics import YOLO

model = YOLO(r"C:\Users\prade\runs\detect\train16\best (1).pt")

model.predict(
    r"C:\Users\prade\Desktop\proj_yolo\test\images\-10-12-2021-184141_jpg.rf.f3b94d15d57bb83783994b7dee771039.jpg",
    save=True
)
