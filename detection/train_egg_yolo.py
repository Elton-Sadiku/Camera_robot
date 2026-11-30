"""Train the egg YOLO on the labelled real frames (detection/label_egg_yolo.py), on the GPU.

Isaac Sim's python has CUDA torch; ultralytics is kept in a separate folder so Isaac Sim stays untouched:
  PYTHONPATH=~/egg_train_pkgs ~/isaacsim/python.sh detection/train_egg_yolo.py
  -> detection/yolo/egg_yolov8s.pt   (use: ros2 launch ros2/egg_yolo.launch.py model_type:=YOLO model:=...)
  real + Isaac Sim, starting from the real model:
  PYTHONPATH=~/egg_train_pkgs ~/isaacsim/python.sh detection/train_egg_yolo.py --data detection/data/egg_real_sim.yaml \
      --base detection/yolo/egg_yolov8s.pt --name egg_real_sim --epochs 40
"""

# ======================== SETTINGS (defaults; the command-line options override them for one run) =======================
BASE_MODEL = "yolov8s.pt"   # start weights, in detection/yolo/ (or a model of ours to continue from)
EPOCHS = 80                 # passes over the training images
BATCH = 16                  # images per step (lower it if the GPU runs out of memory)
IMAGE_SIZE = 640            # the camera image is 640 x 480
PATIENCE = 30               # stop when validation has not improved for this many epochs
# augmentation (few real placements -> vary colour, scale, flips, mosaic, a little rotation)
HSV_H, HSV_S, HSV_V = 0.02, 0.6, 0.5
ROTATION_DEG, SCALE, FLIP_LR, MOSAIC, MIXUP = 10, 0.6, 0.5, 1.0, 0.1
# =========================================================================================================================
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "detection" / "data" / "yolo_egg" / "dataset" / "egg.yaml"))
ap.add_argument("--base", default=str(ROOT / "detection" / "yolo" / BASE_MODEL))
ap.add_argument("--epochs", type=int, default=EPOCHS)
ap.add_argument("--batch", type=int, default=BATCH)
ap.add_argument("--name", default="egg", help="run name; the model is saved as detection/yolo/<name>_yolov8s.pt")
args = ap.parse_args()

model = YOLO(args.base)
res = model.train(data=args.data, epochs=args.epochs, imgsz=IMAGE_SIZE, batch=args.batch, device=0, workers=4,
                  project=str(ROOT / "detection" / "yolo" / "runs"), name=args.name, exist_ok=True,
                  # few placements -> lean on augmentation: colour, scale, flips, mosaic, a little rotation
                  hsv_h=HSV_H, hsv_s=HSV_S, hsv_v=HSV_V, degrees=ROTATION_DEG, scale=SCALE, fliplr=FLIP_LR,
                  mosaic=MOSAIC, mixup=MIXUP, patience=PATIENCE, plots=False, verbose=False)   # plots=True crashed in 8.4.6 (UnboundLocalError)
best = Path(res.save_dir) / "weights" / "best.pt"
out = ROOT / "detection" / "yolo" / f"{args.name}_yolov8s.pt"
shutil.copy2(best, out)
print(f"[train] best model -> {out}")
