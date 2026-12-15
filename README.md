# Road sign detection and classification

My final-year project. It finds traffic signs in a live camera feed and names them, out of the 43 classes in the German Traffic Sign Recognition Benchmark.

It works in two stages:

1. **Detection:** YOLOv5 finds where the signs are in each frame. `convert_to_yolo.py` converts GTSRB to YOLO format for training it.
2. **Classification:** each detected sign is cropped, resized to 32×32 and classified by `MambaTransformerClassifier` in `mamba_model.py`.

A note on the name: the classifier started as a Mamba experiment, but the version here has no Mamba (state-space) layer. It is two depthwise-separable convolution blocks followed by one Transformer attention block and a linear layer.

## Files

| File | What it does |
| --- | --- |
| `train.py` | Trains the classifier (15 epochs, batch 64, Adam, lr 0.001, mixed precision) and saves the best model by validation accuracy to `mamba_transformer_best.pth` |
| `dataset_loader.py` | Loads GTSRB from `Train.csv` with an 80/20 train/validation split |
| `real_time_classification(for laptop cam).py` | YOLOv5 plus the classifier on a webcam |
| `real_time_classification(for phone cam).py` | The same, using a phone as the camera |
| `traffic_sign_classifier.py` | PyQt6 desktop app: classifies images, reads the result aloud, and saves a CSV report |
| `detections.csv` | Example log of detections from a real-time run |
| `yolov5-master/` | Ultralytics YOLOv5, included for the detector |

## Dataset

[GTSRB on Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign). Put it in a `dataset/` folder next to the scripts.

## Running it

```bash
python train.py
python traffic_sign_classifier.py
```

The real-time scripts point to the YOLOv5 weights with Windows paths from my machine (`C:\Users\...`). Change those to your own paths first.
