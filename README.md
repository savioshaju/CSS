# YOLOv8 PPE Detection - Deployed Model (`best.pt`)

*This model is the `best.pt` checkpoint from the **Fold 4** cross-validation run.*

## 🚀 Model Performance (Fold 4 Validation)

| Metric | Value |
|:---|:---|
| **mAP50-95** | 0.4920 |
| **mAP50** | 0.8100 |
| **Precision** | 0.7540 |
| **Recall** | 0.6480 |

## 🛠️ Training Configuration

| Parameter | Value |
|:---|:---|
| Model Architecture | `YOLOv8n` |
| Base Weights (Transfer) | `.\runs\detect\ppe_augmented_adam\weights\best.pt` |
| Selected Fold | 4 (out of 5) |
| Dataset YAML | `fold4.yaml` |
| Image Size | `640x640` |
| Epochs Trained | `100` |
| Batch Size | `16` |
| Optimizer | `Adam` |
| Learning Rate (lr0) | `0.001` |
| Weight Decay | `0.0005` |
| Warmup Epochs | `3.0` |

### Augmentation Parameters

| Augmentation | Value |
|:---|:---|
| degrees | 10.0 |
| translate | 0.1 |
| scale | 0.5 |
| shear | 2.0 |
| perspective | 0.0005 |
| flipud | 0.0 |
| fliplr | 0.5 |
| mosaic | 1.0 |
| mixup | 0.2 |
| hsv_h | 0.015 |
| hsv_s | 0.7 |
| hsv_v | 0.4 |

## 📦 Deployment Usage

To use this model for inference, load the `best.pt` file:

```python
from ultralytics import YOLO

# Load the exported model
model_path = r'.\yolov8_ppe_detection\models\best_model\best.pt'
model = YOLO(model_path)

# Run prediction on a new image
results = model.predict('path/to/your/image.jpg', show=True, conf=0.5)
```


*Documentation generated automatically on 2025-10-25 18:48:32*