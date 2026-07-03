import os
os.environ['TORCH_WEIGHTS_ONLY'] = '0'

from ultralytics import YOLO
import torch

# Разрешаем все необходимые глобальные объекты
try:
    torch.serialization.add_safe_globals([
        torch.nn.Module,
        torch.nn.modules.container.Sequential,
        torch.Tensor,
        dict, list, tuple, int, float, str, bool, type(None)
    ])
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.nn.modules import Conv, C2f, SPPF, Detect
    torch.serialization.add_safe_globals([DetectionModel, Conv, C2f, SPPF, Detect])
except Exception as e:
    print(f"⚠️ Ошибка при добавлении safe_globals: {e}")

_model = None

def load_model():
    global _model
    if _model is None:
        print("🔄 Загрузка модели YOLOv8n...")
        _model = YOLO('yolov8n.pt')
        print("✅ Модель YOLOv8n успешно загружена.")
    return _model
