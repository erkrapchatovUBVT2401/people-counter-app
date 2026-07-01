from ultralytics import YOLO
import torch

def load_model():
    """Загрузка предобученной модели YOLOv8n с обходом ошибки weights_only"""
    try:
        # Пробуем загрузить стандартным способом
        model = YOLO('yolov8n.pt')
        print("✅ Модель YOLOv8n успешно загружена.")
        return model
    except Exception as e:
        if "weights_only" in str(e):
            print("⚠️ Обнаружена ошибка weights_only, пробуем обходной путь...")
            # Временно отключаем weights_only для загрузки
            import torch.serialization
            torch.serialization.add_safe_globals([torch.nn.Module])
            model = YOLO('yolov8n.pt')
            print("✅ Модель YOLOv8n успешно загружена (обходной путь).")
            return model
        else:
            raise e
