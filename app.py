import os
os.environ['TORCH_WEIGHTS_ONLY'] = '0'

from flask import Flask, request, render_template, jsonify, url_for, send_file
import cv2
import numpy as np
import os
from datetime import datetime
import json
import time
from model_loader import load_model
import pandas as pd
from io import BytesIO

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/results'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

HISTORY_FILE = 'history.json'
PERSON_CLASS_ID = 0
MODEL_NAME = "YOLOv8n"

def get_history():
    """Читает историю из JSON-файла"""
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_to_history(data):
    """Сохраняет запись в историю"""
    history = get_history()
    history.append(data)
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=4)

@app.route('/')
def index():
    """Главная страница"""
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_image():
    """Обрабатывает загруженное изображение"""
    if 'image' not in request.files:
        return jsonify({'error': 'Файл не найден'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Файл не выбран'}), 400

    try:
        # Засекаем время начала обработки
        start_time = time.time()

        # Читаем изображение
        img_bytes = file.read()
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({'error': 'Не удалось декодировать изображение'}), 400

        # Загружаем модель и обрабатываем
        model = load_model()
        results = model(img)

        # Визуализация результатов
        output_img = results[0].plot()

        # Подсчет людей (класс 0)
        people_count = 0
        if results[0].boxes is not None:
            for box in results[0].boxes:
                if int(box.cls) == PERSON_CLASS_ID:
                    people_count += 1

        # Засекаем время окончания обработки
        end_time = time.time()
        processing_time = round(end_time - start_time, 2)

        # Сохраняем результат
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        filename = f'result_{timestamp}.jpg'
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        cv2.imwrite(filepath, output_img)

        # Сохраняем в историю с дополнительными данными
        history_entry = {
            'timestamp': datetime.now().isoformat(),
            'people_count': people_count,
            'processing_time': processing_time,
            'model': MODEL_NAME,
            'filename': filename,
            'original_filename': file.filename
        }
        save_to_history(history_entry)

        # Формируем URL результата
        result_url = url_for('static', filename=f'results/{filename}')

        return jsonify({
            'success': True,
            'people_count': people_count,
            'processing_time': processing_time,
            'model': MODEL_NAME,
            'result_image_url': result_url,
            'filename': filename
        })

    except Exception as e:
        print(f"Ошибка: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/history', methods=['GET'])
def get_history_api():
    """Возвращает историю обработки"""
    return jsonify(get_history())

@app.route('/export/excel')
def export_excel():
    """Экспортирует историю в Excel-файл"""
    history = get_history()
    
    if not history:
        return jsonify({'error': 'История пуста'}), 400
    
    # Создаем DataFrame
    data = []
    for entry in history:
        data.append({
            'Дата и время': entry.get('timestamp', ''),
            'Исходный файл': entry.get('original_filename', ''),
            'Количество людей': entry.get('people_count', 0),
            'Время обработки (сек)': entry.get('processing_time', 0),
            'Используемая модель': entry.get('model', 'YOLOv8n')
        })
    
    df = pd.DataFrame(data)
    
    # Создаем Excel-файл в памяти
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='История', index=False)
        # Автоматическая ширина колонок
        worksheet = writer.sheets['История']
        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 30)
            worksheet.column_dimensions[column_letter].width = adjusted_width
    
    output.seek(0)
    
    # Отправляем файл
    return send_file(
        output,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        as_attachment=True,
        download_name=f'history_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'
    )

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
