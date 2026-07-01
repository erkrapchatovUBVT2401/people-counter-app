from flask import Flask, request, render_template, jsonify, url_for
import cv2
import numpy as np
import os
from datetime import datetime
import json
from model_loader import load_model

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/results'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

HISTORY_FILE = 'history.json'
PERSON_CLASS_ID = 0

def get_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_to_history(data):
    history = get_history()
    history.append(data)
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=4)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_image():
    if 'image' not in request.files:
        return jsonify({'error': 'Файл не найден'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Файл не выбран'}), 400

    try:
        model = load_model()
        
        img_bytes = file.read()
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({'error': 'Не удалось декодировать изображение'}), 400

        results = model(img)
        output_img = results[0].plot()

        people_count = 0
        if results[0].boxes is not None:
            for box in results[0].boxes:
                if int(box.cls) == PERSON_CLASS_ID:
                    people_count += 1

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        filename = f'result_{timestamp}.jpg'
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        cv2.imwrite(filepath, output_img)

        history_entry = {
            'timestamp': datetime.now().isoformat(),
            'people_count': people_count,
            'filename': filename
        }
        save_to_history(history_entry)

        result_url = url_for('static', filename=f'results/{filename}')
        return jsonify({
            'success': True,
            'people_count': people_count,
            'result_image_url': result_url,
            'filename': filename
        })

    except Exception as e:
        print(f"Ошибка: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/history', methods=['GET'])
def get_history_api():
    return jsonify(get_history())

if __name__ == '__main__':
    # ВАЖНО: debug=False для работы в Docker!
    app.run(debug=False, host='0.0.0.0', port=5000)
