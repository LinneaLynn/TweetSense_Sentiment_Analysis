"""Inference only. No training or fitting in the web application."""
from pathlib import Path
import joblib
import numpy as np
from sklearn.utils.validation import check_is_fitted
from sklearn.svm import LinearSVC

LABELS = {-1: 'Tiêu cực', 0: 'Trung lập', 1: 'Tích cực'}
COLORS = {-1: '#B94250', 0: '#52647E', 1: '#087D65'}
MAX_CHARS = 2000
MAX_ROWS = 5000
MODEL_FILE = Path(__file__).resolve().parent / 'twitter_sentiment_3classes.joblib'


def load_model(path=MODEL_FILE):
    # Only load a trusted, locally exported joblib file.
    model = joblib.load(path)
    check_is_fitted(model)
    if list(model.named_steps) != ['tfidf', 'classifier']:
        raise ValueError('Pipeline không đúng cấu trúc TF-IDF + classifier.')
    if not isinstance(model.named_steps['classifier'], LinearSVC):
        raise ValueError('Classifier không phải LinearSVC.')
    if set(map(int, model.classes_)) != {-1, 0, 1}:
        raise ValueError('Mô hình không có đủ ba nhãn -1, 0, 1.')
    return model


def analyze(model, texts):
    """Return one result per row, including explicit invalid/OOV statuses."""
    rows = []
    valid_indices, valid_texts = [], []
    for i, value in enumerate(texts):
        text = value.strip() if isinstance(value, str) else ''
        row = {'Nhãn': None, 'Cảm xúc': None, 'Trạng thái': 'Hợp lệ', 'scores': None}
        if not text:
            row['Trạng thái'] = 'Thiếu nội dung'
        elif len(text) > MAX_CHARS:
            row['Trạng thái'] = 'Vượt giới hạn ký tự'
        else:
            valid_indices.append(i)
            valid_texts.append(text)
        rows.append(row)
    if valid_texts:
        vectors = model.named_steps['tfidf'].transform(valid_texts)
        known = np.asarray(vectors.getnnz(axis=1)).ravel() > 0
        accepted = [j for j, flag in enumerate(known) if flag]
        for j, flag in enumerate(known):
            if not flag:
                rows[valid_indices[j]]['Trạng thái'] = 'Không có đặc trưng đã học'
        if accepted:
            inputs = [valid_texts[j] for j in accepted]
            labels = model.predict(inputs)
            scores = model.decision_function(inputs)
            for k, j in enumerate(accepted):
                label = int(labels[k])
                rows[valid_indices[j]].update({'Nhãn': label, 'Cảm xúc': LABELS[label],
                    'Trạng thái': 'Đã phân tích', 'scores': {int(c): float(s) for c, s in zip(model.classes_, scores[k])}})
    return rows
