import csv
import os
from datetime import datetime

LOG_DIR = 'logs'
LOG_FILE = os.path.join(LOG_DIR, 'predictions.csv')
_FIELDS = ['timestamp', 'input_text', 'predicted_label', 'probability']


def _init():
    os.makedirs(LOG_DIR, exist_ok=True)
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=_FIELDS).writeheader()


def log_prediction(text, label, probability):
    _init()
    with open(LOG_FILE, 'a', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=_FIELDS).writerow({
            'timestamp': datetime.now().isoformat(),
            'input_text': text[:200],
            'predicted_label': label,
            'probability': f'{probability:.4f}'
        })


def get_logs(limit=None):
    _init()
    with open(LOG_FILE, 'r', encoding='utf-8') as f:
        logs = list(csv.DictReader(f))
    return logs if limit is None else logs[-limit:]


def get_stats():
    logs = get_logs()
    if not logs:
        return {'total': 0, 'spam': 0, 'ham': 0}
    labels = [r['predicted_label'] for r in logs]
    return {'total': len(logs), 'spam': labels.count('spam'), 'ham': labels.count('ham')}


def export_csv(path=None):
    path = path or os.path.join(LOG_DIR, 'exported_predictions.csv')
    logs = get_logs()
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS)
        w.writeheader()
        w.writerows(logs)
    return path


def clear_logs():
    _init()
    with open(LOG_FILE, 'w', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=_FIELDS).writeheader()
