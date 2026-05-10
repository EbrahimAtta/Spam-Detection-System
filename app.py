import os
import json
import numpy as np
from scipy import sparse
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from preprocess import clean_text
from models import MODEL_CONFIGS, load_model, load_vectorizer, load_model_by_name
from logger import log_prediction, get_logs, get_stats, export_csv, clear_logs
from evaluation import plot_confusion_matrix, plot_roc_curve, plot_precision_recall_curve, plot_top_keywords

MODEL_PATH = 'artifacts/model.pkl'
VECTORIZER_PATH = 'artifacts/vectorizer.pkl'
MODEL_NAMES = list(MODEL_CONFIGS.keys())

@st.cache_resource
def load_artifacts():
    return load_model(MODEL_PATH), load_vectorizer(VECTORIZER_PATH), {
        name: load_model_by_name(name) for name in MODEL_NAMES
    }


@st.cache_resource
def load_eval_data():
    data = {}
    npz_path = 'artifacts/X_test.npz'
    npy_path = 'artifacts/X_test.npy'
    if os.path.exists(npz_path):
        data['X_test'] = sparse.load_npz(npz_path)
    elif os.path.exists(npy_path):
        data['X_test'] = np.load(npy_path)
    if os.path.exists('artifacts/y_test.npy'):
        data['y_test'] = np.load('artifacts/y_test.npy')
    return data


def predict(text, model, preprocessor):
    vec = preprocessor.transform([text])
    pred = model.predict(vec)[0]
    label = 'spam' if pred == 1 else 'ham'
    try:
        proba = model.predict_proba(vec)[0]
        confidence = float(max(proba))
    except (AttributeError, NotImplementedError):
        decision = model.decision_function(vec)[0]
        prob_spam = 1.0 / (1.0 + np.exp(-decision))
        confidence = prob_spam if pred == 1 else 1.0 - prob_spam
    return label, confidence


def prediction_page(preprocessor, all_models):
    st.header('Classify a Message')

    available = [name for name in MODEL_NAMES if all_models.get(name) is not None]
    selected = st.selectbox(
        'Select Model', available,
        index=available.index('linear_svc') if 'linear_svc' in available else 0
    )
    model = all_models[selected]

    input_text = st.text_area('Enter SMS or Email text:', height=150,
                              placeholder='Type or paste a message here...')

    if st.button('Predict', type='primary'):
        if not input_text.strip():
            st.warning('Please enter text to classify.')
            return

        with st.spinner('Analyzing...'):
            label, confidence = predict(input_text, model, preprocessor)
            log_prediction(input_text, label, confidence)

        col1, col2 = st.columns(2)
        with col1:
            if label == 'spam':
                st.error(f'**Spam**  (using {selected})  (Confidence: {confidence:.2%})')
            else:
                st.success(f'**Ham (Not Spam)**  (using {selected})  (Confidence: {confidence:.2%})')
        with col2:
            st.metric('Confidence Score', f'{confidence:.2%}',
                      delta='High' if confidence > 0.8 else 'Medium')

        with st.expander('Show cleaned text'):
            st.code(clean_text(input_text), language='text')


def analytics_page():
    st.header('Model Evaluation')
    st.markdown('Performance metrics and visualizations from the trained model on held-out test data.')

    eval_data = load_eval_data()
    if eval_data and 'X_test' in eval_data and 'y_test' in eval_data:
        model, preprocessor, _ = load_artifacts()
        X_test = eval_data['X_test']
        y_test = eval_data['y_test']

        col_cm, col_roc = st.columns(2)
        with col_cm:
            st.subheader('Confusion Matrix')
            fig = plot_confusion_matrix(model, X_test, y_test)
            if fig:
                st.pyplot(fig)
                plt.close(fig)
        with col_roc:
            st.subheader('ROC-AUC Curve')
            fig = plot_roc_curve(model, X_test, y_test)
            if fig:
                st.pyplot(fig)
                plt.close(fig)

        col_pr, col_kw = st.columns(2)
        with col_pr:
            st.subheader('Precision-Recall Curve')
            fig = plot_precision_recall_curve(model, X_test, y_test)
            if fig:
                st.pyplot(fig)
                plt.close(fig)
        with col_kw:
            st.subheader('Top Spam Keywords')
            raw_model = None
            for name in MODEL_NAMES:
                m = load_model_by_name(name)
                if m is not None and hasattr(m, 'coef_'):
                    raw_model = m
                    break
            fig = plot_top_keywords(preprocessor, raw_model or model)
            if fig:
                st.pyplot(fig)
                plt.close(fig)

        if os.path.exists('artifacts/results.json'):
            with open('artifacts/results.json') as f:
                results = json.load(f)
            st.subheader('Model Comparison')
            rows = []
            for name, metrics in results.items():
                if 'error' in metrics:
                    continue
                rows.append({
                    'Model': name,
                    'CV F1 (spam)': f"{metrics['cv_f1_spam_mean']:.4f}",
                    'Test F1 (spam)': f"{metrics['test_f1_spam']:.4f}",
                    'Recall (spam)': f"{metrics['recall_spam']:.4f}",
                    'Params': str(metrics['best_params']),
                })
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.warning('No evaluation data found. Run `python train.py` to generate plots.')

    st.divider()
    st.header('Prediction History')
    stats = get_stats()

    col1, col2, col3 = st.columns(3)
    col1.metric('Total Predictions', stats['total'])
    col2.metric('Spam', stats['spam'])
    col3.metric('Ham', stats['ham'])

    if stats['total'] > 0:
        logs = get_logs(limit=50)
        df = pd.DataFrame(logs)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        sizes = [stats['ham'], stats['spam']]
        axes[0].pie(sizes, labels=['Ham', 'Spam'], autopct='%1.1f%%',
                    colors=['#2ecc71', '#e74c3c'], startangle=90)
        axes[0].set_title('Prediction Distribution')

        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            daily = df.groupby(df['timestamp'].dt.date).size()
            axes[1].plot(range(len(daily)), daily.values, marker='o', color='#3498db')
            axes[1].set_xticks(range(len(daily)))
            axes[1].set_xticklabels([str(d) for d in daily.index], rotation=45, ha='right')
            axes[1].set_title('Predictions Over Time')
            axes[1].set_ylabel('Count')

        st.pyplot(fig)
        plt.close(fig)

        st.subheader('Recent Predictions')
        st.dataframe(
            pd.DataFrame(get_logs(limit=20)).iloc[:, :4],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info('No predictions recorded yet. Go to the Prediction page to classify messages.')


def export_page():
    st.header('Export Data')
    stats = get_stats()

    if stats['total'] == 0:
        st.info('No predictions to export. Classify some messages first.')
        return

    st.write(f'**{stats["total"]}** predictions available '
             f'({stats["spam"]} spam, {stats["ham"]} ham)')

    col1, col2 = st.columns(2)

    with col1:
        if st.button('Export Predictions (CSV)', use_container_width=True):
            path = export_csv()
            with open(path, 'rb') as f:
                st.download_button('Download CSV', data=f,
                                   file_name='predictions.csv', mime='text/csv',
                                   use_container_width=True)
            st.success(f'Exported to `{path}`')

    with col2:
        if st.button('Clear All Logs', use_container_width=True):
            clear_logs()
            st.rerun()

    st.divider()
    st.subheader('Evaluation Report')

    if os.path.exists('artifacts/results.json'):
        with open('artifacts/results.json') as f:
            results = json.load(f)

        report_lines = [
            '=' * 60,
            'SPAM DETECTION SYSTEM - EVALUATION REPORT',
            '=' * 60,
            ''
        ]
        for name, metrics in results.items():
            if 'error' in metrics:
                report_lines.append(f'--- {name.upper()} ---')
                report_lines.append(f'  ERROR: {metrics["error"]}\n')
                continue
            report_lines.append(f'--- {name.upper()} ---')
            report_lines.append(f'  Best Params:       {metrics["best_params"]}')
            report_lines.append(f'  CV F1 (spam):      {metrics["cv_f1_spam_mean"]:.4f} (+/- {metrics["cv_f1_spam_std"]:.4f})')
            report_lines.append(f'  Test Accuracy:     {metrics["test_accuracy"]:.4f}')
            report_lines.append(f'  Test Precision:    {metrics["test_precision"]:.4f}')
            report_lines.append(f'  Test Recall:       {metrics["test_recall"]:.4f}')
            report_lines.append(f'  Test F1 (weighted): {metrics["test_f1_weighted"]:.4f}')
            report_lines.append(f'  Test F1 (spam):     {metrics["test_f1_spam"]:.4f}')
            report_lines.append(f'  Test F1 (ham):      {metrics["test_f1_ham"]:.4f}')
            if 'precision_spam' in metrics:
                report_lines.append(f'  Precision (spam):  {metrics["precision_spam"]:.4f}')
                report_lines.append(f'  Precision (ham):   {metrics["precision_ham"]:.4f}')
                report_lines.append(f'  Recall (spam):     {metrics["recall_spam"]:.4f}')
                report_lines.append(f'  Recall (ham):      {metrics["recall_ham"]:.4f}')
            if 'false_negatives' in metrics:
                report_lines.append(f'  FN (spam missed):  {metrics["false_negatives"]}')
                report_lines.append(f'  FP (false alarm):  {metrics["false_positives"]}')
            report_lines.append('')

        report_text = '\n'.join(report_lines)

        st.text_area('Report Preview', report_text, height=300)
        st.download_button('Download Report (.txt)', data=report_text,
                           file_name='evaluation_report.txt', mime='text/plain',
                           use_container_width=True)

        st.image('artifacts/confusion_matrix.png', caption='Confusion Matrix',
                 use_container_width=True)
        st.image('artifacts/top_keywords.png', caption='Top Spam Keywords',
                 use_container_width=True)
    else:
        st.warning('No evaluation results found. Run `python train.py` first.')


def main():
    st.set_page_config(page_title='Spam Detection System',
                       page_icon='', layout='wide')
    st.title('AI-Powered SMS & Email Spam Detection System')

    if not os.path.exists(MODEL_PATH):
        st.error('No trained model found.')
        st.info('Run `python train.py` in your terminal to train the model, '
                'then refresh this page.')
        st.stop()

    model, preprocessor, all_models = load_artifacts()

    st.sidebar.title('Navigation')
    page = st.sidebar.radio('Go to', ['Prediction', 'Analytics', 'Export'])

    if page == 'Prediction':
        prediction_page(preprocessor, all_models)
    elif page == 'Analytics':
        analytics_page()
    elif page == 'Export':
        export_page()


if __name__ == '__main__':
    main()
