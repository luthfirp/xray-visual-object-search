"""Offline SPXray evaluation dashboard. Place in app/views/."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config import EVALUATION_DIR, MODEL_PATH

ROOT = Path(EVALUATION_DIR)


def read_csv(name):
    path = ROOT / name
    try:
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        return df
    except (OSError, ValueError) as exc:
        st.warning(f"Cannot read {name}: {exc}")
        return None


def read_info():
    try:
        return json.loads((ROOT / 'model_info.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        st.warning(f"Cannot read model_info.json: {exc}")
        return {}


def pct(value):
    return '--' if value is None or pd.isna(value) else f'{value:.2%}'


def metric_row(values):
    for col, (label, value) in zip(st.columns(len(values)), values.items()):
        col.metric(label, value)


def image_asset(folder, filename, caption=None):
    path = ROOT / folder / filename
    if path.is_file():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f'Asset unavailable: {folder}/{filename}')


def show_table(df, percentages):
    display = df.copy()
    for name in percentages:
        if name in display:
            display[name] = display[name].map(pct)
    st.dataframe(display, hide_index=True, use_container_width=True)


def bar_metrics(df, columns, key):
    labels = {'precision': 'Precision', 'recall': 'Recall', 'f1': 'F1-score',
              'map50': 'AP@50', 'map50_95': 'AP@50-95',
              'ultralytics_precision': 'Ultralytics precision',
              'ultralytics_recall': 'Ultralytics recall'}
    data = df.melt(id_vars='class', value_vars=columns,
                   var_name='Metric', value_name='Score')
    data['Metric'] = data['Metric'].map(labels)
    fig = px.bar(data, x='class', y='Score', color='Metric', barmode='group',
                 category_orders={'class': df['class'].tolist()},
                 color_discrete_sequence=['#38BDF8', '#22C55E', '#F59E0B', '#A78BFA'])
    fig.update_yaxes(range=[0, 1.05], tickformat='.0%')
    fig.update_traces(hovertemplate='%{x}<br>%{y:.2%}<extra>%{fullData.name}</extra>')
    fig.update_layout(xaxis_title=None, legend_title_text=None, height=420)
    st.plotly_chart(fig, use_container_width=True, key=key)


st.title('Model Performance')
st.caption('Saved SPXray evaluation results • YOLO26n • No live model evaluation')
info = read_info()
default = read_csv('class_metrics_default.csv')
operating = read_csv('class_metrics_conf030.csv')
comparison = read_csv('threshold_comparison.csv')
training = read_csv('training/results.csv')

# Compute operating-point metrics from counts, not rounded display values.
if operating is not None:
    tp, fp, fn = (operating[c] for c in ('tp', 'fp', 'fn'))
    operating = operating.assign(
        precision=tp.div((tp + fp).replace(0, float('nan'))),
        recall=tp.div((tp + fn).replace(0, float('nan'))),
        f1=(2 * tp).div((2 * tp + fp + fn).replace(0, float('nan'))))

standard = info.get('test_default', {})
filtered = info.get('test_conf030_ultralytics', {})
overview, evaluation, threshold, training_tab = st.tabs([
    'Overview', 'Evaluation', 'Threshold Analysis', 'Training Analysis'])

with overview:
    st.subheader('Standard test evaluation')
    st.caption('Ultralytics reported metrics at the default evaluation configuration.')
    metric_row({'Precision': pct(standard.get('precision')),
                'Recall': pct(standard.get('recall')),
                'mAP@50': pct(standard.get('map50')),
                'mAP@50-95': pct(standard.get('map50_95'))})
    st.subheader('Application operating point — confidence 0.30')
    st.caption('Macro averages calculated from the test confusion matrix, with equal weight for each class.')
    if operating is not None:
        macro = operating[['precision', 'recall', 'f1']].mean()
        metric_row({'Macro precision': pct(macro['precision']),
                    'Macro recall': pct(macro['recall']),
                    'Macro F1-score': pct(macro['f1'])})
        st.subheader('Per-class performance at confidence 0.30')
        bar_metrics(operating, ['precision', 'recall', 'f1'], 'overview_class')
    st.divider()
    st.subheader('Model specifications')
    metric_row({'Model': info.get('model', '--'), 'Dataset': info.get('dataset', '--'),
                'Classes': info.get('num_classes', '--'),
                'Input size': f"{info.get('image_size', '--')} px"})
    metric_row({'Test images': info.get('test_images', '--'),
                'Test instances': info.get('test_instances', '--'),
                'Confidence': info.get('confidence_threshold', '--'),
                'Weights (MiB)': f'{Path(MODEL_PATH).stat().st_size / 1024**2:.2f}' if Path(MODEL_PATH).is_file() else '--'})
    with st.expander('Additional specifications'):
        st.write('Parameters:', info.get('parameters') if info.get('parameters') is not None else 'Not recorded')
        st.write('GFLOPs:', info.get('gflops') if info.get('gflops') is not None else 'Not recorded')
    st.info('Academic prototype. Detections may contain false positives or miss objects; confidence is not accuracy.')

with evaluation:
    st.subheader('Test evaluation details')
    mode = st.radio('Evaluation configuration', ['Confidence 0.30', 'Default'], horizontal=True, key='eval_mode')
    is_operating = mode == 'Confidence 0.30'
    folder = 'test_conf030' if is_operating else 'test_default'
    if is_operating:
        if operating is not None:
            st.caption('TP, FP, FN and P/R/F1 are derived from the confusion matrix.')
            metric_row({name.upper(): int(operating[name].sum()) for name in ['tp', 'fp', 'fn']})
            show_table(operating[['class','images','instances','tp','fp','fn','precision','recall','f1']], ['precision','recall','f1'])
            with st.expander('Ultralytics metrics at confidence 0.30'):
                metric_row({'Precision': pct(filtered.get('precision')), 'Recall': pct(filtered.get('recall')),
                            'mAP@50': pct(filtered.get('map50')), 'mAP@50-95': pct(filtered.get('map50_95'))})
                show_table(operating[['class','ultralytics_precision','ultralytics_recall','map50','map50_95']], ['ultralytics_precision','ultralytics_recall','map50','map50_95'])
                st.caption('These P/R values are not the same fixed-threshold confusion-matrix metrics. AP here uses confidence-filtered predictions.')
    elif default is not None:
        st.caption('Ultralytics per-class evaluation metrics. Per-class AP values are labeled map50 and map50_95 in the source CSV.')
        bar_metrics(default, ['precision','recall','map50','map50_95'], 'default_class')
        show_table(default, ['precision','recall','map50','map50_95'])
    st.subheader('Confusion matrix')
    matrix = st.radio('Matrix type', ['Normalized','Unnormalized'], horizontal=True, key='matrix_type')
    filename = 'confusion_matrix_normalized.png' if matrix == 'Normalized' else 'confusion_matrix.png'
    image_asset(folder, filename, f'SPXray test set — {mode}')
    st.caption('Rows: predicted classes. Columns: true classes. Background column: unmatched predictions. Background row: unmatched ground-truth objects.')
    with st.expander('Test evaluation curves'):
        curve = st.selectbox('Curve', ['Precision–Recall','F1–Confidence','Precision–Confidence','Recall–Confidence'], key='test_curve')
        image_asset(folder, {'Precision–Recall':'BoxPR_curve.png','F1–Confidence':'BoxF1_curve.png','Precision–Confidence':'BoxP_curve.png','Recall–Confidence':'BoxR_curve.png'}[curve])
        if is_operating:
            st.caption('Curves from confidence-filtered evaluation may be truncated.')

with threshold:
    st.subheader('Confidence threshold trade-off')
    st.caption('Comparison of saved test confusion matrices. Exact default confidence was not recorded.')
    if comparison is not None:
        sums = comparison.drop(columns='class').sum()
        fp0, fp1 = int(sums['background_fp_default']), int(sums['background_fp_conf030'])
        fn0, fn1 = int(sums['background_fn_default']), int(sums['background_fn_conf030'])
        metric_row({'Unmatched predictions — default': f'{fp0:,}',
                    'Unmatched predictions — 0.30': f'{fp1:,}',
                    'Reduction': pct((fp0-fp1)/fp0 if fp0 else None)})
        metric_row({'Unmatched GT — default': fn0, 'Unmatched GT — 0.30': fn1, 'Increase': fn1-fn0})
        kind = st.radio('Error type', ['Background FP','Background FN'], horizontal=True, key='threshold_kind')
        prefix = 'background_fp' if kind == 'Background FP' else 'background_fn'
        cols = [prefix+'_default', prefix+'_conf030']
        data = comparison.melt(id_vars='class', value_vars=cols, var_name='Configuration', value_name='Count')
        data['Configuration'] = data['Configuration'].map({cols[0]:'Default', cols[1]:'Confidence 0.30'})
        log = st.checkbox('Logarithmic scale (zero counts not displayed)', key='threshold_log')
        fig = px.bar(data, x='class', y='Count', color='Configuration', barmode='group', log_y=log,
                     color_discrete_sequence=['#F59E0B','#38BDF8'])
        fig.update_layout(xaxis_title=None, legend_title_text=None, height=420)
        st.plotly_chart(fig, use_container_width=True, key='threshold_chart')
        st.dataframe(comparison, hide_index=True, use_container_width=True)
        st.info('Confidence 0.30 reduces unmatched predictions, but increases missed ground-truth objects. These counts exclude matched predictions assigned to the wrong class.')
    st.caption('This is a retrospective comparison on the test set, not independent validation of an optimized threshold. Confidence filtering does not change model weights.')

with training_tab:
    st.subheader('Training configuration')
    seconds = info.get('training_duration_seconds')
    duration = '--' if seconds is None else f'{int(seconds//3600)}h {int(seconds%3600//60)}m {int(seconds%60)}s'
    metric_row({'Epochs': info.get('epochs_completed','--'), 'Batch size': info.get('batch_size','--'),
                'Duration': duration, 'Optimizer config': info.get('optimizer','--')})
    st.caption('Optimizer auto is a configuration, not confirmation of the optimizer actually selected.')
    st.write(f"Seed: {info.get('seed','--')} · Patience: {info.get('patience','--')} · AMP: {info.get('amp','--')}")
    if training is not None and 'epoch' in training:
        groups = {
            'Training and validation loss': [c for c in training if c.startswith(('train/','val/')) and 'loss' in c],
            'Validation precision and recall': [c for c in training if c.startswith('metrics/') and any(t in c.lower() for t in ('precision','recall'))],
            'Validation mAP': [c for c in training if c.startswith('metrics/') and 'map' in c.lower()]}
        for i, (title, cols) in enumerate(groups.items()):
            if cols:
                st.subheader(title)
                fig = px.line(training, x='epoch', y=cols, labels={'epoch':'Epoch','value':'Loss' if i==0 else 'Score','variable':'Metric'})
                if i != 0:
                    fig.update_yaxes(tickformat='.0%', range=[0,1.02])
                fig.update_layout(legend_title_text=None, height=380)
                st.plotly_chart(fig, use_container_width=True, key=f'train_chart_{i}')
    st.caption('Epoch metrics and training-folder curves refer to validation data, not test data.')
    with st.expander('Original training summary'):
        image_asset('training','results.png')
    with st.expander('Validation curves'):
        curve = st.selectbox('Curve', ['Precision–Recall','F1–Confidence','Precision–Confidence','Recall–Confidence'], key='val_curve')
        image_asset('training', {'Precision–Recall':'BoxPR_curve.png','F1–Confidence':'BoxF1_curve.png','Precision–Confidence':'BoxP_curve.png','Recall–Confidence':'BoxR_curve.png'}[curve])
    with st.expander('Full training arguments'):
        path = ROOT / 'training' / 'args.yaml'
        if path.is_file():
            st.code(path.read_text(encoding='utf-8'), language='yaml')
        else:
            st.info('Training arguments unavailable.')
