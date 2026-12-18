"""FastAPI backend for DataPilot AI."""
from collections import OrderedDict
import csv
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import sqlite3
from threading import Lock
from typing import Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from datapilot import build_graph, engineer
from history_store import HistoryStore
from pdf_report import generate_pdf
from query_agent import aggregate_chart, build_query_graph

app = FastAPI(title='DataPilot AI API', version='1.0.0')
graph = build_graph()
query_graph = build_query_graph()
history = HistoryStore()
datasets = OrderedDict()
analyses = OrderedDict()
lock = Lock()
MAX_UPLOAD = 10 * 1024 * 1024


def remember(cache, value):
    key = uuid4().hex
    with lock:
        cache[key] = value
        while len(cache) > 12:
            cache.popitem(last=False)
    return key


def retrieve(cache, key):
    with lock:
        value = cache.get(key)
        if value is None:
            raise HTTPException(404, 'This session has expired. Open the dataset again.')
        cache.move_to_end(key)
        return value


def demo_data():
    generator = random.Random(42)
    rows = []
    for index in range(240):
        region = generator.choice(['North', 'South', 'East', 'West'])
        units = generator.randint(1, 30)
        price = generator.choice([19, 29, 49, 79, 99])
        discount = generator.choice([0, .05, .10, .15])
        rows.append({'order_id': index + 1000, 'region': region, 'channel': generator.choice(['Online', 'Store']), 'units': units, 'unit_price': price, 'discount': discount, 'revenue': round(units * price * (1 - discount), 2)})
    frame = pd.DataFrame(rows)
    frame.loc[[8, 35, 62], 'region'] = None
    return pd.concat([frame, frame.iloc[[1, 19]]], ignore_index=True)


def safe_json(value):
    if isinstance(value, dict):
        return {str(key): safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(item) for item in value]
    if isinstance(value, np.generic):
        return safe_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dataset_payload(data, name, demo=False, suggested_target=None, suggested_task='Auto'):
    key = remember(datasets, {'data': data, 'name': name})
    profile = engineer({'data': data})['profile']
    return {'id': key, 'name': name, 'demo': demo, 'suggested_target': suggested_target, 'suggested_task': suggested_task, 'columns': list(data.columns), 'profile': profile,
            'preview': json.loads(data.head(100).to_json(orient='records', date_format='iso'))}


def chart_payload(spec, data):
    kind = spec['kind']
    if kind == 'histogram':
        column = spec['x']
        values = data[column].replace([np.inf, -np.inf], np.nan).dropna()
        counts, edges = np.histogram(values, bins=min(12, max(1, values.nunique())))
        bars = [{'label': f'{left:.3g}–{right:.3g}', 'value': int(count)} for left, right, count in zip(edges, edges[1:], counts)]
        return {**spec, 'title': f'Distribution of {column}', 'data': bars}
    if kind == 'category':
        column = spec['x']
        bars = [{'label': str(label), 'value': int(count)} for label, count in data[column].value_counts().head(12).items()]
        return {**spec, 'title': f'Top values · {column}', 'data': bars}
    if kind == 'scatter':
        x, y = spec['x'], spec['y']
        points = data[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(points) > 350:
            points = points.sample(350, random_state=42)
        return {**spec, 'title': f'{x} vs. {y}', 'data': [{'x': float(a), 'y': float(b)} for a, b in points.itertuples(index=False, name=None)]}
    matrix = data.select_dtypes(include='number').iloc[:, :15].corr().round(2)
    return {**spec, 'title': 'Correlation matrix', 'columns': list(matrix.columns), 'matrix': safe_json(matrix.to_numpy().tolist())}


class AnalysisRequest(BaseModel):
    dataset_id: str
    target: str | None = None
    task: Literal['Auto', 'Regression', 'Classification'] = 'Auto'
    use_ai: bool = False
    model: str = Field(default='openrouter/free', max_length=200)
    api_key: str = Field(default='', max_length=300, repr=False)
    objective: str = Field(default='', max_length=1000)
    save_history: bool = True


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    model: str = Field(default='openrouter/free', max_length=200)
    api_key: str = Field(default='', max_length=300, repr=False)
    previous_question: str = Field(default='', max_length=2000)


class ChartRequest(BaseModel):
    kind: Literal['histogram', 'category', 'scatter', 'correlation', 'grouped']
    x: str | None = None
    y: str | None = None
    aggregation: Literal['sum', 'mean', 'median', 'min', 'max', 'count'] = 'mean'


def get_analysis(key):
    try:
        return retrieve(analyses, key)
    except HTTPException:
        saved = history.load(key)
        if saved is None:
            raise
        return {**saved['payload'], 'clean': saved['clean'], 'name': saved['name']}


@app.get('/api/health')
def health():
    return {'status': 'ok', 'ai_configured': bool(os.getenv('OPENROUTER_API_KEY')), 'model': os.getenv('OPENROUTER_MODEL', 'openrouter/free')}


@app.get('/api/datasets/demo')
def demo():
    return dataset_payload(demo_data(), 'retail_sales_demo.csv', demo=True, suggested_target='revenue', suggested_task='Regression')


@app.get('/api/datasets/examples/{example}')
def example_dataset(example: Literal['iris', 'wine']):
    folder = Path(__file__).resolve().parent / 'benchmarks' / 'data'
    if example == 'iris':
        data = pd.read_csv(folder / 'iris.data', header=None, names=['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species'])
        return dataset_payload(data, 'uci_iris.csv', demo=True, suggested_target='species', suggested_task='Classification')
    data = pd.read_csv(folder / 'winequality-red.csv', sep=';')
    return dataset_payload(data, 'uci_red_wine_quality.csv', demo=True, suggested_target='quality', suggested_task='Regression')


@app.post('/api/datasets/upload')
async def upload(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith('.csv'):
        raise HTTPException(400, 'Upload a CSV file.')
    content = await file.read(MAX_UPLOAD + 1)
    if len(content) > MAX_UPLOAD:
        raise HTTPException(413, 'CSV files must be smaller than 10 MB.')
    try:
        sample = content[:8192].decode('utf-8-sig', errors='ignore')
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=',;\t|').delimiter
        except csv.Error:
            delimiter = ','
        frame = pd.read_csv(BytesIO(content), sep=delimiter, encoding='utf-8-sig')
    except (ValueError, UnicodeError, pd.errors.ParserError) as error:
        raise HTTPException(400, 'Unable to read this CSV. Check its format and UTF-8 encoding.') from error
    if frame.empty or len(frame.columns) > 100 or len(frame) > 100_000:
        raise HTTPException(400, 'Use a nonempty dataset with up to 100 columns and 100,000 rows.')
    return dataset_payload(frame, Path(file.filename).name)


@app.get('/api/datasets/{dataset_id}/download')
def download_dataset(dataset_id: str):
    data = retrieve(datasets, dataset_id)['data']
    return Response(data.to_csv(index=False), media_type='text/csv', headers={'Content-Disposition': 'attachment; filename=dataset.csv'})


@app.post('/api/analyses')
def analyze(request: AnalysisRequest):
    dataset = retrieve(datasets, request.dataset_id)
    data = dataset['data']
    if request.target is not None and request.target not in data.columns:
        raise HTTPException(400, 'The selected prediction target is unavailable.')

    def stream():
        state = {'data': data, 'target': request.target, 'task': request.task, 'use_ai': request.use_ai,
                 'api_key': request.api_key, 'model': request.model, 'objective': request.objective}
        completed = []
        try:
            for update in graph.stream(state, stream_mode='updates'):
                for agent, changes in update.items():
                    state.update(changes)
                    completed.append(agent)
                    event = {'type': 'progress', 'agent': agent}
                    if agent == 'supervisor':
                        event['plan'] = state['plan']
                    yield json.dumps(event) + '\n'
            state.pop('api_key', None)
            state.pop('data', None)
            state['name'] = dataset['name']
            analysis_id = remember(analyses, state)
            payload = {key: state[key] for key in ('profile', 'statistics', 'ml', 'report', 'ai_status', 'plan', 'name')}
            payload.update({'id': analysis_id, 'completed': completed, 'charts': [chart_payload(spec, state['clean']) for spec in state['charts']], 'saved': request.save_history})
            if request.save_history:
                try:
                    history.save(analysis_id, dataset['name'], data, state['clean'], safe_json(payload))
                except (sqlite3.Error, ValueError, TypeError):
                    payload['saved'] = False
                    payload['history_error'] = 'Analysis completed, but its history entry could not be saved.'
            yield json.dumps({'type': 'result', 'analysis': safe_json(payload)}, allow_nan=False) + '\n'
        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError):
            yield json.dumps({'type': 'error', 'message': 'Analysis could not complete. Check the dataset and prediction target.'}) + '\n'

    return StreamingResponse(stream(), media_type='application/x-ndjson', headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})


@app.get('/api/analyses/{analysis_id}/cleaned')
def download_cleaned(analysis_id: str):
    state = get_analysis(analysis_id)
    return Response(state['clean'].to_csv(index=False), media_type='text/csv', headers={'Content-Disposition': 'attachment; filename=cleaned_data.csv'})


@app.get('/api/analyses/{analysis_id}/report')
def download_report(analysis_id: str):
    state = get_analysis(analysis_id)
    return Response(state['report'], media_type='text/markdown', headers={'Content-Disposition': 'attachment; filename=datapilot_report.md'})


@app.post('/api/analyses/{analysis_id}/chat')
def chat(analysis_id: str, request: ChatRequest):
    state = get_analysis(analysis_id)
    try:
        context = {'data': state['clean'], 'analysis': state, 'question': request.question, 'previous_question': request.previous_question,
                   'model': request.model, 'api_key': request.api_key}
        trace = []
        for update in query_graph.stream(context, stream_mode='updates'):
            for agent, changes in update.items():
                context.update(changes)
                trace.append(agent)
    except (ValueError, TypeError, KeyError, IndexError) as error:
        raise HTTPException(400, 'The requested analysis tool could not process these columns.') from error
    return safe_json({'answer': context['answer'], 'model': context['source'], 'tool': context['plan']['tool'], 'evidence': context.get('evidence', []),
                      'chart': context.get('chart'), 'verified': context['verified'], 'trace': trace})


@app.post('/api/analyses/{analysis_id}/visualize')
def visualize(analysis_id: str, request: ChartRequest):
    data = get_analysis(analysis_id)['clean']
    numeric = data.select_dtypes(include='number').columns
    if request.kind == 'correlation':
        if len(numeric) < 2:
            raise HTTPException(400, 'A correlation matrix requires at least two numeric columns.')
    elif request.x not in data.columns:
        raise HTTPException(400, 'Choose an available column.')
    if request.kind == 'histogram' and request.x not in numeric:
        raise HTTPException(400, 'Histograms require a numeric column.')
    if request.kind == 'scatter' and (request.x not in numeric or request.y not in numeric or request.x == request.y):
        raise HTTPException(400, 'Scatter plots require two distinct numeric columns.')
    if request.kind == 'grouped':
        try:
            _, chart, _ = aggregate_chart(data, request.x, request.y, request.aggregation)
            return chart
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
    return safe_json(chart_payload(request.model_dump(), data))


@app.get('/api/analyses/{analysis_id}/report.pdf')
def download_pdf(analysis_id: str):
    return Response(generate_pdf(get_analysis(analysis_id)), media_type='application/pdf', headers={'Content-Disposition': 'attachment; filename=datapilot_report.pdf'})


@app.get('/api/history')
def list_history():
    return history.list()


@app.get('/api/history/{analysis_id}')
def restore_history(analysis_id: str):
    saved = history.load(analysis_id)
    if saved is None:
        raise HTTPException(404, 'This saved analysis was not found.')
    return {'dataset': dataset_payload(saved['data'], saved['name']), 'analysis': saved['payload']}


dist = Path(__file__).resolve().parent / 'frontend' / 'dist'
if dist.is_dir():
    app.mount('/assets', StaticFiles(directory=dist / 'assets'), name='assets')

    @app.get('/')
    def frontend():
        return FileResponse(dist / 'index.html')
