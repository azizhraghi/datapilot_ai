from collections import OrderedDict
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import backend
import datapilot
import query_agent
from history_store import HistoryStore


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, 'history', HistoryStore(tmp_path / 'history.sqlite3'))
    monkeypatch.setattr(backend, 'datasets', OrderedDict())
    monkeypatch.setattr(backend, 'analyses', OrderedDict())
    monkeypatch.delenv('OPENROUTER_API_KEY', raising=False)
    return TestClient(backend.app)


def stream(client, dataset, **options):
    response = client.post('/api/analyses', json={'dataset_id': dataset['id'], **options})
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[-1]['type'] == 'result', events
    return events, events[-1]['analysis']


def test_regression_cv_and_independent_holdout(client):
    demo = client.get('/api/datasets/demo').json()
    events, analysis = stream(client, demo, target='revenue')
    ml = analysis['ml']
    assert ml['status'] == 'Completed'
    assert ml['cv_folds'] == 5
    assert ml['train_rows'] + ml['test_rows'] == 240
    assert ml['best'] == max(ml['models'], key=lambda model: model['r2'])['model']
    assert 'order_id' in ml['excluded_features']
    assert 'revenue' not in ml['selected_features']
    assert 'r2' in ml['test_metrics'] and 'r2' in ml['baseline_metrics']
    assert len(ml['diagnostics']['data']) == ml['test_rows']
    assert len(analysis['completed']) == 6
    assert events[0]['plan']['source'] == 'Rule-based planner'


def test_dynamic_quality_only_omits_optional_agents(client):
    demo = client.get('/api/datasets/demo').json()
    _, analysis = stream(client, demo, target='revenue', objective='Quality audit', save_history=False)
    assert analysis['plan']['steps'] == ['supervisor', 'engineer', 'analyst', 'reporter']
    assert analysis['charts'] == [] and analysis['ml']['status'] == 'Skipped'
    assert client.get('/api/history').json() == []


def test_llm_supervisor_selects_valid_dynamic_plan(client, monkeypatch):
    def inference(state, system, user, max_tokens=1600):
        if 'Choose an analysis plan' in system:
            return '{"visualize":false,"train":true,"target":"revenue","reason":"Prediction requested"}', 'mock/free'
        return 'Interpretation based on supplied results.', 'mock/free'

    monkeypatch.setattr(datapilot, 'request_ai', inference)
    demo = client.get('/api/datasets/demo').json()
    _, analysis = stream(client, demo, objective='Predict revenue', use_ai=True, api_key='mock-key', save_history=False)
    assert analysis['plan']['source'] == 'mock/free'
    assert analysis['completed'] == ['supervisor', 'engineer', 'analyst', 'ml', 'reporter']
    assert analysis['ml']['target'] == 'revenue'


def test_group_tool_computes_verified_real_values(client):
    demo = client.get('/api/datasets/demo').json()
    _, analysis = stream(client, demo, save_history=False)
    result = client.post(f"/api/analyses/{analysis['id']}/chat", json={'question': 'Compare total revenue by region'}).json()
    assert result['verified'] is True and result['tool'] == 'group_by'
    assert result['trace'] == ['planner', 'execute', 'verify', 'answer']
    data = backend.demo_data().drop_duplicates()
    expected = data['revenue'].groupby(data['region'].astype('string').fillna('(missing)')).sum()
    assert {row['label']: row['value'] for row in result['evidence']} == {label: round(value, 6) for label, value in expected.items()}
    assert result['chart']['data'] == result['evidence']


def test_invalid_llm_plan_falls_back_to_restricted_local_tools(client, monkeypatch):
    monkeypatch.setattr(query_agent, 'request_ai', lambda *args, **kwargs: ('{"tool":"execute_python","code":"print(1)"}', 'mock/free'))
    demo = client.get('/api/datasets/demo').json()
    _, analysis = stream(client, demo, save_history=False)
    result = client.post(f"/api/analyses/{analysis['id']}/chat", json={'question': 'Summarize data quality', 'api_key': 'mock-key'}).json()
    assert result['verified'] and result['tool'] == 'quality'
    assert result['model'] == 'Local tool planner'


def test_valid_llm_tool_plan_routes_to_verified_execution(client, monkeypatch):
    monkeypatch.setattr(query_agent, 'request_ai', lambda *args, **kwargs: ('{"tool":"group_by","group":"region","metric":"revenue","aggregation":"mean"}', 'mock/free'))
    demo = client.get('/api/datasets/demo').json()
    _, analysis = stream(client, demo, save_history=False)
    result = client.post(f"/api/analyses/{analysis['id']}/chat", json={'question': 'What is the average per area?', 'api_key': 'mock-key'}).json()
    assert result['verified'] and result['tool'] == 'group_by' and result['model'] == 'mock/free'
    assert result['chart']['value_label'] == 'Mean'


def test_verifier_rejects_tampered_aggregation():
    data = pd.DataFrame({'region': ['North', 'North', 'West'], 'revenue': [5, 7, 2]})
    state = {'data': data, 'plan': {'tool': 'group_by', 'group': 'region', 'metric': 'revenue', 'aggregation': 'sum'}, 'summary': 'Test evidence', 'evidence': [{'label': 'North', 'value': 999}], 'chart': {'data': [{'label': 'North', 'value': 999}]}}
    assert query_agent.verify_results(state)['verified'] is False


def test_group_query_can_rank_lowest_first(client):
    demo = client.get('/api/datasets/demo').json()
    _, analysis = stream(client, demo, save_history=False)
    result = client.post(f"/api/analyses/{analysis['id']}/chat", json={'question': 'Compare lowest average revenue by region'}).json()
    values = [row['value'] for row in result['evidence']]
    assert result['verified'] and values == sorted(values)
    assert 'lowest' in result['answer']


def test_classification_and_confusion_matrix(client):
    rng = np.random.default_rng(13)
    x = rng.uniform(-3, 3, 180)
    data = pd.DataFrame({'feature': x, 'label': np.where(x > 0, 'yes', 'no')})
    demo = client.post('/api/datasets/upload', files={'file': ('data.csv', data.to_csv(index=False).encode(), 'text/csv')}).json()
    _, analysis = stream(client, demo, target='label', task='Classification', save_history=False)
    ml = analysis['ml']
    assert ml['status'] == 'Completed' and ml['task'] == 'Classification'
    assert sum(sum(row) for row in ml['diagnostics']['matrix']) == ml['test_rows']
    assert ml['test_metrics']['f1'] > .9


def test_persistent_history_chart_and_pdf(client):
    demo = client.get('/api/datasets/demo').json()
    _, analysis = stream(client, demo, target='revenue')
    assert analysis['saved']
    key = analysis['id']
    assert client.get('/api/history').json()[0]['id'] == key
    backend.analyses.clear()
    restored = client.get(f'/api/history/{key}').json()
    assert restored['analysis']['id'] == key
    assert restored['dataset']['profile']['rows'] == 242
    assert client.get(f'/api/analyses/{key}/cleaned').status_code == 200
    pdf = client.get(f'/api/analyses/{key}/report.pdf')
    assert pdf.status_code == 200 and pdf.content.startswith(b'%PDF-')
    chart = client.post(f'/api/analyses/{key}/visualize', json={'kind': 'grouped', 'x': 'region', 'y': 'revenue', 'aggregation': 'sum'})
    assert chart.status_code == 200 and len(chart.json()['data']) == 5
    assert client.post(f'/api/analyses/{key}/visualize', json={'kind': 'scatter', 'x': 'region', 'y': 'revenue'}).status_code == 400


def test_unusable_and_empty_data(client):
    invalid = client.post('/api/datasets/upload', files={'file': ('empty.csv', b'value\n', 'text/csv')})
    assert invalid.status_code == 400
    data = pd.DataFrame({'x': range(30), 'y': [1] * 30})
    demo = client.post('/api/datasets/upload', files={'file': ('constant.csv', data.to_csv(index=False).encode(), 'text/csv')}).json()
    _, analysis = stream(client, demo, target='y', task='Regression', save_history=False)
    assert analysis['ml']['status'] == 'Skipped'


def test_real_examples_available(client):
    iris = client.get('/api/datasets/examples/iris').json()
    wine = client.get('/api/datasets/examples/wine').json()
    assert iris['profile']['rows'] == 150 and iris['suggested_target'] == 'species'
    assert wine['profile']['rows'] == 1599 and wine['suggested_task'] == 'Regression'
