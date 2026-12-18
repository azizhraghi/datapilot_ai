"""Reproduce model selection and holdout evaluation on two UCI datasets."""
import json
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datapilot import build_graph


def main():
    data_dir = Path(__file__).parent / 'data'
    iris = pd.read_csv(data_dir / 'iris.data', header=None, names=['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species'])
    wine = pd.read_csv(data_dir / 'winequality-red.csv', sep=';')
    cases = [('UCI Iris', iris, 'species', 'Classification'), ('UCI Red Wine Quality', wine, 'quality', 'Regression')]
    graph = build_graph()
    results = []
    for name, frame, target, task in cases:
        start = perf_counter()
        result = graph.invoke({'data': frame, 'target': target, 'task': task, 'use_ai': False})
        result = {'dataset': name, 'original_rows': len(frame), 'profile': result['profile'], 'ml': result['ml'], 'seconds': round(perf_counter()-start, 3)}
        assert result['ml']['status'] == 'Completed', result
        results.append(result)
        print(name, result['ml']['best'], result['ml']['test_metrics'], 'seconds:', result['seconds'])
    (Path(__file__).parent / 'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
