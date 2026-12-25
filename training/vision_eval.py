"""Offline scoring only. Optional manifest fields output and original rerun frozen outputs."""
import argparse
import json
from pathlib import Path

METHODS = ('pixel', 'cnn', 'soft')


def distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
    return row[-1]


def rerun(folder, labels):
    import cv2
    import numpy as np
    from backend import vision

    def read(path):
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), -1)
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
        return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA) if image.shape[2]==3 else image

    def encode(image):
        return vision.features(vision.load_model('clip', False)[0], list(vision.views(image)))

    report = {}
    for method in METHODS:
        report[method] = []
        for path in sorted((folder / labels['output'] / method).glob('group_*.png')):
            image = read(path)
            result = vision.recognize(image, 'auto')
            if 'original' in labels and result['results']['clip']['status']=='ok':
                result['cosine'] = float((encode(image) @ encode(read(folder / labels['original'])).T).max())
            report[method].append(result)
    return report


def ratio(a,b):
    return a/b if b else None


def evaluate(folder, annotations):
    cases = [(rerun(folder, labels) if 'output' in labels else
              json.loads((folder / filename).read_text(encoding='utf8')), labels)
             for filename, labels in annotations.items()]
    summary = {}
    for method in METHODS:
        hits = predicted = expected = correct = scenes = errors = chars = 0
        similarities = []
        times = {m:dict(load=0., inference=0., failures=0) for m in ('yolo','clip','ocr')}
        for report, labels in cases:
            rows = report[method]
            results = [r['results'] for r in rows]
            for result in results:
                for m, entry in result.items():
                    times[m]['load'] += entry.get('load_seconds',0)
                    times[m]['inference'] += entry['seconds']
                    times[m]['failures'] += entry.get('status')=='error'
            if 'scene' in labels:
                top = max((r['clip']['value'] or {} for r in results),
                          key=lambda s:s.get('confidence') or 0, default={})
                correct += top.get('label') == labels['scene']
                scenes += 1
            if 'objects' in labels:
                detected = {o['label'] for r in results for o in r['yolo']['value'] or []}
                truth = set(labels['objects'])
                hits += len(truth & detected)
                expected += len(truth)
                predicted += len(detected)
            if 'text' in labels:
                text = ''.join(o['text'] for r in results for o in r['ocr']['value'] or [])
                errors += distance(labels['text'], text)
                chars += len(labels['text'])
            values = [r['cosine'] for r in rows if 'cosine' in r]
            if values:
                similarities.append(max(values))
        summary[method] = dict(precision=ratio(hits,predicted), recall=ratio(hits,expected),
                               f1=ratio(2*hits,predicted+expected), scene=ratio(correct,scenes),
                               cer=ratio(errors,chars), cosine=ratio(sum(similarities),len(similarities)),
                               seconds=times)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', type=Path)
    path = parser.parse_args().annotations
    print(json.dumps(evaluate(path.parent, json.loads(path.read_text(encoding='utf8'))), indent=2))
