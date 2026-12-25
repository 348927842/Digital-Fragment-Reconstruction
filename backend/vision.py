"""Local content analysis of exported BGRA reconstructions."""
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import os

import cv2
import numpy as np
import torch

ASSETS = Path(__file__).resolve().parents[1] / 'assets/vision'
PROMPTS = {
    '动物': 'a close-up photo of an animal or pet',
    '建筑': 'a photo of buildings and architecture',
    '自然风景': 'a nature landscape with mountains, trees or water',
    '街道交通': 'a street scene with people and vehicles',
    '人物': 'a portrait photograph of a person',
    '文字海报': 'a printed poster with large text and letters',
    '食物': 'a photograph of food or drinks',
    '室内物品': 'an indoor photo of household objects',
    '未识别': 'an abstract pattern, noise or blank solid background',
}
LABELS = dict(enumerate('人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 红绿灯 消防栓 停车标志 停车计时器 长椅 鸟 猫 狗 马 羊 牛 大象 熊 斑马 长颈鹿'.split()))


# Detection, association, rejection and scoring parameters.
CONF, MATCH, DUPLICATE, CONFLICT = .4, .55, .85, .65
SUPPORT, ALIGNMENT, SINGLE = .12, .1, .55
OCR_MIN, MIN_SIM, MIN_PROB, SCALE = .80, .21, .5, 100
MIN_STD, MIN_FILL, MIN_PIXELS = 5, .35, 256
ALTERNATES = [
    'a photograph of wildlife or a domestic animal', 'an architectural exterior',
    'outdoor scenery in nature', 'urban road traffic on a city street',
    'a human face and shoulders', 'a graphic design with printed words',
    'a meal on a plate', 'furniture and objects inside a room',
    'an unrecognizable image with missing content',
]


def views(image):
    mask = image[:, :, 3] > 127
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    crop = image[y:y+h, x:x+w].astype(np.float32)
    alpha = crop[:, :, 3:] / 255
    bgr = np.round(crop[:, :, :3] * alpha + 127 * (1-alpha)).astype(np.uint8)
    for k in range(4):
        yield np.ascontiguousarray(np.rot90(bgr, k)), (x, y, w, h, k)


def original_box(box, pose):
    x, y, w, h, turns = pose
    a, b, c, d = box
    if turns == 1:
        a, b, c, d = w-d, a, w-b, c
    elif turns == 2:
        a, b, c, d = w-c, h-d, w-a, h-b
    elif turns == 3:
        a, b, c, d = b, h-c, d, h-a
    return [float(a+x), float(b+y), float(c+x), float(d+y)]


@lru_cache
def load_model(name, gpu):
    if name == 'yolo':
        os.environ.setdefault('YOLO_OFFLINE', 'true')
        from ultralytics import YOLO
        path = ASSETS / 'yolo11n.pt'
        if not path.is_file():
            raise FileNotFoundError(path)
        return YOLO(str(path)).to('cuda' if gpu else 'cpu')
    if name == 'ocr':
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR(det_use_cuda=gpu, cls_use_cuda=gpu, rec_use_cuda=gpu,
                        intra_op_num_threads=2, inter_op_num_threads=1)
    import onnxruntime as ort
    from tokenizers import Tokenizer
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if gpu else ['CPUExecutionProvider']
    def session(kind):
        return ort.InferenceSession(str(ASSETS / f'{kind}_model_quantized.onnx'), options, providers=providers)
    tokenizer = Tokenizer.from_file(str(ASSETS / 'tokenizer.json'))
    tokenizer.enable_padding(pad_id=49407)
    phrases = list(PROMPTS.values()) + ALTERNATES
    ids = np.array([t.ids for t in tokenizer.encode_batch(phrases)], np.int64)
    text = session('text').run(None, {'input_ids': ids})[0]
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    text = text.reshape(2, len(PROMPTS), -1).mean(0)
    return session('vision'), text / np.linalg.norm(text, axis=1, keepdims=True)


def candidates(model, rotations):
    options = []
    for frame, pose in rotations:
        result = model.predict(frame, conf=CONF, imgsz=640, verbose=False, device=str(model.device))[0]
        objects = [dict(label=LABELS.get(int(cls), result.names[int(cls)]),
                        confidence=float(score), box=original_box(box, pose))
                   for *box, score, cls in result.boxes.data.cpu().tolist()]
        options.append(objects)
    return options


def iou(a, b):
    def area(x):
        return max(0, x[2]-x[0])*max(0, x[3]-x[1])
    common = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return common / max(1e-9, area(a)+area(b)-common)


def fuse(options, direction=False):
    # Anchor each cluster at its strongest box. Avoid transitive merging.
    groups = []
    rows = [(k, r) for k, view in enumerate(options) for r in view]
    for k, row in sorted(rows, key=lambda t: -t[1]['confidence']):
        matches = []
        for group in groups:
            anchor = group[0][1]
            overlap = iou(anchor['box'], row['box'])
            same = [r for j,r in group if j == k and r['label'] == row['label']]
            if same and iou(same[0]['box'], row['box']) < DUPLICATE:
                continue
            threshold = MATCH if anchor['label'] == row['label'] else CONFLICT
            if overlap >= threshold:
                matches.append((overlap, group))
        if matches:
            max(matches, key=lambda t:t[0])[1].append((k,row))
        else:
            groups.append([(k,row)])

    winners = []
    for group in groups:
        votes = {}
        for k,row in group:
            votes.setdefault(row['label'], {}).setdefault(k,row)
        def rank(v):
            peak = next(iter(v.values()))
            alignment = np.mean([iou(peak['box'], r['box']) for r in v.values()])
            return peak['confidence'] + SUPPORT*(len(v)-1) + ALIGNMENT*alignment
        v = max(votes.values(), key=rank)
        if len(v)>1 or next(iter(v.values()))['confidence'] >= SINGLE:
            winners.append((rank(v),v))
    if direction and winners:
        best = max(range(len(options)), key=lambda k:max(
            (score + r[k]['confidence'] for score,r in winners if k in r), default=0))
        return [v[best] for _,v in winners if best in v]
    return [next(iter(v.values())) for _,v in winners]


def detect(model, rotations):
    return fuse(candidates(model, rotations))


def read_text(model, rotations):
    options = []
    for frame, _ in rotations:
        rows, _ = model(frame)
        options.append([dict(text=text, confidence=float(score))
                        for _, text, score in rows or [] if score >= OCR_MIN and text.strip()])
    return max(options, key=lambda rows: sum(len(r['text']) * r['confidence'] for r in rows))


def features(vision, rotations):
    batch = []
    for frame, _ in rotations:
        h, w = frame.shape[:2]
        side = max(h, w)
        square = np.full((side, side, 3), 127, np.uint8)
        top, left = (side-h)//2, (side-w)//2
        square[top:top+h, left:left+w] = frame
        rgb = cv2.resize(square, (224, 224), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        batch.append((rgb / 255. - [.48145466,.4578275,.40821073]) / [.26862954,.26130258,.27577711])
    pixels = np.asarray(batch, np.float32).transpose(0,3,1,2)
    embeddings = vision.run(None, {'pixel_values': pixels})[0]
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


def classify(model, rotations):
    vision, text = model
    similarities = features(vision, rotations) @ text.T
    scores = similarities.max(axis=0)
    best = int(scores.argmax())
    weights = np.exp(SCALE * (scores - scores.max()))
    confidence = float(weights[best] / weights.sum())
    label = list(PROMPTS)[best]
    if scores[best] < MIN_SIM or confidence < MIN_PROB:
        label = '未识别'
    return dict(label=label, confidence=confidence if label != '未识别' else None,
                similarity=float(scores[best]), top3=[
                    dict(label=list(PROMPTS)[i], score=float(weights[i]/weights.sum()))
                    for i in np.argsort(-weights)[:3]])


def available(name):
    from backend.devices import enabled
    return enabled(name)


def run_model(name, predict, rotations):
    load = inference = 0.
    try:
        gpu = available(name)
    except Exception:
        gpu = False
    for use_gpu in ([True, False] if gpu else [False]):
        tick = perf_counter()
        stage = '加载'
        try:
            model = load_model(name, use_gpu)
            if use_gpu and name != 'yolo':
                sessions = [model[0]] if name == 'clip' else [
                    model.text_det.infer.session, model.text_cls.infer.session, model.text_rec.session.session]
                if any('CUDAExecutionProvider' not in s.get_providers() for s in sessions):
                    raise RuntimeError()
            load += perf_counter()-tick
            tick = perf_counter()
            stage = '推理'
            value = predict(model, rotations)
            return dict(status='ok', value=value, device='GPU' if use_gpu else 'CPU',
                        seconds=inference+perf_counter()-tick, load_seconds=load)
        except Exception:
            if stage == '加载':
                load += perf_counter()-tick
            else:
                inference += perf_counter()-tick
            if not use_gpu:
                return dict(status='error', error=f'{stage}失败，请检查模型文件和依赖后重试。',
                            device='CPU', seconds=inference, load_seconds=load, value=None)


def recognize(image, mode):
    start = perf_counter()
    visible = image[image[:,:,3]>127, :3]
    rotations = list(views(image)) if len(visible) else []
    usable = len(visible)>=MIN_PIXELS and visible.std(axis=0).max()>=MIN_STD
    results = {}
    for name, predict in [('yolo', detect), ('ocr', read_text), ('clip', classify)]:
        if mode not in ('auto', name):
            continue
        if not rotations or (name=='clip' and (not usable or len(visible)<MIN_FILL*rotations[0][0].size/3)):
            value = dict(label='未识别', confidence=None, similarity=None, top3=[]) if name=='clip' else []
            results[name] = dict(value=value, status='skipped', device=None, seconds=0, load_seconds=0)
        else:
            results[name] = run_model(name, predict, rotations)
    return dict(width=image.shape[1], height=image.shape[0], results=results, seconds=perf_counter()-start)
