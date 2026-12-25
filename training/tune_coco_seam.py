"""Fine-tune a checkpoint-compatible seam CNN on both production patch types."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from backend import grid, reconstruction as rec
from backend.fragmentation import fragment, write_json
from backend.photo_library import grid_masks
from training.coco import load_pixels

DATA = Path('dataset/seams5000')
SOURCE = Path('dataset/coco2017/train2017')
CACHE = DATA / 'grid_patches_v1'
OUT = Path('models/coco-seam-tuned')
PREVIOUS = Path('models/seams5000/deployment.pt')
SEED = 161216


def grid_patches(job):
    split, chunk, names = job
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    output = CACHE / split / f'{chunk:03}.npz'
    if output.exists():
        return
    rng = np.random.default_rng(SEED + chunk + 10000 * (split == 'val'))
    rows = []
    for group, start in enumerate(range(0, len(names), 2)):
        n = int(rng.choice([2, 3, 3, 4]))
        side = n * int(rng.choice([45, 55, 65, 76]))
        masks = list(grid_masks((side, side), n))
        tiles, poses, cells = [], [], []
        for src, name in enumerate(names[start:start+2]):
            img = cv2.resize(load_pixels(SOURCE / name), (side, side), interpolation=cv2.INTER_AREA)
            for cell, mask in enumerate(masks):
                angle = rng.choice([0, 90, 180, 270]) if group % 4 == 0 else rng.uniform(-180, 180)
                tile, pose = fragment(img, mask, angle)
                tiles.append(tile)
                poses.append(np.asarray(pose))
                cells.append((src, cell % n, cell // n))
        boxes = [grid.rectangle(tile) for tile in tiles]
        capture = []

        def collect(x):
            capture.append(x.mul(255).round().byte().permute(0, 2, 3, 1).numpy())
            return torch.zeros(len(x))

        valid_ids = [i for i, box in enumerate(boxes) if box is not None]
        edges = [(i, d) for i in valid_ids for d in range(4)]
        if len(valid_ids) < 2:
            continue
        _, keys, features = grid.features(tiles, collect, 'cpu')
        # features filters candidates by opaque profile count. Replay that exact
        # mask, including valid black pixels, using the production strip geometry.
        bands = np.array([band for i in valid_ids for band in grid.strips(tiles[i], boxes[i])])
        lengths = np.array([boxes[i][2][d % 2] for i, d in edges])
        patches = []
        calls = iter(capture)
        for left, (i, d) in enumerate(edges):
            right = [j for j in range(left+1, len(edges))
                     if i != edges[j][0] and abs(lengths[left]-lengths[j]) <= 2]
            if not right:
                continue
            x = next(calls)
            opaque = ((bands[left, ..., 3] == 255) &
                      (bands[right, :, ::-1, 3] == 255)).all(1)
            keep = (opaque & np.roll(opaque, 1, 1) & np.roll(opaque, -1, 1)).sum(1) >= 32
            patches.extend(x[keep])
        assert len(patches) == len(keys)
        exterior = [None if box is None else np.asarray(grid.DIR) @ box[1] @ pose[:2,:2].T
                    for box, pose in zip(boxes, poses)]
        by_edge = {}
        for k, (i, d, j, e) in enumerate(keys):
            src, x, y = cells[i]
            dst, u, v = cells[j]
            delta = np.array([u-x, v-y])
            positive = (src == dst and abs(delta).sum() == 1 and
                        exterior[i][d] @ delta > .9 and exterior[j][e] @ delta < -.9)
            for anchor in (4*i+d, 4*j+e):
                by_edge.setdefault(anchor, []).append((k, positive))
        for anchor, matches in by_edge.items():
            pos = [k for k, y in matches if y]
            neg = np.array([k for k, y in matches if not y], dtype=int)
            hard = features[neg, 1:3] @ [.65, .35]
            if split == 'train':
                neg = np.union1d(neg[np.argsort(hard)[-5:]],
                                 rng.choice(neg, min(len(neg), 6), replace=False))
            rows.extend((patches[k], k in pos, 1-features[k,1], group*128+anchor)
                        for k in [*pos, *neg])
    x, y, pixel, group = map(np.asarray, zip(*rows))
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix('.tmp.npz')
    np.savez(tmp, x=x, y=y, pixel=pixel, group=group, shape=np.zeros(len(y), np.float32))
    tmp.replace(output)


def prepare():
    split = json.loads((DATA / 'manifest.json').read_text())
    sources = {key: split[key][:count] for key, count in (('train', 640), ('val', 160))}
    write_json(CACHE / 'manifest.json', sources)
    jobs = [(key, i, names[i:i+16])
            for key, names in sources.items() for i in range(0, len(names), 16)]
    with ProcessPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(grid_patches, jobs)):
            if i % 5 == 4:
                print(f'grid patches {i+1}/{len(jobs)}', flush=True)


class Domain:
    def __init__(self, files, device, pairs=False, curved=False):
        patches, labels, offsets, shapes, ranking = [], [], [], [], []
        offset = group_offset = 0
        for file in files:
            with np.load(file) as data:
                mask = ~data['regular'] if curved else slice(None)
                x, y, g, pixel, shape = (data[key][mask] for key in ('x','y','group','pixel','shape'))
            if pairs:
                for group in np.unique(g[y]):
                    idx = np.flatnonzero(g == group)
                    neg = idx[~y[idx]]
                    hard = np.union1d(neg[np.argsort(pixel[neg])[:6]],
                                      neg[np.argsort(shape[neg], kind='stable')[:3]])
                    ranking.extend((p+offset, n+offset) for p in idx[y[idx]] for n in hard)
            patches.append(x)
            labels.append(y)
            offsets.append(g+group_offset)
            shapes.append(shape)
            offset += len(x)
            group_offset += int(g.max())+1
        self.x = torch.as_tensor(np.concatenate(patches), device=device)
        self.y = torch.as_tensor(np.concatenate(labels), device=device)
        self.g, self.shape = map(np.concatenate, (offsets, shapes))
        self.pairs = torch.as_tensor(ranking, dtype=torch.long, device=device).reshape(-1, 2)
        self.pos = self.y.nonzero().flatten()
        self.neg = (~self.y).nonzero().flatten()
        self.device = device
        print(f'{len(self.x)} candidates, {len(self.pos)} positive, {len(self.pairs)} pairs', flush=True)

    def logits(self, model, idx):
        return model(self.x[idx].permute(0, 3, 1, 2).float().div_(255)).float()

    def loss(self, model, guide):
        def sample(indices, n):
            return indices[torch.randint(len(indices), (n,), device=self.device)]
        p, n = sample(self.pos, 96), sample(self.neg, 416)
        pair = sample(self.pairs, 256)
        idx = torch.cat((p, n, pair.flatten()))
        score = self.logits(model, idx)
        cls, rank = score[:512], score[512:].reshape(-1, 2)
        point = F.binary_cross_entropy_with_logits(cls+2, self.y[idx[:512]].float())
        order = F.softplus(rank[:,1]-rank[:,0]).mean()
        with torch.no_grad():
            reference = self.logits(guide, idx)
        return point + .65*order + .045*F.smooth_l1_loss(score, reference)

    @torch.inference_mode()
    def evaluate(self, model):
        scores = np.concatenate([self.logits(model, s).cpu().numpy()
                                 for s in torch.arange(len(self.x), device=self.device).split(2048)])
        return summary(scores-.6*self.shape, self.y.cpu().numpy(), self.g)


def summary(score, y, g):
    order = np.argsort(-score, kind='stable')
    tp = np.cumsum(y[order])
    ranks = np.arange(1, len(order)+1)
    end = np.r_[score[order][:-1] != score[order][1:], True]
    f1 = 2*tp/(ranks+y.sum())
    best = np.argmax(np.where(end, f1, -1))
    order_g = np.lexsort((-score,g))
    first = order_g[np.r_[True,np.diff(g[order_g])!=0]]
    covered = first[np.isin(g[first], np.unique(g[y]))]
    return dict(ap=float(((tp/ranks)[y[order]]).mean()), top1=float(y[covered].mean()),
                f1=float(f1[best]), threshold=float(score[order[best]]), queries=len(covered))


def training_record(history, best, **extra):
    rows = history[best['init']+'_runs'][1:]
    rounds = [dict(epoch=row['epoch'],loss=row['loss'],f1=row['curve']['f1'],
                   first=row['curve']['top1'],threshold=row['curve']['threshold'])
              for row in rows]
    return dict(seed=SEED,best=best,history=history,device='cuda',
                name=torch.cuda.get_device_name(),epochs=20,batch_size=2048,
                amp=True,lr=.00065,best_epoch=best['epoch'],rounds=rounds,**extra)



def tune():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this experiment')
    device = torch.device('cuda')
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'deployment.pt').exists():
        raise FileExistsError(f'Existing fine-tune in {OUT}')
    domains = {}
    for split in ('train','val'):
        domains[split] = [
            Domain(sorted((DATA/'samples'/split).glob('*.npz')), device, split=='train', curved=True),
            Domain(sorted((CACHE/split).glob('*.npz')), device, split=='train')]
    guide, base = rec.load(rec.MODEL, device)

    def evaluate(model):
        rows = [d.evaluate(model) for d in domains['val']]
        metric = float(np.mean([.55*r['ap']+.45*r['top1'] for r in rows]))
        return dict(objective=metric, curve=rows[0], grid=rows[1])

    history = {'original':evaluate(guide)}
    best = None
    for tag, path in [('previous', PREVIOUS), ('original',rec.MODEL)]:
        net, _ = rec.load(path,device)
        history[tag+'_runs'] = [evaluate(net)]
        opt = torch.optim.AdamW(net.parameters(), lr=.00065)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=.00006)
        for epoch in range(1, 21):
            net.train()
            for step in range(120):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss = sum(domain.loss(net, guide) for domain in domains['train']) / 2
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                opt.step()
            schedule.step()
            net.eval()
            row = dict(epoch=epoch, loss=float(loss.detach()), **evaluate(net))
            history[tag+'_runs'].append(row)
            if best is None or row['objective'] > best['objective']:
                best = dict(init=tag, **row)
                threshold = row['curve']['threshold']
                shift = threshold-base['cnn']
                policy = {k:v+shift if k in ('floor','weak','strong','seed') else v
                          for k,v in base['policy'].items()}
                retry = {**base['retry'], 'quality':base['retry']['quality']+shift}
                weights = {k:v.cpu() for k,v in net.state_dict().items()}
                tmp = OUT/'deployment.tmp'
                torch.save(dict(weights=weights,cnn=threshold,pixel=base['pixel'],
                                policy=policy,retry=retry),tmp)
                tmp.replace(OUT/'deployment.pt')
            write_json(OUT/'training.json',training_record(history,best))
            print(tag, epoch, round(row['loss'],4), round(row['objective'],4),
                  'best',best['init'],best['epoch'],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare','tune'])
    globals()[p.parse_args().stage]()
