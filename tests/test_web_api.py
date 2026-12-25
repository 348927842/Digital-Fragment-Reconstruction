"""Exercise API request validation and the persisted failure state."""
import time
from fastapi.testclient import TestClient
from backend import api


def test_submission_failure_preserves_isolated_input(tmp_path, monkeypatch):
    monkeypatch.setattr(api, 'TRAYS', tmp_path/'trays')
    monkeypatch.setattr(api,'JOBS',tmp_path/'中文任务')
    def fail(folder, output, **kwargs):
        assert [p.name for p in folder.iterdir()]==['000.png']
        raise RuntimeError('test-only inference failure')
    monkeypatch.setattr(api,'run',fail)
    with TestClient(api.app) as client:
        assert client.post('/api/jobs',json={'fragments':[]}).status_code==422
        bad=client.post('/api/uploads',files={'file':('bad.png',b'invalid','image/png')})
        assert bad.status_code==422
        submitted=client.post('/api/jobs',json={'fragments':['example:0']})
        assert submitted.status_code==202 and submitted.json()['status']=='queued'
        url='/api/jobs/'+submitted.json()['id']
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            state=client.get(url).json()
            if state['status']=='failed':
                break
            time.sleep(.02)
        assert state['status']=='failed' and state['error']
        assert client.get(url+'/images/0').status_code==404

def test_temporary_slicing_lifecycle(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from backend.photo_library import grid_masks

    masks = list(grid_masks((101, 157), 3))
    assert len(masks) == 9 and np.all(np.sum(masks, axis=0) == 1)
    tray = tmp_path / '临时托盘'
    stale = tray / 'session-expired'
    stale.mkdir(parents=True)
    monkeypatch.setattr(api, 'TRAYS', tray)
    monkeypatch.setattr(api, 'JOBS', tmp_path / '任务')
    image = np.random.default_rng(5).integers(0, 256, (101, 157, 3), dtype=np.uint8)
    data = cv2.imencode('.png', image)[1].tobytes()
    with TestClient(api.app) as client:
        assert not stale.exists()
        batches = []
        for options in ({'grid': '3', 'shuffle': 'false', 'rotate': 'false'}, {}):
            response = client.post('/api/trays', data={'count': '9', **options},
                                   files={'photo': ('测试.png', data, 'image/png')})
            assert response.status_code == 201, response.text
            batches.append(response.json())
        assert len(client.get('/api/trays').json()) == 2
        assert all(batch['count'] == 9 for batch in batches)
        ids = [batch['fragments'][0]['id'] for batch in batches]
        assert all(client.get(batch['fragments'][0]['url']).status_code == 200 for batch in batches)
        assert all(not item['id'].startswith('tray~') for item in client.get('/api/library').json())
        submitted = client.post('/api/jobs', json={'fragments': ids})
        assert submitted.status_code == 202
        copied = api.JOBS / submitted.json()['id'] / 'input'
        assert len(list(copied.glob('*.png'))) == 2
    assert not list(tray.iterdir())
    assert len(list(copied.glob('*.png'))) == 2


def test_cleanup_terminal_only_and_preserves_sources(tmp_path, monkeypatch):
    from datetime import datetime
    from uuid import uuid4

    jobs = tmp_path / 'jobs'
    monkeypatch.setattr(api, 'JOBS', jobs)
    monkeypatch.setattr(api, 'TRAYS', tmp_path / 'trays')
    monkeypatch.setattr(api, 'UPLOADS', tmp_path / 'uploads')
    with TestClient(api.app) as client:
        tasks = {}
        for status in ('succeeded', 'failed', 'queued', 'running', 'keep'):
            identifier = uuid4().hex
            tasks[status] = identifier
            folder = jobs / identifier
            (folder / 'input').mkdir(parents=True)
            (folder / 'input/000.png').write_bytes(b'copied input')
            # Deliberately omit creation time for these legacy records.
            api.write_json(folder / 'status.json', {'id':identifier,'status':'succeeded' if status=='keep' else status})
        rows = client.get('/api/jobs').json()
        assert len(rows)==5 and all(datetime.fromisoformat(row['created_at']) and row['bytes']>0 for row in rows)
        for status in ('queued','running'):
            assert client.post('/api/jobs/cleanup',json={'ids':[tasks['succeeded'],tasks[status]]}).status_code==409
            assert (jobs/tasks['succeeded']).is_dir()
        assert client.post('/api/jobs/cleanup',json={'ids':['../photo_sets']}).status_code==422
        api.UPLOADS.mkdir()
        (api.UPLOADS/'kept.png').write_bytes(b'outside jobs')
        allowed = [tasks['succeeded'],tasks['failed']]
        freed = sum(row['bytes'] for row in rows if row['id'] in allowed)
        result = client.post('/api/jobs/cleanup',json={'ids':allowed}).json()
        assert result == {'deleted_ids':allowed,'failed_ids':[],'deleted_count':2,'freed_bytes':freed}
        for identifier in allowed:
            assert not (jobs/identifier).exists()
            assert client.get('/api/jobs/'+identifier).status_code==404
        assert client.get('/api/jobs/'+tasks['keep']).status_code==200
        assert client.get('/api/library/example/fragments/0').status_code==200
        assert (api.UPLOADS/'kept.png').read_bytes()==b'outside jobs'


def test_identical_pixels_with_distinct_ids(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    monkeypatch.setattr(api, 'TRAYS', tmp_path / 'trays')
    monkeypatch.setattr(api, 'JOBS', tmp_path / 'jobs')
    data = cv2.imencode('.png', np.full((225, 225, 3), 235, np.uint8))[1].tobytes()
    with TestClient(api.app) as client:
        batch = client.post('/api/trays', data={'count': '9', 'grid': '3', 'rotate': 'false'},
                            files={'photo': ('wall.png', data, 'image/png')}).json()
        fragments = batch['fragments']
        assert fragments[0]['digest'] == fragments[1]['digest']
        ids = [p['id'] for p in fragments[:2]]
        assert client.post('/api/jobs', json={'fragments': [ids[0], ids[0]]}).status_code == 422
        job = client.post('/api/jobs', json={'fragments': ids})
        assert job.status_code == 202
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            state = client.get('/api/jobs/' + job.json()['id']).json()
            if state['status'] in api.TERMINAL:
                break
            time.sleep(.005)
        assert state['status'] == 'succeeded'


def test_job_state_retries_transient_replace_error(tmp_path, monkeypatch):
    from pathlib import Path
    replace = Path.replace
    attempts = []

    def blocked_once(path, target):
        attempts.append(path)
        if len(attempts) == 1:
            raise PermissionError('temporary sharing violation')
        return replace(path, target)

    monkeypatch.setattr(Path, 'replace', blocked_once)
    api.save_job(tmp_path, id='test', status='running')
    assert len(attempts) == 2
    assert api.load(tmp_path / 'status.json')['status'] == 'running'


def test_comparison_shares_candidates_and_cnn_and_downloads(tmp_path, monkeypatch):
    from backend import reconstruction as engine
    from backend import assembly
    # This comparison checks the original checkpoint's shared B/C threshold.
    monkeypatch.setattr(api, 'active_model', lambda: engine.MODEL)
    counts={'extract':0,'score':0}
    calls={}
    extract,score,greedy,global_merge=engine.find_multiscale,engine.score_candidates,engine.assemble,assembly.soft_merge
    def track_extract(folder):
        counts['extract']+=1
        return extract(folder)
    def track_score(candidates,model,device):
        counts['score']+=1
        return score(candidates,model,device)
    def track_greedy(tiles,candidates,scores,threshold,*args,**kwargs):
        calls.setdefault('greedy',[]).append((candidates,scores,threshold))
        return greedy(tiles,candidates,scores,threshold,*args,**kwargs)
    def track_global(tiles,candidates,scores,threshold,*args,**kwargs):
        calls['global']=(candidates,scores,threshold)
        return global_merge(tiles,candidates,scores,threshold,*args,**kwargs)
    monkeypatch.setattr(api,'JOBS',tmp_path/'jobs')
    monkeypatch.setattr(api,'TRAYS',tmp_path/'trays')
    monkeypatch.setattr(engine,'find_multiscale',track_extract)
    monkeypatch.setattr(engine,'score_candidates',track_score)
    monkeypatch.setattr(engine,'assemble',track_greedy)
    monkeypatch.setattr(assembly,'soft_merge',track_global)
    with TestClient(api.app) as client:
        response=client.post('/api/jobs',json={'fragments':[f'grid:{i}' for i in range(9)],'compare':True})
        assert response.status_code==202
        url='/api/jobs/'+response.json()['id']
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            state=client.get(url).json()
            if state['status'] in ('succeeded','failed'):break
            time.sleep(.04)
        assert state['status']=='succeeded',state
        assert counts=={'extract':1,'score':1}
        metrics=client.get(url+'/algorithm-metrics').json()
        assert metrics['category']=='规则切片' and metrics['curves']['queries']>0
        assert metrics['curves']['candidates']==state['candidate_count']
        for row in metrics['methods']:
            method=row['method']
            score='pixel' if method=='pixel' else 'cnn'
            curve=metrics['curves']['series'][score]
            assert curve['top'][0]['rate']==row['metrics']['first']
            assert curve['deployment']['threshold']==row['timing']['threshold']

        pixel,cnn=calls['greedy']; joint=calls['global']
        assert pixel[0] is cnn[0] is joint[0]
        assert cnn[1] is joint[1] and cnn[2]==joint[2]
        zones=client.get(url+'/seams',params={'fragment':'grid:0'}).json()
        assert zones and client.get(url+'/seams',params={'fragment':'grid:99'}).status_code==404
        for zone in zones:
            options=zone['candidates']
            assert sorted(c['pixel_rank'] for c in options)==list(range(1,len(options)+1))
            assert len({c['id'] for c in options})==len(options)
            assert all(c['methods']['cnn']['passed']==c['methods']['soft']['passed'] for c in options)
        for row in zones[0]['candidates'][:2]:
            preview=client.get(url+f"/seams/{row['id']}/preview")
            assert preview.status_code==200 and preview.content.startswith(b'\x89PNG')

        for row in state['comparison']:
            assert row['metrics']['coverage']==1 and row['groups']
            for group in row['groups']:
                png=client.get(group['url']+'?download=true')
                assert png.status_code==200 and png.content.startswith(b'\x89PNG')
                assert 'attachment' in png.headers['content-disposition']


def test_paired_photo_task_keeps_cuts_separate(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    monkeypatch.setattr(api,'JOBS',tmp_path/'jobs')
    monkeypatch.setattr(api,'TRAYS',tmp_path/'trays')
    frame=np.random.default_rng(15).integers(0,256,(90,135,3),dtype=np.uint8)
    photo=cv2.imencode('.png',frame)[1].tobytes()
    with TestClient(api.app) as client:
        response=client.post('/api/jobs/paired',data={'seed':'731'},files={'photo':('sample.png',photo,'image/png')})
        assert response.status_code==202
        url='/api/jobs/'+response.json()['id']
        deadline=time.monotonic()+25
        while time.monotonic()<deadline:
            status=client.get(url).json()
            if status['status'] in ('succeeded','failed'):break
            time.sleep(.05)
        assert status['status']=='succeeded',status
        assert abs(status['width']/status['height']-1.5)<.02 and status['seed']==731
        assert [c['cut'] for c in status['cuts']]==['grid','irregular']
        for row in status['cuts']:
            cut=row['cut']
            assert len(row['pieces'])==9 and len(row['comparison'])==3
            assert client.get(row['pieces'][0]['url']).content.startswith(b'\x89PNG')
            response=client.get(url+'/seams',params={'cut':cut,'fragment':f'{cut}:0'})
            assert response.status_code==200
            for method in row['comparison']:
                assert method['metrics'] is not None
                for group in method['groups']:
                    preview=client.get(group['url']+'&download=true')
                    assert preview.status_code==200 and preview.content.startswith(b'\x89PNG')
        assert client.get(url+'/seams',params={'cut':'invalid','fragment':'grid:0'}).status_code==404


def test_jpeg_fragment_upload(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    monkeypatch.setattr(api, 'UPLOADS', tmp_path)
    client = TestClient(api.app)
    image = np.full((54, 91, 3), (10, 90, 170), np.uint8)
    data = cv2.imencode('.jpg', image)[1].tobytes()
    for name in ['碎片.jpg', 'sample.JPEG']:
        response = client.post('/api/uploads', files={'file': (name, data, 'image/jpeg')})
        assert response.status_code == 201
        piece = response.json()
        assert piece['name'] == name
        raw = client.get(piece['url']).content
        assert api.resolve_fragment(piece['id'], {})[1] == raw
        tile = api.decode_png(raw)
        assert tile.shape == (56, 93, 4)
        assert (tile[:, :, 3] > 127).sum() == 54 * 91
        assert (tile[1:-1, 1:-1, 3] == 255).all()
    invalid = client.post('/api/uploads', files={'file': ('bad.jpg', bytes([255,216,255]), 'image/jpeg')})
    assert invalid.status_code == 422


def test_brightness_conflict_needs_tight_rectangular_contact():
    from backend.selection import boundary_corroborates

    seam = dict(boundary_agrees=True, gap=1., overlap=0.)
    assert boundary_corroborates(seam, True)
    assert not boundary_corroborates(seam, False)
    assert boundary_corroborates(dict(seam, gap=2.75), True)
    assert not boundary_corroborates(dict(seam, gap=3.1), True)
    assert not boundary_corroborates(dict(seam, overlap=.01), True)
    assert not boundary_corroborates(dict(seam, boundary_agrees=False), True)


def test_final_contact_graph_and_weak_seam_review():
    from backend.selection import review_layout

    weak = dict(pair=[1, 2], risk="weak", reasons=["纹理区分度低"], closed=False,
                longest=51, valid=51, gap=1, contrast=39, correlation=.999, mismatch=1, conflict=0)
    chain = {0: {1}, 1: {0, 2}, 2: {1, 3}, 3: {2}}
    bridge = weak.copy()
    review_layout([bridge], chain, True)
    assert bridge["bridge_sizes"] == [2, 2] and bridge["unsupported_bridge"]
    ring = {**chain, 0: {1, 3}, 3: {0, 2}}
    for full, contrast, expected in [(True, 39, "low"), (False, 39, "weak"), (True, 0, "weak")]:
        edge = dict(weak, closed=True, contrast=contrast)
        review_layout([edge], ring, full)
        assert not edge["large"] and edge["risk"] == expected


def test_ranking_does_not_reward_sprawling_connected_trees():
    from backend.selection import best_low_risk, rank_layout

    def layout(coverage, fill, count):
        seams = [dict(pair=[i, i+1], risk="low") for i in range(count-1)]
        q = dict(reliable_coverage=coverage, fill=fill, usage=count/12, overlap=.01,
                 risk="low", seams=seams)
        rank_layout(q)
        return {"quality": q}

    sparse = layout(1., .39, 12)
    compact = layout(.924, .90, 11)
    assert sparse["quality"]["risk"] == "uncertain"
    assert best_low_risk([sparse, compact]) is compact
    assert best_low_risk([layout(1., .55, 12), compact]) is compact
    assert best_low_risk([sparse]) is None


def test_workbench_auto_and_four_way(tmp_path, monkeypatch):
    monkeypatch.setattr(api,'JOBS',tmp_path/'jobs')
    monkeypatch.setattr(api,'TRAYS',tmp_path/'trays')
    with TestClient(api.app) as client:
        def submit(ids,compare=False,recommend=False,**options):
            r=client.post('/api/jobs',json=dict(fragments=ids,compare=compare,fusion=compare,recommend=recommend,**options))
            assert r.status_code==202
            url='/api/jobs/'+r.json()['id']
            end=time.monotonic()+45
            while time.monotonic()<end:
                state=client.get(url).json()
                if state['status'] in ('failed','succeeded'):break
                time.sleep(.1)
            assert state['status']=='succeeded',state
            return state
        grid=[f'grid:{i}' for i in range(9)]
        irregular=[f'irregular:{i}' for i in range(9)]
        for ids,c,e in [(grid,0,9),(irregular,9,0),([x for pair in zip(grid,irregular) for x in pair],9,9)]:
            state=submit(ids)
            assert state['routing']=={'C':c,'E':e}
            used=[p['id'] for p in state['pending']]
            for g in state['groups']:
                used.extend(g['fragments'])
                assert set(g['fragments'])<=set(grid if g['algorithm']=='E' else irregular)
                assert client.get(g['url']).status_code==200
            assert sorted(used)==sorted(ids)
        assert [m['method'] for m in submit(grid,True)['comparison']]==['pixel','cnn','soft','fusion']
        chosen=submit(grid, recommend=True)
        best=max((m for m in chosen['comparison'] if m.get('quality',{}).get('risk')=='low'),
                 key=lambda m:tuple(m['quality'][k] for k in ('score','reliable_coverage','usage','fill')))
        assert len(chosen['comparison'])==4
        assert chosen['recommended']==best['method']
        assert chosen['groups']==best['groups']
        assert chosen['pending']==best['pending']
        assert client.get(best['groups'][0]['url']).status_code==200
        ce=submit(grid,ce_only=True)
        assert [m['method'] for m in ce['comparison']]==['soft','fusion']
        output=api.JOBS/ce['id']/'output'
        assert not any((output/key).exists() for key in ('pixel','cnn'))
        winner=next(m for m in ce['comparison'] if m['method']==ce['recommended'])
        assert ce['groups']==winner['groups'] and client.get(ce['groups'][0]['url']).status_code==200
        metrics=client.get('/api/jobs/'+ce['id']+'/algorithm-metrics').json()
        assert [m['method'] for m in metrics['methods']]==['soft','fusion']
        assert set(metrics['history']) <= {'soft','fusion'}
        assert ce['recommended'] in {'soft','fusion'}
        assert client.get('/api/jobs/'+ce['id']).json()['comparison']==ce['comparison']
        assert metrics['curves']==client.get('/api/jobs/'+chosen['id']+'/algorithm-metrics').json()['curves']
        empty=submit(grid[:1], recommend=True)
        assert empty['recommended'] is None and not empty['groups']
