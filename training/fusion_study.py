"""Matched regular, irregular and mixed COCO experiments, with legacy E as control."""
import sys
from training.experiments import Config, HOME, atomic, read, run

def study(legacy):
    for mode in ('grid','irregular','mixed'):
        name=('controlE_' if legacy else 'fusion_')+mode
        root=HOME/name
        root.mkdir(exist_ok=True,parents=True)
        cfg=Config(count=3,sources=2,pieces=9,seed=9137,grid=mode=='grid',mixed=mode=='mixed',
                   methods=['E'] if legacy else list('ABCE'),downstream=False,device='cpu')
        config=dict(cfg.model_dump(),legacyE=legacy)
        if (root/'config.json').exists():
            assert read(root/'config.json')==config
        else:atomic(root/'config.json',config)
        run(root)
        print(name,read(root/'status.json')['failed'],flush=True)

if __name__=='__main__':study('--legacy' in sys.argv)
