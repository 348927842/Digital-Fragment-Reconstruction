"""Aggregate only completed matched trials, with per-case evidence."""
from training.experiments import HOME, read, atomic
import numpy as np
from pathlib import Path

def summarize():
    report=[]
    for mode in ('grid','irregular','mixed'):
        for k in range(3):
            base=HOME/('controlE_'+mode)/str(k)
            run=HOME/('fusion_'+mode)/str(k)
            for file in ('truth.json','input.jpg','masks.npz'):
                if file.endswith('npz'):
                    assert np.array_equal(np.load(run/file)['masks'],np.load(base/file)['masks'])
                else:assert (run/file).read_bytes()==(base/file).read_bytes()
            data=read(run/'result.json')
            methods=dict(data['methods'],old=read(base/'result.json')['methods']['E'])
            meta=read(run/'truth.json')['pieces']
            for m,r in methods.items():
                key='E' if m=='old' else m
                folder=base if m=='old' else run
                images=[str((folder/f'{key}group_{g:03}.png').relative_to(HOME.parent.parent)).replace(chr(92),'/') for g in r['groups']]
                contacts=[c for l in r['layers'] for c in l['contacts'] if not c.get('missing')]
                cross=sum(meta[c['pair'][0]]['source']!=meta[c['pair'][1]]['source'] for c in contacts)
                report.append(dict(mode=mode,sample=k,ids=data['ids'],method=m,images=images,
                    total=len(contacts),wrong=len(r['wrongContacts']),cross=cross,
                    area=r['area'],position=r['position'],f1=r['geometryF1'],seconds=r['seconds']))
    atomic(HOME.parent/'fusion-summary.json',report)
    with open(HOME.parent.parent/'docs/fusion-study.md','w',encoding='utf8') as f:
        print("""# E 通用多特征融合实验

CPU，2 个 PyTorch 线程，开发分区，每张 224×224、9 片。每批 2 张图，种子 9137、9138、9139，连续随机旋转并打乱。三个场景复用相同图对，混合时第一张规则、第二张不规则。各场景中原 E 与新实验的输入预览、切片掩膜及位姿标注一致。原 E 是原网格算法。四张图参加过前期网格校准，不视为独立测试集。

位置准确率采用一对一组件配对后的正确定位片数占比。恢复率按正确定位碎片的面积加权。两者及几何 F1、耗时按三批算术平均。错接率为错误物理接触数 / 全部输出物理接触数，跨图接触是其中的子集。无输出不定义错接率。耗时包括候选检索、评分与拼装，不含读写导出、加载和下游识别。E 的规则分支单独计时，曲线分支计入共享候选与 CNN 耗时。各方法时间不可相加作为任务墙钟时间。

|切片|算法|位置准确率|面积恢复率|几何 F1|错接率|跨图接触|秒|
|---|---|---|---|---|---|---|---|""",file=f)
        for mode in ('grid','irregular','mixed'):
            for m in ('A','B','C','old','E'):
                part=[r for r in report if r['mode']==mode and r['method']==m]
                def mean(k):return np.mean([r[k] for r in part])
                total=sum(r['total'] for r in part)
                wrong=sum(r['wrong'] for r in part)
                rate=f'{wrong}/{total} ({wrong/total:.1%})' if total else '无输出'
                line=f"|{mode}|{m}|{mean('position'):.2%}|{mean('area'):.2%}|{mean('f1'):.2%}|{rate}|{sum(r['cross'] for r in part)}|{mean('seconds'):.3f}|"
                print(line)
                print(line,file=f)
        print('\n## 每批实测图片\n',file=f)
        for r in report:
            links=' '.join(f'[图 {i+1}](../{s})' for i,s in enumerate(r['images']))
            print(f"- {r['mode']} · {r['ids']} · {r['method']} · {links or '无输出'}",file=f)
        print('\n复现依次运行 `python -m training.fusion_study --legacy`、`python -m training.fusion_study`、`python -m training.fusion_report`。已有结果会跳过。',file=f)

if __name__=='__main__':summarize()
