"""Isolated Web worker. CLI training remains usable without the monitor."""
import json, time, sys, traceback
from pathlib import Path
from types import SimpleNamespace
import torch
from training.train import train, calibrate, validation
from backend.reconstruction import MODEL, load, model_digest, comparison_thresholds
from backend.training_center import HOME, ROOT, atomic, read


class Stopped(Exception):
    pass


class Monitor:
    def __init__(self, folder, resume):
        self.folder=folder
        self.resume=resume
        self.state=dict(state='loading',rounds=[],logs=[])
        if resume:self.state.update(read(folder/"status.json",{}))
        self.last=0
        self.begin=None

    def emit(self,msg='',**fields):
        self.state.update(fields)
        if msg:
            self.state['logs']=(self.state['logs']+[time.strftime('%H:%M:%S')+'  '+msg])[-100:]
        atomic(self.folder/'status.json',self.state)

    def save(self,data,name='checkpoint.pt'):
        tmp=self.folder/(name+'.tmp')
        torch.save(data,tmp)
        tmp.replace(self.folder/name)

    def snapshot(self,data):
        self.save(data,'best.pt')

    def ready(self,d,amp,rounds,count):
        self.count=count
        if rounds:self.state["best"]=max(rounds,key=lambda r:r["f05"])["epoch"]
        self.begin=None
        self.state['rounds']=[{k:v for k,v in r.items() if k!='pr'} for r in rounds]
        name=torch.cuda.get_device_name() if d.type=='cuda' else 'CPU'
        self.emit(f'{name} · {count} 候选 · AMP {"开启" if amp else "关闭"}',
                  device=str(d),amp=amp,name=name,state='running')

    def control(self,epoch,step,total,checkpoint):
        cmd=self.folder/'control'
        action=read(cmd,'run')
        pause=0
        if action in ('pause','stop'):
            checkpoint()
            if action=='pause':
                self.emit('断点已保存，训练暂停',state='paused')
                mark=time.monotonic()
                while action=='pause':
                    time.sleep(.2)
                    action=read(cmd,'run')
                pause=time.monotonic()-mark
                if self.begin:self.begin+=pause
            if action=='stop':raise Stopped
            self.emit('继续训练',state='running')
        now=time.monotonic()
        done=epoch+step/self.count
        if self.begin is None:self.begin,self.initial=now,done
        if now-self.last>.35 or step==0:
            self.last=now
            eta=(now-self.begin)*(self.epochs-done)/(done-self.initial) if done>self.initial else None
            self.emit(epoch=epoch+1,progress=done/self.epochs,eta=eta,
                      batchLoss=total/step if step else None,processed=step,count=self.count)
        return pause

    def epoch(self,row,best):
        self.state['rounds'].append({k:v for k,v in row.items() if k!='pr'})
        self.emit(f"第 {row['epoch']} 轮 · Loss {row['loss']:.5f} · F1 {row['f1']:.4f} · 最佳第 {best['epoch']} 轮",
                  best=best['epoch'],progress=row['epoch']/self.epochs)


def validate_model(folder,a,m):
    from training.comparison import calibrate_thresholds
    m.emit('验证集校准与对比阈值计算',state='calibrating')
    path=folder/'deployment.pt'
    if not path.exists():calibrate(a)
    if not path.with_suffix('.comparison.json').exists():
        calibrate_thresholds(path,folder/'threshold-validation')
    comparison_thresholds(path)
    net,ck=load(path,'cpu')
    metrics=validation(net,a.root,'cpu')
    if abs(metrics['threshold']-ck['cnn'])>1e-3 or not metrics['covered_queries'] or metrics['f1']<=0:
        raise ValueError('Invalid validation')
    atomic(folder/'verified.json',dict(digest=model_digest(path),metrics=metrics))
    m.emit('校准与验证完成，等待手动启用',state='done')


def main(key,action):
    folder=HOME/key
    m=Monitor(folder,action=='restore')
    try:
        cfg=read(folder/'config.json',dict(dataset='seams5000',epochs=1))
        m.epochs=cfg['epochs']
        a=SimpleNamespace(**cfg,root=ROOT/'dataset'/cfg['dataset'],output=folder,template=MODEL)
        if action=='calibrate':
            m.state=read(folder/'status.json',m.state)
            a.device='cpu'
            validate_model(folder,a,m)
            return
        m.emit('读取训练集和断点' if m.resume else '读取训练集并构建困难负样本对')
        train(a,m)
        m.emit('训练完成，已保存最佳权重',state='done',progress=1,eta=0)
    except Stopped:
        m.emit('已停止，可从断点恢复',state='stopped',eta=None)
    except Exception as exc:
        traceback.print_exc()
        reason='显存不足，请减小批量' if isinstance(exc,torch.cuda.OutOfMemoryError) else '任务失败，请检查数据、设备及本地日志'
        m.emit(reason,state='failed',error=reason,eta=None)
        raise


if __name__=='__main__':main(*sys.argv[1:])
