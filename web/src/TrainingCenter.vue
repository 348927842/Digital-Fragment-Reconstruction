<script setup lang="ts">
import {ref,computed,onMounted,onUnmounted} from 'vue'
import {Play,Activity,Download,RotateCcw,ChartLine} from 'lucide-vue-next'
import LabChart from './LabChart.vue'
type Row=Record<string,any>
const base='/api/trainer'
const tabs=['训练工作台','模型管理','训练历史']
const fields:Record<string,string>={loss:'Loss',precision:'Precision',recall:'Recall',f1:'F1',first:'首选命中率',hard_false_accept:'困难负样本误接纳率'}
const labels:Record<string,string>={queued:'排队中',loading:'加载数据',running:'训练中',paused:'已暂停',stopped:'已停止',done:'已完成',failed:'失败',interrupted:'进程中断',calibrating:'校准中'}
const info=ref<Row>({tasks:[],datasets:[],history:[]})
const tab=ref(0),key=ref(''),compare=ref(''),metric=ref('loss'),error=ref(''),pending=ref(false)
const cfg=ref({dataset:'seams5000',epochs:30,batch:1024,lr:.001,patience:7,seed:42,amp:true,device:'cuda'})
const task=computed<Row>(()=>info.value.tasks.find((t:Row)=>t.key===key.value)||{})
const gpu=computed<Row>(()=>info.value.gpu||{})
const last=computed(()=>task.value.rounds?.at(-1))
const fmt=(x:any)=>typeof x==='number'?x.toFixed(4):'—'
const pct=(x:any)=>typeof x==='number'?(x*100).toFixed(1)+'%':'—'
const best=(t:Row)=>t.rounds?.find((r:Row)=>r.epoch===t.best)
const duration=(x:number)=>Number.isFinite(x)?Math.floor(x/60)+' 分 '+Math.floor(x%60)+' 秒':'估算中'
let timer:number,serial=0
async function refresh(){
 const id=++serial
 const response=await fetch(base)
 if(!response.ok)throw Error('训练服务暂时不可用')
 const data=await response.json()
 if(id!==serial)return
 info.value=data
 if(!key.value)key.value=(data.tasks.find((t:Row)=>t.live)||data.tasks[0])?.key||''
 if(!data.datasets.includes(cfg.value.dataset))cfg.value.dataset=data.datasets[0]||''
}
async function act(path:string,data?:Row){
 if(pending.value)return
 pending.value=true;error.value=''
 try{
  const r=await fetch(base+path,{method:'POST',headers:{'Content-Type':'application/json'},body:data?JSON.stringify(data):undefined})
  const result=await r.json()
  if(!r.ok)throw Error(typeof result.detail==='string'?result.detail:'请检查训练参数和任务状态')
  if(result.key){key.value=result.key;compare.value='';if(!path.endsWith('calibrate'))tab.value=0}
  await refresh()
 }catch(e){error.value=String(e)}finally{pending.value=false}
}
function control(action:string,t=task.value){void act('/task/'+t.key+'/'+action)}
function deploy(id:string){
 if(window.confirm(id==='rollback'?'回滚到上一个工作台模型？':'启用 '+id+'？仅影响后续工作台重建。'))void act('/deploy/'+id)
}
function show(t:Row){key.value=t.key;compare.value='';tab.value=0}
let polling=false
async function poll(){
 if(pending.value||polling)return
 polling=true
 try{await refresh()}catch(e){error.value=String(e)}finally{polling=false}
}
onMounted(()=>{void poll();timer=window.setInterval(poll,1500)})
onUnmounted(()=>clearInterval(timer))
const option=computed(()=>{
 const selected=[task.value,info.value.tasks.find((t:Row)=>t.key===compare.value)].filter((t,i)=>t?.key&&(!i||t.key!==key.value))
 return {animation:false,color:['#285ed2','#108276'],tooltip:{trigger:'axis',confine:true},
  legend:{type:'scroll',bottom:0},grid:{top:22,bottom:60,left:56,right:20},
  xAxis:{type:'value',min:1,minInterval:1,name:'Epoch',nameLocation:'center',nameGap:24},
  yAxis:{type:'value',scale:true,splitLine:{lineStyle:{color:'#e9eef5'}}},
  series:selected.map(t=>({name:t.key,type:'line',symbolSize:6,data:t.rounds.map((r:Row)=>[r.epoch,r[metric.value]])}))}
})
</script>
<template>
<main class="trainer">
<header><div><h1>模型训练中心</h1><p>接缝 CNN · 工作台模型 {{info.active||'—'}}</p></div><span class="device"><Activity :size="16"/> {{gpu.name||'未检测到 GPU'}}</span></header>
<nav><button v-for="(v,i) in tabs" :key="v" :aria-pressed="tab===i" @click="tab=i">{{v}}</button></nav>
<p v-if="error" role="alert">{{error}}</p>
<template v-if="tab===0">
<section class="summary">
<div>当前轮次<strong>{{task.epoch??task.rounds?.length??'—'}} / {{task.config?.epochs??'—'}}</strong></div>
<div>最近验证 F1<strong>{{pct(last?.f1)}}</strong></div>
<div>显存占用 · MiB<strong>{{gpu.used??'—'}} / {{gpu.total??'—'}}</strong></div>
<div>GPU 利用率<strong>{{gpu.util==null?'—':gpu.util+'%'}}</strong></div>
<div>GPU 温度<strong>{{gpu.temperature==null?'—':gpu.temperature.toFixed(1)+' °C'}}</strong></div>
</section>
<div class="workspace-grid">
<form @submit.prevent="act('/start',cfg)">
<h2>新建训练任务</h2>
<label>训练集<select required v-model="cfg.dataset"><option v-for="d in info.datasets" :key="d">{{d}}</option></select></label>
<div class="inputs">
<label>轮数 Epoch<input required type="number" min="1" max="500" v-model="cfg.epochs"></label>
<label>批量 Batch Size<input required type="number" min="2" max="4096" v-model="cfg.batch"></label>
<label>学习率<input required type="number" step="any" min="0.00000001" max="1" v-model="cfg.lr"></label>
<label>早停轮次<input required type="number" min="1" max="500" v-model="cfg.patience"></label>
<label>随机种子<input required type="number" min="0" max="4294967295" v-model="cfg.seed"></label>
<label>计算设备<select v-model="cfg.device"><option value="auto">自动选择</option><option value="cuda">GPU · CUDA</option><option value="cpu">CPU</option></select></label>
</div>
<label class="check"><input type="checkbox" v-model="cfg.amp" :disabled="cfg.device==='cpu'"> AMP 混合精度（CUDA）</label>
<button class="primary" :disabled="pending||info.busy||!cfg.dataset"><Play/>开始训练</button>
<p>{{info.busy?'当前已有任务运行，请结束后再创建。':'新权重独立保存，校准验证后手动启用。'}}</p>
</form>
<section class="chart">
<header><h2><ChartLine :size="18"/>训练曲线</h2><b role="status">{{labels[task.state]||'暂无任务'}}</b></header>
<div class="selectors"><label>当前任务<select v-model="key" @change="compare=''"><option v-for="t in info.tasks" :key="t.key">{{t.key}}</option></select></label>
<label>对比任务<select v-model="compare"><option value="">不对比</option><option v-for="t in info.tasks" :disabled="t.key===key" :key="t.key">{{t.key}}</option></select></label></div>
<div class="row">
<span>{{pct(task.progress)}} · {{task.device?.toUpperCase()||'—'}} <template v-if="task.state==='running'"> · 剩余 {{duration(task.eta)}} · 批次均值 {{fmt(task.batchLoss)}}</template><template v-else-if="task.best"> · 最佳第 {{task.best}} 轮</template></span>
<template v-if="task.live&&task.state!=='calibrating'">
<button :disabled="pending" @click="control(task.state==='paused'?'resume':'pause')">{{task.state==='paused'?'继续':'暂停'}}</button>
<button :disabled="pending" @click="control('stop')">停止</button></template>
<button v-else-if="task.checkpoint" :disabled="pending||info.busy" @click="control('restore')">断点恢复</button>
</div>
<progress :value="task.progress||0" max="1" aria-label="训练进度"/>
<div class="metrics"><button v-for="(title,m) in fields" :key="m" :aria-pressed="metric===m" @click="metric=m">{{title}}</button></div>
<LabChart v-if="last||compare" :option="option"/>
<p v-else class="empty">首轮验证完成后显示曲线</p>
<p>横轴为轮次。Loss 是训练均值，其他指标为验证集比例。最佳轮次按 F0.5 选择。</p>
</section>
</div>
<section><h2>训练日志</h2><div class="logs" role="log"><div v-for="(line,i) in [...(task.logs||[])].reverse()" :key="i">{{line}}</div>
<template v-if="!task.logs?.length">{{task.key?'此任务没有实时日志，请查看训练历史。':'等待创建训练任务'}}</template></div></section>
</template>
<section v-else-if="tab===1">
<header><h2>模型管理</h2><button :disabled="!info.history.length||pending" @click="deploy('rollback')"><RotateCcw/>回滚模型</button></header>
<p>指标来自各自验证集的最佳轮次。启用后仅影响新提交的工作台任务，离线实验仍使用固定基线。</p>
<article class="row"><strong>original · 原始模型</strong><span v-if="info.active==='original'">使用中</span>
<button v-else @click="deploy('original')">启用</button><a :href="base+'/download/original'"><Download/>下载</a></article>
<p v-if="info.baseline">历史独立测试集 · F1 {{pct(info.baseline.f1)}} · 首选 {{pct(info.baseline.top1)}}（与下方验证集分开统计）</p>
<article v-for="t in info.tasks" :key="t.key">
<div class="row"><strong>{{t.key}}</strong><b>{{info.active===t.key?'使用中':t.ready?'已校准验证':labels[t.state]}}</b>
<button v-if="t.finished&&!t.ready" :disabled="info.busy||pending" @click="control('calibrate',t)">校准并验证</button>
<button v-if="t.ready&&info.active!==t.key" :disabled="pending" @click="deploy(t.key)">启用</button>
<a v-if="t.weights" :href="base+'/download/'+t.key"><Download/>{{t.ready?'部署权重':'最佳权重'}}</a></div>
<p>{{t.config.dataset}} · 最佳第 {{t.best??'—'}} 轮 · Precision {{pct(best(t)?.precision)}} · Recall {{pct(best(t)?.recall)}} · F1 {{pct(best(t)?.f1)}} · 首选 {{pct(best(t)?.first)}} · 困难误接纳 {{pct(best(t)?.hard_false_accept)}}</p>
</article></section>
<section v-else><h2>训练历史</h2>
<article v-for="t in info.tasks" :key="t.key">
<div class="row"><strong>{{t.key}}</strong><b>{{labels[t.state]}}</b><button @click="show(t)">查看曲线</button>
<button v-if="t.checkpoint&&!t.live" :disabled="info.busy||pending" @click="control('restore',t)">断点恢复</button></div>
<p>{{t.config.dataset}} · {{t.device||t.config.device}} · {{t.rounds.length}} / {{t.config.epochs}} 轮 · 批量 {{t.config.batch}} · 学习率 {{t.config.lr}} · 早停 {{t.config.patience}} · 种子 {{t.config.seed}} · AMP {{(t.amp??t.config.amp)?'开启':'关闭'}}</p></article>
<p v-if="!info.tasks.length">暂无训练记录</p></section>
</main>
</template>
<style scoped>
.trainer{max-width:1380px;margin:auto;padding:26px 32px 48px;color:var(--ink);font-size:14px;font-variant-numeric:tabular-nums}
header,.row,.device,.check,a,nav,.metrics{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{justify-content:space-between}
h1,h2,p{margin:0}h1{font-size:23px}h2{font-size:16px}
p,.device,label,.summary,.row{font-size:13px;color:var(--muted)}
p{margin-top:6px}p[role=alert]{color:#a23427}
nav{gap:22px;border-bottom:1px solid var(--line);margin:16px 0}
nav button{background:none;border:none;border-radius:0;padding:10px 0;color:var(--muted);border-bottom:2px solid transparent}
nav [aria-pressed=true]{color:#244fbd;border-color:#315ad3;font-weight:600}
section,form{background:white;border:1px solid var(--line);border-radius:10px;padding:18px;min-width:0}
.summary{display:grid;grid-template-columns:repeat(5,1fr);gap:16px}
.summary strong{font-size:21px;display:block;color:var(--ink);margin-top:4px}
.workspace-grid{display:grid;grid-template-columns:310px minmax(0,1fr);gap:16px;margin:16px 0;align-items:start}
.inputs,.selectors{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0 12px}
label{display:block;min-width:0;margin-top:14px}
input:not([type=checkbox]),select{width:100%;min-width:0;margin-top:5px;padding:8px;border-radius:6px;border:1px solid #ccd5e0;color:var(--ink);background:white}
button:focus-visible,select:focus-visible,input:focus-visible,a:focus-visible{outline:2px solid #315ad3;outline-offset:2px}
.check{display:flex;margin:18px 0;gap:6px}form button{width:100%}
form p{text-align:center;margin-top:12px;font-size:12px}
.row{margin-top:12px} .row>span:first-child,.row strong{margin-right:auto}
.row strong{color:var(--ink);font-size:14px;overflow-wrap:anywhere}
b,a{color:#2256ad;font-size:13px}a{gap:5px}a svg{width:15px}
progress{display:block;width:100%;height:7px;accent-color:#3059cf;margin:10px 0 16px}
.metrics{gap:4px}.metrics button{font-size:12px;min-height:30px;padding:4px 8px;border-color:transparent;color:#51617a}
.metrics [aria-pressed=true]{background:var(--tint);color:#204eae}
.empty{padding:96px 0;text-align:center}
.logs{background:#f5f7fa;color:#415169;line-height:1.9;font:13px/1.9 Consolas,monospace;padding:12px;margin-top:12px;max-height:220px;overflow:auto}
article{border-top:1px solid var(--line);margin-top:18px}
@media(max-width:950px){.trainer{padding:16px}.workspace-grid{grid-template-columns:260px minmax(0,1fr)}.summary strong{font-size:17px}}
@media(max-width:760px){.trainer{padding:14px 12px}.workspace-grid{display:flex;flex-direction:column;align-items:stretch}.chart{order:-1}.summary{grid-template-columns:1fr 1fr;gap:10px}.summary div:nth-child(3){grid-column:span 2}section,form{padding:12px}.selectors{grid-template-columns:1fr}nav{gap:16px}.device{font-size:12px}.row strong{width:100%}}
</style>
