<script setup lang="ts">
import {computed,ref,onActivated,onDeactivated,defineAsyncComponent} from 'vue'
import SeamInspector from './SeamInspector.vue'
import {researchChart,researchPlots} from './researchCharts'
import { useWorkbench } from './composables/workbench'
const answers=ref(true)
const LabChart=defineAsyncComponent(()=>import('./LabChart.vue'))
const { takePhoto } = useWorkbench()
type Row=Record<string,any>
const base='/api/lab'
const tabs=['数据集','实验配置','任务记录','实验分析','案例检查']
const tab=ref(0),info=ref<Row>({runs:[]}),sample=ref<Row>(),category=ref(0),error=ref(''),selected=ref(''),rows=ref<Row[]>([]),training=ref<Row>({})
const summary=computed(()=>info.value.summary)
const originalE=(c:Row)=>c?.methods?.includes('E') && (c.legacyE??true)
const run=computed(()=>info.value.runs.find((r:Row)=>r.id===selected.value))
const cfg=ref({device:"cuda",aspect:false,mode:"D1",propagation:false,count:10,seed:9137,pieces:9,sources:1,side:224,noise:0,missing:0,grid:false,mixed:false,legacyE:false,rotate:true,shuffle:true,downstream:true,save:true,methods:['A','B','C','D','E'],split:'dev'})
const schemes=['A','B','C','D','E'],colors=['#64748b','#316bcc','#168362','#d87321','#007786']
const names=['像素差贪心','CNN 贪心','全局一致性','语义反馈','通用多特征融合']
const presets=['简单','普通','中等','困难','极难','多源']
const difficulty=ref(0)
function preset(){
 const i=difficulty.value
 Object.assign(cfg.value,{pieces:[9,16,16,25,36,9][i],missing:[0,0,.1,.2,.3,0][i],noise:[0,.1,.2,.3,.3,0][i],sources:i===5?2:1,grid:i<2,mixed:false})
}
function rounded(n:number){return n%1===0.5&&Math.floor(n)%2===0?Math.floor(n):Math.round(n)}
const cutType=computed({
 get:()=>cfg.value.mixed?'mixed':cfg.value.grid?'grid':'irregular',
 set:(value:string)=>{
   cfg.value.mixed=value==='mixed'
   cfg.value.grid=value==='grid'
   if(cfg.value.mixed)cfg.value.sources=Math.max(2,cfg.value.sources)
 }
})
const count=computed(()=>cfg.value.sources*(cfg.value.pieces-rounded(cfg.value.missing*cfg.value.pieces))+rounded(cfg.value.noise*cfg.value.pieces))
const estimate=computed(()=>{
 const r=info.value.runs.find((r:Row)=>r.state==='done'&&!r.failed&&Object.keys(cfg.value).every(k=>['seed','count','split'].includes(k)||String(r.config[k])===String((cfg.value as Row)[k])))
 return r?Math.round(r.elapsed/r.done*cfg.value.count)+' 秒（同配置估算）':'暂无同配置试跑'
})
async function api(path='',post=false,data?:any){
 const res=await fetch(base+path,post?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{})
 const value=await res.json()
 if(!res.ok)throw Error(typeof value.detail==='string'?value.detail:value.detail?.[0]?.msg||'请求失败')
 return value
}
const busy=ref(false)
async function act(fn:()=>Promise<void>){
 error.value='';busy.value=true
 try{await fn()}catch(e){error.value=String(e)}finally{busy.value=false}
}
async function pick(){sample.value=await api('/sample?category='+category.value)}
async function refresh(){
 info.value=await api()
 if(!selected.value&&info.value.runs.length)selected.value=info.value.runs[0].id
 if(summary.value?.images&&!sample.value)await pick()
}
let timer:number
onActivated(()=>{void act(async()=>{await refresh();training.value=await api('/training')})
 timer=window.setInterval(()=>{if(!busy.value&&(info.value.scanning||info.value.runs.some((r:Row)=>['queued','running','paused'].includes(r.state))))void refresh().catch(e=>error.value=String(e))},2200)})
onDeactivated(()=>clearInterval(timer))
async function send(){
 const r=await fetch(base+'/image/'+sample.value!.id)
 if(!r.ok)throw Error('图片不可用')
 await takePhoto(new File([await r.blob()],sample.value!.file,{type:'image/jpeg'}))
}
async function start(){selected.value=await api('/run',true,cfg.value);await refresh();tab.value=2}
async function action(id:string,op:string){await api('/'+id+'/'+op,true);await refresh()}
const labels:Row={running:'运行中',queued:'排队中',paused:'已暂停',interrupted:'已中断',cancelled:'已取消',done:'已完成',failed:'失败'}
const metric=ref(7),all=ref(false),sort=ref('f1'),caseNo=ref(0)
async function analyze(i:number,id=selected.value){
 selected.value=id;tab.value=i;caseNo.value=0;rows.value=[]
 const list=all.value&&i===3?info.value.runs.filter((r:Row)=>r.config.split===run.value?.config.split&&
    (!r.config.methods.includes('E')||originalE(r.config)===originalE(run.value?.config))&&
    (!(metric.value>=14&&metric.value<=17)||r.config.propagation&&r.config.device===run.value?.config.device&&r.config.count===run.value?.config.count&&r.config.seed===run.value?.config.seed)):[run.value]
 for(const r of list)if(r)rows.value.push(...(await api('/results/'+r.id)).map((x:Row)=>({...x,key:r.id,c:r.config})))
}
function change(i:number){if(i>=3){all.value=false;void act(()=>analyze(i))}else tab.value=i}
const plots=['碎片数量 × 邻接精确率','干扰比例 × 正确位置率','缺失比例 × 面积恢复率','碎片数量 × 运行秒数','碎片数量 × CLIP 余弦','碎片数量 × 目标召回率','面积恢复率 × 目标召回率','算法消融 · 邻接 F1','阶段耗时（秒）','训练损失 × Epoch','验证集 PR','类别分布 · 标注数',...researchPlots]
const axes=['pieces','noise','missing','pieces','pieces','pieces','area','pieces']
const measures=['precision','position','area','seconds','cosine','yoloR','yoloR','f1']
const stages=['candidates','scoring','assembly','semantic','yolo','ocr','clip']
function values(m:string,k:string,x?:number){
 const grouped=new Map<string,number[]>()
 for(const r of rows.value){
  const v=r.methods[m]
  if(!r.c.methods.includes(m)||v?.feedback?.status==='fallback'||(x!=null&&r.c[axes[metric.value]]!==x))continue
  const n=v?.[k]??(r.error&&['precision','position','area','f1','yoloR','cosine'].includes(k)&&(!['yoloR','cosine'].includes(k)||r.c.downstream)?0:null)
  if(n==null)continue
  const id=r.ids.slice().sort().join('-')
  grouped.set(id,[...(grouped.get(id)||[]),n])
 }
 return [...grouped.values()].map(avg)
}
function avg(a:number[]){return a.reduce((s,v)=>s+v,0)/a.length}
function stats(a:number[]){
 if(!a.length)return null
 const mean=avg(a),std=Math.sqrt(avg(a.map(v=>(v-mean)**2))),s=a.slice().sort((a,b)=>a-b)
 return {mean,std,n:a.length,ci:a.length>1?1.96*std/Math.sqrt(a.length-1):null,median:(s[Math.floor((s.length-1)/2)]+s[Math.floor(s.length/2)])/2,p95:s[Math.ceil(s.length*.95)-1]}
}
const fmt=(v:any)=>typeof v==='number'?v.toFixed(3):'—'
const summaryRows=computed(()=>schemes.map(m=>({m,...stats(values(m,measures[metric.value]||'seconds'))})))
const option=computed(()=>{
 const i=metric.value,axis=axes[i],key=measures[i]
 const opt:any={animation:false,color:colors,grid:{left:12,right:22,top:62,bottom:30,containLabel:true},legend:{type:'scroll',top:5},tooltip:{trigger:'item',confine:true},xAxis:{type:'value'},yAxis:{type:'value'},series:[]}
 if(i>=12)return researchChart(opt,i,rows.value)
 if(i===11){
  const data=Object.entries(summary.value?.counts||{}).sort((a,b)=>Number(b[1])-Number(a[1]))
  opt.xAxis={type:'category',data:data.map(a=>a[0]),axisLabel:{rotate:35}}
  opt.dataZoom=[{type:'slider',startValue:0,endValue:9}]
  opt.series=[{name:'标注数',type:'bar',data:data.map(a=>a[1]),color:colors[1]}]
 }else if(i>=9){
  const t=training.value
  opt.series=[{type:'line',name:i===9?'Loss':'Precision → Y / Recall → X',data:i===9?(t.loss||[]).map((v:number,j:number)=>[j+1,v]):(t.rounds?.[t.best_epoch-1]?.pr||[]).map(([p,r]:number[])=>[r,p])}]
 }else if(i>=7){
  opt.xAxis={type:'category',data:schemes}
  opt.series=(i===7?['f1']:stages).map((k,j)=>({type:'bar',stack:'time',barMaxWidth:65,name:i===7?'F1':['候选','评分','拼装','语义','YOLO','OCR','CLIP'][j],data:schemes.map((m,t)=>({value:stats(values(m,k))?.mean??null,itemStyle:i===7?{color:colors[t]}:undefined}))}))
  if(i===8)opt.color=[...colors,'#4f9eaa','#b49253','#52609d']
 }else{
  const xs=[...new Set<number>(rows.value.map(r=>r.c[axis]))].sort((a,b)=>a-b)
  opt.xAxis.min='dataMin'
  opt.series=schemes.map(m=>({name:m,type:i===6?'scatter':'line',symbolSize:10,data:i===6?rows.value.filter(r=>r.methods[m]?.yoloR!=null&&r.methods[m].feedback?.status!=='fallback').map(r=>[r.methods[m].area,r.methods[m].yoloR]):xs.flatMap(x=>{const st=stats(values(m,key,x));return st?[[x,st.mean]]:[]})}))
 }
 return opt
})
const hasData=computed(()=>option.value.series.some((s:Row)=>s.data.some((d:any)=>Array.isArray(d)||typeof d==='number'||d?.value!=null)))
function download(json:boolean){
 const csv=metric.value>=9?['series,x,y',...option.value.series.flatMap((s:Row)=>s.data.map((v:any,i:number)=>[s.name,...(Array.isArray(v)?v:[option.value.xAxis.data[i],v])].join(',')))].join('\n'):null
 const text=json?JSON.stringify({rows:rows.value,stats:summaryRows.value,chart:option.value.series},null,2):csv??['method,n,mean,std,median,p95,ci95_half',...summaryRows.value.map(r=>[r.m,r.n,r.mean,r.std,r.median,r.p95,r.ci].join(','))].join('\n')
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text]));a.download='experiment.'+(json?'json':'csv');a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
const cases=computed(()=>rows.value.slice().sort((a,b)=>{
 const score=(r:Row)=>r.error?-Infinity:Math.min(...Object.values<Row>(r.methods).map(v=>sort.value==='errors'?-v.errors.length:v[sort.value]),1)
 return score(a)-score(b)
}))
const current=computed(()=>cases.value[caseNo.value])
const markers=computed(()=>{
 const points=new Map<number,string>()
 for(const [m,r] of Object.entries<Row>(current.value?.methods||{})){
  for(const n of [...r.errors.flat(),...r.distractors])if(!(points.get(n)||'').includes(m))points.set(n,(points.get(n)||'')+m)
 }
 return [...points.entries()]
})
const files=computed(()=>base+'/files/'+selected.value+'/'+current.value?.number+'/')
</script>
<template>
<main class="lab">
<div class="section"><h2>实验中心</h2><small>{{info.hardware?.gpu||'CPU'}} · PyTorch {{info.hardware?.torch}}</small></div>
<nav aria-label="实验模块"><button v-for="(name,i) in tabs" :key="name" :aria-current="tab===i?'page':undefined" @click="change(i)">{{name}}</button></nav>
<p v-if="error||info.message" class="error" role="alert">{{error||info.message}}</p>
<section v-if="tab===0">
<div class="line"><h3>COCO 2017 验证集</h3><b>{{info.scanning?'扫描中':summary?.complete?'完整性检查通过':summary?'存在缺失或损坏':'未初始化'}}</b>
<button :disabled="info.scanning||busy" @click="act(async()=>{await api('/scan',true);await refresh()})">{{summary?'重新扫描并校验':'初始化本地数据集'}}</button></div>
<p>{{summary?.path||'dataset/coco2017/ · 请放置 val2017.zip 和 annotations_trainval2017.zip'}}</p>
<template v-if="summary">
<div class="kpi"><div v-for="(v,k) in {'图片':summary.images.toLocaleString(),'实例标注':summary.annotations.toLocaleString(),'目标类别':Object.keys(summary.categories).length,'数据占用':(summary.bytes/2**30).toFixed(2)+' GiB'}" :key="k">{{k}}<strong>{{v}}</strong></div></div>
<div class="preview" v-if="sample">
<svg :viewBox="'0 0 '+sample.w+' '+sample.h" aria-label="COCO 原始标注" role="img">
<image :href="base+'/image/'+sample.id" :width="sample.w" :height="sample.h"/>
<g v-for="([cat,x,y,w,h],i) in sample.boxes" :key="i"><rect :x="x" :y="y" :width="w" :height="h" fill="none" stroke="#5af4fc" stroke-width="2"/><text :x="x+2" :y="y+14" font-size="14" stroke="#142a40" stroke-width="3" paint-order="stroke" fill="white">{{summary.categories[cat]}}</text></g>
</svg>
<div><h3>标注预览</h3><p>{{sample.file}} · {{sample.w}} × {{sample.h}} · {{sample.boxes.length}} 个框</p>
<div class="line"><select aria-label="目标类别" v-model="category" @change="act(pick)"><option :value="0">全部类别</option><option v-for="(n,k) in summary.categories" :key="k" :value="+k">{{n}} · {{summary.counts[n]}}</option></select><button @click="act(pick)">随机抽取</button></div>
<p>筛选依据为物体标注。加入工作台时仅复制图片，标注留在实验中心。</p>
<button class="primary" @click="act(send)">加入切片工作台</button>
<button @click="metric=11;change(3)">查看类别分布</button></div></div>
</template></section>
<section v-if="tab===1">
<h3>COCO 2017 · 按需生成碎片</h3>
<form @submit.prevent="act(start)">
<div class="fields">
<label>运行设备<select v-model="cfg.device"><option value="auto">自动</option><option value="cpu">CPU</option><option value="cuda">CUDA 优先</option></select></label>
<label>语义反馈<select v-model="cfg.mode"><option value="legacy">旧搜索</option><option value="D0">D0 无语义</option><option value="D1">D1 CLIP</option><option value="D2">D2 局部接缝</option></select></label>
<label>数据分区<select v-model="cfg.split"><option value="dev">开发校准集</option><option value="final">最终评测集</option></select></label>
<label>样本数<input type="number" v-model="cfg.count" min="1" max="5000" list="sizes" required/><datalist id="sizes"><option v-for="n in [10,50,200,500]" :key="n">{{n}}</option></datalist></label>
<label>随机种子<input type="number" min="0" v-model="cfg.seed" required/></label>
<label>难度预设<select v-model="difficulty" @change="preset"><option v-for="(s,i) in presets" :key="i" :value="i">{{s}}</option></select></label>
<label>切割方式<select v-model="cutType"><option value="irregular">不规则</option><option value="grid">规则</option><option value="mixed">混合（按来源交替）</option></select></label>
<label>每图碎片数<select v-model="cfg.pieces"><option v-for="n in [9,16,25,36,49,64]" :key="n" :value="n">{{n}}</option></select></label>
<label>每组来源数<input type="number" :min="cfg.mixed?2:1" max="3" required v-model="cfg.sources"/></label>
<label>边长（px）<input type="number" min="160" max="640" required v-model="cfg.side"/></label>
<label>缺失比例（0–0.8）<input type="number" min="0" max=".8" step=".01" required v-model="cfg.missing"/></label>
<label>干扰比例（0–1）<input type="number" min="0" max="1" step=".01" required v-model="cfg.noise"/></label>
</div>
<div class="line"><label v-for="(m,i) in schemes" :key="m" :style="{color:colors[i]}"><input type="checkbox" v-model="cfg.methods" :value="m"/> {{m}} · {{names[i]}}</label></div>
<label v-if="cfg.methods.includes('E')"><input type="checkbox" v-model="cfg.legacyE"> 使用原 E 基线（仅规则矩形）</label>
<div class="line"><label><input type="checkbox" v-model="cfg.aspect"> 保持宽高比</label><label><input type="checkbox" v-model="cfg.propagation" @change="cfg.downstream=true"> R0–R3 离线分析</label><label><input type="checkbox" v-model="cfg.rotate"> 随机旋转</label><label><input type="checkbox" v-model="cfg.shuffle"> 打乱顺序</label><label><input type="checkbox" v-model="cfg.downstream" :disabled="cfg.propagation"> 下游识别</label><label><input type="checkbox" v-model="cfg.save"> 保存结果图</label></div>
<p :class="{error:count>64}">每组 {{count}} / 64 片 {{count>64?'超过上限':''}} · 共 {{cfg.count*cfg.methods.length}} 次拼装 · {{estimate}}</p>
<button class="primary" :disabled="!summary?.complete||count>64||!cfg.methods.length||busy">启动实验</button>
</form></section>
<section v-if="tab===2"><div class="section"><h3>实验历史</h3><button @click="act(refresh)">刷新</button></div>
<p v-if="!info.runs.length">暂无任务，请先配置实验。</p>
<article v-for="r in info.runs" :key="r.id"><div class="line"><strong>{{r.id}}</strong><b>{{labels[r.state]}}</b>{{r.config.side}} px · {{r.config.pieces}} 片 · {{r.config.methods.join(' / ')}} · {{r.config.split}} · {{r.config.mixed?'混合':r.config.grid?'规则':'不规则'}} {{r.config.methods.includes('D')?r.config.mode:''}} {{originalE(r.config)?'原 E 基线':''}}</div>
<progress :value="r.done||0" :max="r.config.count"></progress>
<p>已处理 {{r.done||0}} / {{r.config.count}} · 失败 {{r.failed||0}} · {{r.method}} {{r.current?.join(' / ')}} · 用时 {{Math.round(r.elapsed||0)}} 秒 <span v-if="r.state==='running'&&r.done"> · 预计剩余 {{Math.round(r.elapsed/r.done*(r.total-r.done))}} 秒</span></p>
<p v-if="r.hardware?.gpu">{{r.hardware.gpu}} · 启动时可用 {{fmt(r.hardware.memory[0]/2**30)}} GiB</p>
<div class="line"><button v-if="r.state==='running'" @click="act(()=>action(r.id,'pause'))">暂停</button>
<button v-if="['paused','interrupted'].includes(r.state)" @click="act(()=>action(r.id,'resume'))">继续</button>
<button v-if="!['done','failed','cancelled'].includes(r.state)" @click="act(()=>action(r.id,'cancel'))">取消</button>
<button :disabled="!r.done" @click="metric=7;all=false;act(()=>analyze(3,r.id))">分析结果</button><button :disabled="!r.done" @click="act(()=>analyze(4,r.id))">检查案例</button></div>
</article></section>
<section v-if="tab>=3">
<div class="line"><select aria-label="选择实验" v-model="selected" @change="change(tab)"><option v-for="r in info.runs" :key="r.id" :value="r.id">{{r.id}} · {{r.config.count}} 组</option></select>
<template v-if="tab===3"><select v-model="metric" aria-label="图表指标"><option v-for="(title,i) in plots" :key="i" :value="i">{{title}}</option></select>
<label v-if="metric<9||metric>=12"><input type="checkbox" v-model="all" @change="act(()=>analyze(3))"/> 合并同分区历史</label></template></div>
<template v-if="tab===3">
<h3>{{plots[metric]}}</h3>
<p v-if="metric>=12">已载入 {{rows.length}} 组 · 按来源组合聚合，排除不可用值和降级数据。{{metric>=14&&metric<=17?'选择 sizes 系列，合并同分区历史查看多个分辨率。':''}}</p>
<template v-if="hasData">
<LabChart :option="option"/>
<template v-if="metric<9"><p>按原图组合分组，均值 ± 近似 95% 置信区间。降级结果排除。{{metric===8?'下表为含识别总时间。':''}}</p>
<div class="scroll"><table><thead><tr><th>算法</th><th>样本数</th><th>均值 ± CI</th><th>中位数</th><th>标准差</th><th>P95</th></tr></thead>
<tbody><tr v-for="(r,i) in summaryRows" :key="r.m"><td :style="{color:colors[i]}">{{r.m}}</td><td>{{r.n||0}}</td><td>{{fmt(r.mean)}} ± {{fmt(r.ci)}}</td><td>{{fmt(r.median)}}</td><td>{{fmt(r.std)}}</td><td>{{fmt(r.p95)}}</td></tr></tbody></table></div></template>
<div class="line"><button @click="download(false)">导出 CSV</button><button @click="download(true)">导出 JSON</button></div>
</template><p v-else>暂无对应实测数据。</p></template>
<template v-else-if="current">
<div class="line"><select v-model="sort" aria-label="排序" @change="caseNo=0"><option value="f1">邻接 F1 从低到高</option><option value="position">位置恢复率从低到高</option><option value="errors">错误连接最多</option></select><select v-model="caseNo" aria-label="样本"><option v-for="(v,i) in cases" :key="i" :value="i">{{v.ids.join(' / ')}}</option></select></div>
<SeamInspector v-if="run.config.save&&Object.values<Row>(current.methods).some(r=>r.layers)" :key="files" :files="files" :sample="current" :answers="answers" @toggle="answers=!answers"/>
<template v-if="answers||!run.config.save||!Object.values<Row>(current.methods).some(r=>r.layers)">
<p>缺失碎片 {{JSON.stringify(current.missing)}} · 橙框标出错接或误接纳的输入编号及算法 · {{current.error||'离线原图与输入碎片'}}</p>
<div class="images"><img v-for="id in current.ids" :key="id" :src="base+'/image/'+id" alt="离线原图"/><svg v-if="run.config.save&&!current.error" :viewBox="'0 0 624 '+104*Math.ceil((current.c.sources*(current.c.pieces-rounded(current.c.missing*current.c.pieces))+rounded(current.c.noise*current.c.pieces))/6)" role="img" aria-label="输入碎片和错接编号">
<image :href="files+'input.jpg'" width="624" height="100%"/>
<g v-for="[n,methods] in markers" :key="n" :transform="'translate('+104*(n%6)+' '+104*Math.floor(n/6)+')'"><rect width="102" height="102" stroke="#ff9f43" fill="none" stroke-width="3"/><text x="4" y="23" fill="white" stroke="#152033" stroke-width="4" paint-order="stroke" font-size="22">{{n}} {{methods}}</text></g></svg></div>
<div class="images"><div v-for="(r,m) in current.methods" :key="m"><h3>{{m}} · 几何 F1 {{fmt(r.geometryF1)}}</h3>
<p v-if="r.feedback?.status==='fallback'">已降级到 C</p>
<p v-if="!r.outputs">没有输出</p><p v-else-if="!run.config.save">未保存结果图</p>
<template v-else-if="!r.layers"><img v-for="n in r.groups" :key="n" :src="files+m+'group_'+String(n).padStart(3,'0')+'.png'" alt="重建结果"/></template>
<p>错接 {{JSON.stringify(r.errors)}}<br/>干扰接纳 {{JSON.stringify(r.distractors)}}</p>
<p v-for="(z,i) in r.reports" :key="i">YOLO · {{z.yolo.value?.map((v:Row)=>v.label).join('、')||z.yolo.error||'无'}}<br/>CLIP · {{z.clip.value?.label||z.clip.error}}</p>
<details><summary>全部指标</summary><pre>{{JSON.stringify(r,null,2)}}</pre></details>
</div></div></template>
</template><p v-else>暂无可检查的样本。</p></section>
</main>
</template>
<style scoped>
.lab{max-width:1180px;margin:26px auto;padding:0 22px 45px;font-variant-numeric:tabular-nums}
.lab h2{font-size:23px;white-space:nowrap}.lab>.section{gap:16px}.lab>.section small{text-align:right}.lab h3{font-size:16px;margin:8px 0}.lab p,.lab small{color:var(--muted);overflow-wrap:anywhere}.lab .error{color:#b52d30}
nav,.line{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin:15px 0}
nav{border-bottom:1px solid var(--line);gap:24px}nav button{background:none;border:0;border-radius:0;padding:10px 0;color:var(--muted)}
nav [aria-current]{color:var(--accent);box-shadow:inset 0 -2px var(--accent)}
section{background:white;padding:24px;border:1px solid var(--line);border-radius:9px}
b{color:#187953;font-weight:500}.line h3{margin-right:auto}
.kpi,.images,.fields{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:18px;margin:20px 0}
.kpi{padding:20px 0;border-block:1px solid var(--line);color:var(--muted)}
strong{display:block;color:var(--ink)}.kpi strong{font-size:24px}
.preview{display:grid;grid-template-columns:1.4fr 1fr;align-items:center;gap:32px}.preview svg{width:100%;height:340px;background:#f1f4f8;border-radius:6px}.preview button{margin:8px 0}
.fields label{display:grid;gap:6px}select,input[type=number]{max-width:100%;min-width:0;border:1px solid var(--line);border-radius:6px;padding:8px;background:white;color:var(--ink)}
article{padding:12px 0;border-top:1px solid var(--line)}progress{width:100%;accent-color:var(--accent)}
.images svg{width:100%;max-height:320px}.images img{width:100%;height:180px;object-fit:contain;background:#f4f6f9}.images>*{min-width:0}
pre{overflow:auto;max-height:340px}summary{cursor:pointer;color:var(--accent)}.scroll{overflow:auto}
table{width:100%;text-align:left;white-space:nowrap;border-collapse:collapse}td,th{border-bottom:1px solid var(--line);padding:10px}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@media(max-width:820px){.fields,.images,.kpi{grid-template-columns:repeat(2,minmax(0,1fr))}.preview{grid-template-columns:1fr;gap:12px}.preview svg{height:240px}}
@media(max-width:580px){.lab{padding:0 10px;margin:16px auto}.lab h2{font-size:18px}.lab small{font-size:11px}.lab>.section{align-items:flex-start;flex-direction:column;gap:3px}.lab>.section small{text-align:left}section{padding:14px}nav{gap:10px}nav button{font-size:12px}.line{gap:8px}.fields{grid-template-columns:1fr}.images img{height:125px}.kpi strong{font-size:20px}}
</style>
