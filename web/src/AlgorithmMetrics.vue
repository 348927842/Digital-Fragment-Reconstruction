<script setup lang="ts">
import { computed,ref,watch } from 'vue'
import MetricCurve,{type ChartSeries} from './MetricCurve.vue'
const props=defineProps<{jobId:string; cuts?:{cut:string}[]}>()
type PR={threshold:number;tp:number;accepted:number;recall:number|null;precision:number|null}
type Top={k:number;hits:number;rate:number}
type Response={category:string;counts:{fragments:number;targets:number|null;target_pixels:number|null};candidates:number|null;extraction:number|null;
  methods:{method:string;timing:{scoring:number;assembly:number;threshold:number};metrics?:{adj:number;area:number}|null;outputs:number;pending:number}[];
  history:Record<string,{candidate:number;pair:string[];score?:number}[]>;
  curves:{queries:number;positives:number;candidates:number;covered:number;edges:number;series:Record<string,{top:Top[];pr:PR[];deployment:PR}>}|null}
const expanded=ref(false)
const cut=ref('grid')
const data=ref<Response>()
const loading=ref(false)
const error=ref('')
const scorer=ref('pixel')
const offset=ref(0)
const logs=ref('soft')
const scheme:Record<string,string>={pixel:'A · 像素贪心',cnn:'B · CNN 贪心',soft:'C · CNN 一致性',fusion:'E · 多特征融合'}
const assignments=[{key:'pixel',name:'像素差',color:'#b15d23',dashed:true},{key:'cnn',name:'CNN',color:'#4263eb',dashed:false}]
const percent=(x:number|null)=>x===null?'—':(x*100).toFixed(1)+'%'
const seconds=(x:number|null)=>x===null?'—':x.toFixed(4)+' 秒'
let sequence=0
async function load(){
  if(!expanded.value)return
  const request=++sequence
  loading.value=true;error.value='';data.value=undefined;offset.value=0
  try {
    const r=await fetch('/api/jobs/'+props.jobId+'/algorithm-metrics'+(props.cuts?'?cut='+cut.value:''))
    if(!r.ok){const e=await r.json().catch(()=>({}));throw Error(e.detail??'请求失败。')}
    const payload:Response=await r.json()
    if(request===sequence)data.value=payload
  }catch(e){if(request===sequence)error.value=e instanceof Error?e.message:String(e)}
  finally{if(request===sequence)loading.value=false}
}
watch([()=>props.jobId,cut,expanded],load)
watch(scorer,()=>offset.value=0)
const curves=computed(()=>data.value?.curves)
const xMax=computed(()=>Math.max(1,...assignments.map(s=>curves.value?.series[s.key]?.top.length??0)))
function describePR(p:PR){return `阈值 ${p.threshold.toPrecision(6)} · 精确率 ${percent(p.precision)} · 召回率 ${percent(p.recall)} · ${p.tp}/${p.accepted} 通过项正确`}
const top=computed<ChartSeries[]>(()=>assignments.map(s=>({...s,points:(curves.value?.series[s.key]?.top??[]).map(p=>({x:p.k,y:p.rate,detail:`K=${p.k} · ${percent(p.rate)} · ${p.hits}/${curves.value?.queries} 查询`}))})))
const pr=computed<ChartSeries[]>(()=>assignments.map(s=>{
  const series=curves.value?.series[s.key]
  const point=(p:PR)=>p.recall!==null&&p.precision!==null?{x:p.recall,y:p.precision,detail:describePR(p)}:undefined
  return {...s,points:(series?.pr??[]).flatMap(p=>{const v=point(p);return v?[v]:[]}),marker:series?point(series.deployment):undefined}
}))
const table=computed(()=>curves.value?.series[scorer.value])
</script>

<template>
<details open class="algorithm-metrics" @toggle="expanded=($event.target as HTMLDetailsElement).open">
  <summary>算法指标</summary>
  <div v-if="cuts" class="metric-cut">
    <button :aria-pressed="cut==='grid'" :class="{selected:cut==='grid'}" @click="cut='grid'">规则切片</button>
    <button :aria-pressed="cut==='irregular'" :class="{selected:cut==='irregular'}" @click="cut='irregular'">不规则切片</button>
  </div>
  <p v-if="loading" role="status">正在读取实测指标…</p>
  <p v-else-if="error" class="message error" role="alert">{{error}} <button @click="load">重试</button></p>
  <template v-else-if="data">
    <p class="metric-context">{{data.category}} · 1 次任务 · {{data.counts.fragments}} 片<template v-if="data.counts.targets!==null"> · {{data.counts.targets}} 张真值原图</template> · {{data.candidates ?? '—'}} 个候选</p>
    <template v-if="curves">
      <p class="muted">候选覆盖 {{curves.edges?percent(curves.covered/curves.edges):'—'}}（{{curves.covered}} / {{curves.edges}} 条真值邻接） · {{curves.queries}} 个有效查询 · {{curves.positives}} 个正确候选</p>
      <template v-if="assignments.every(s=>data?.methods.some(m=>m.method===s.key))">
      <div class="metric-legend"><span v-for="s in assignments" :key="s.key"><i :style="{borderColor:s.color,borderTopStyle:s.dashed?'dashed':'solid'}"></i>{{s.name}}</span></div>
      <div class="metric-chart-grid">
        <MetricCurve v-if="curves.queries" title="Top-K 接缝命中" x-label="候选名次 K" y-label="命中率" :x-max="xMax" :percent-x="false" :series="top"/>
        <p v-else class="message">没有含正确候选的查询，无法计算 Top-K。</p>
        <MetricCurve v-if="curves.positives" title="精确率–召回率（PR）" x-label="召回率" y-label="精确率" :x-max="1" :percent-x="true" :series="pr"/>
        <p v-else class="message">没有正确候选，无法绘制 PR 曲线。</p>
      </div>
      <p class="muted">Top-K 分母为含正确候选的局部查询。PR 对全部候选扫描阈值，空心点为部署阈值。</p>
      <details class="metric-tables">
        <summary>查看曲线数据表</summary>
        <label>评分 <select v-model="scorer"><option value="pixel">像素差</option><option value="cnn">CNN</option></select></label>
        <p v-if="table" class="muted">部署点：{{describePR(table.deployment)}}</p>
        <div v-if="table?.top.length" class="metric-table-scroll top-table">
          <table><caption>Top-K · {{curves.queries}} 个查询</caption><thead><tr><th>K</th><th>命中数</th><th>命中率</th></tr></thead>
          <tbody><tr v-for="p in table.top" :key="p.k"><td>{{p.k}}</td><td>{{p.hits}}</td><td>{{percent(p.rate)}}</td></tr></tbody></table>
        </div>
        <template v-if="table?.pr.length">
          <div class="metric-table-scroll"><table><caption>PR · {{curves.candidates}} 个候选</caption>
            <thead><tr><th>阈值</th><th>精确率</th><th>召回率</th><th>正确 / 通过</th></tr></thead>
            <tbody><tr v-for="p in table.pr.slice(offset,offset+20)" :key="p.threshold">
              <td>{{p.threshold.toPrecision(6)}}</td><td>{{percent(p.precision)}}</td><td>{{percent(p.recall)}}</td><td>{{p.tp}} / {{p.accepted}}</td>
            </tr></tbody>
          </table></div>
          <div class="metric-pages"><button :disabled="!offset" @click="offset-=20">上一页</button><span>{{offset+1}}–{{Math.min(offset+20,table.pr.length)}} / {{table.pr.length}}</span><button :disabled="offset+20>=table.pr.length" @click="offset+=20">下一页</button></div>
        </template>
      </details>
      </template>
      <h3 class="metric-heading">整图重建指标</h3>
      <p class="muted">邻接分母 {{curves.edges}} 条真值边。面积分母 {{data.counts.target_pixels?.toLocaleString('zh-CN')}} 个原图像素。</p>
      <div class="metric-legend"><span><i class="adj-key"></i>正确邻接率</span><span><i class="area-key"></i>真实恢复面积</span></div>
      <div class="metric-bars">
        <div v-for="m in data.methods" :key="m.method">
          <strong>{{scheme[m.method]}}</strong>
          <template v-for="(key,index) in (['adj','area'] as const)" :key="key">
            <div v-if="m.metrics" class="metric-bar-row" :title="(index?'真实恢复面积 ':'正确邻接率 ')+percent(m.metrics[key])">
              <div class="metric-track"><div :class="index?'area-fill':'adj-fill'" :style="{width:m.metrics[key]*100+'%'}"></div></div>
              <span>{{percent(m.metrics[key])}}</span>
            </div>
          </template>
        </div>
      </div>
    </template>
    <p v-else class="message">此任务没有真值，只显示可直接观测的指标。</p>
    <h3 class="metric-heading">耗时与输出</h3>
    <p class="muted">候选提取与对齐 {{seconds(data.extraction)}}。<template v-if="data.methods.some(m=>m.method==='cnn')">B、C 共用 CNN 评分。</template>E 的曲线匹配复用轮廓候选和 CNN 分数，网格分支单独评分。</p>
    <div class="metric-table-scroll"><table><thead><tr><th>方案</th><th>评分</th><th>拼装</th><th>正式输出</th><th>待定</th><th v-if="curves">正确邻接</th><th v-if="curves">恢复面积</th></tr></thead>
      <tbody><tr v-for="m in data.methods" :key="m.method"><th scope="row">{{scheme[m.method]}}</th><td>{{seconds(m.timing.scoring)}}{{m.method==='soft'&&data.methods.some(row=>row.method==='cnn')?'（共享）':''}}</td><td>{{seconds(m.timing.assembly)}}</td><td>{{m.outputs?m.outputs+' 幅':'无正式输出'}}</td><td>{{m.pending}} 片</td><td v-if="curves">{{percent(m.metrics?.adj??null)}}</td><td v-if="curves">{{percent(m.metrics?.area??null)}}</td></tr></tbody>
    </table></div>
    <details v-if="Object.values(data.history).some(x=>x.length)">
      <summary>逐步合并记录</summary>
      <label>方案 <select v-model="logs"><option v-for="m in data.methods" :key="m.method" :value="m.method">{{scheme[m.method]}}</option></select></label>
      <ol><li v-for="row in data.history[logs]" :key="row.candidate">{{row.score!=null?'融合分 '+row.score.toFixed(3):'姿态 #'+row.candidate}} · {{row.pair.join(' ↔ ')}}</li></ol>
      <p v-if="!data.history[logs]?.length">没有记录到合并步骤。</p>
    </details>
  </template>
</details>
</template>
