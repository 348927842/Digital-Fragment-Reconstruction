<script setup lang="ts">
import { computed, ref } from 'vue'
type Item = {url:string; title:string}
type Detection = {label:string; confidence:number; box:number[]}
const models=['yolo','clip','ocr'] as const
type Model=typeof models[number]
const labels={yolo:'目标检测',clip:'语义分类',ocr:'文字识别'}
type Timed<T> = {status:string; error?:string; device:string|null; load_seconds:number;value:T; seconds:number}
type Report = {width:number; height:number; seconds:number; results:{
  yolo?:Timed<Detection[]>; ocr?:Timed<{text:string;confidence:number}[]>
  clip?:Timed<{label:string; confidence:number|null;top3:{label:string;score:number}[]}>
}}
const dialog=ref<HTMLDialogElement>()
const selected=ref<Item>()
const items=ref<Item[]>([])
const mode=ref('auto')
const annotations=ref(true)
const loading=ref(false)
const pending=ref<Record<string,string[]>>({})
const reports=ref<Record<string,Report>>({})
const current=computed(()=>reports.value[selected.value?.url??''])
const result=computed(()=>current.value?.results)
const percent=(v:number)=>(100*v).toFixed(1)+'%'
const elapsed=(v:number)=>v.toFixed(3)+' 秒'
function objects(report:Report){
  const rows=report.results.yolo?.value
  if(!rows)return '—'
  return rows.length ? rows.map(o=>o.label+' '+percent(o.confidence)).join('、') : '未识别'
}
let request=0
async function run(batch=false,retry?:Model){
  const id=++request
  loading.value=true
  if(batch)mode.value='auto'
  const targets=batch?items.value:[selected.value!]
  const wanted=models.filter(m=>retry?m===retry:mode.value==='auto'||mode.value===m)
  for(const item of targets)pending.value[item.url]=[...wanted]
  for(const item of targets){
    for(const name of wanted){
      const url=new URL(item.url,location.origin)
      url.searchParams.set('mode',name)
      const start=performance.now()
      let data:Report
      try{
        const response=await fetch(url,{method:'POST'})
        if(!response.ok)throw Error()
        data=await response.json()
      }catch{
        data={width:0,height:0,seconds:0,results:{[name]:{status:'error',error:'请求失败，请重试。'}}}
      }
      if(id!==request)return
      const prev=reports.value[item.url]
      reports.value[item.url]={
        width:data.width||prev?.width||0,height:data.height||prev?.height||0,
        seconds:(retry||name!==wanted[0]?prev?.seconds||0:0)+(performance.now()-start)/1000,
        results:{...prev?.results,...data.results}
      }
      pending.value[item.url]=pending.value[item.url].filter(m=>m!==name)
    }
  }
  loading.value=false
}
function open(item:Item, others:Item[]){
  annotations.value=true
  selected.value=item
  items.value=others
  mode.value='auto'
  reports.value={}
  dialog.value?.showModal()
  void run()
}
defineExpose({open})
</script>

<template>
<dialog ref="dialog" class="vision" aria-label="智能识别" @close="request++;loading=false">
  <div class="section"><h2>智能识别</h2><button @click="dialog?.close()">关闭</button></div>
  <template v-if="selected">
    <p class="muted">{{selected.title}}</p>
    <div class="toolbar">
      <select aria-label="识别模型" v-model="mode" :disabled="loading" @change="reports={};run()">
        <option value="auto">自动综合识别</option><option value="yolo">YOLO 目标检测</option>
        <option value="ocr">OCR 中英文识别</option><option value="clip">CLIP 语义分类</option>
      </select>
      <button v-if="items.length" :disabled="loading" @click="run(true)">对比各方案</button>
      <button v-if="result?.yolo?.value?.length" :aria-pressed="annotations" @click="annotations=!annotations">{{annotations?'查看原图':'显示标注'}}</button>
    </div>
    <div class="analysis">
      <div class="checker frame">
        <svg v-if="current?.width" :viewBox="'0 0 '+current.width+' '+current.height" role="img" aria-label="重建图与目标位置">
          <image :href="selected.url" :width="current.width" :height="current.height"/>
          <g v-if="annotations">
            <g v-for="(d,i) in result?.yolo?.value" :key="i">
              <rect :x="d.box[0]" :y="d.box[1]" :width="d.box[2]-d.box[0]" :height="d.box[3]-d.box[1]" fill="none" stroke="#06e1ff" stroke-width="2" vector-effect="non-scaling-stroke"/>
              <text :x="d.box[0]+2" :y="d.box[1]+current.width*.045" :font-size="current.width*.04" fill="white" stroke="#152339" stroke-width="2" paint-order="stroke">{{i+1}}</text>
            </g>
          </g>
        </svg>
        <img v-else :src="selected.url" alt="重建图">
      </div>
      <div aria-live="polite">
        <strong v-if="current">累计耗时 {{elapsed(current.seconds)}}</strong>
        <template v-for="m in models" :key="m">
          <section v-if="mode==='auto'||mode===m">
            <h3>{{m.toUpperCase()}} · {{labels[m]}}</h3>
            <p v-if="pending[selected.url]?.includes(m)" role="status">等待或正在识别…</p>
            <p v-else-if="result?.[m]?.error" class="error">{{result[m]?.error}}
              <button :disabled="loading" @click="run(false,m)">重试 {{m.toUpperCase()}}</button>
            </p>
            <template v-else-if="result?.[m]">
              <p class="muted" v-if="result[m]?.device">{{result[m]?.device}} · 加载 {{elapsed(result[m]!.load_seconds)}} · 推理 {{elapsed(result[m]!.seconds)}}</p>
              <p v-else>可见信息不足，已跳过</p>
              <template v-if="m==='yolo'">
                <p v-if="!result.yolo?.value.length">未检测到目标</p>
                <p v-for="(d,i) in result.yolo?.value" :key="i">{{i+1}}. {{d.label}}　{{percent(d.confidence)}}</p>
              </template>
              <template v-if="m==='clip' && result.clip">
                <p>{{result.clip.value.label}}</p>
                <div class="score" v-for="c in result.clip.value.top3" :key="c.label">
                  {{c.label}}<progress :aria-label="c.label" :value="c.score" max="1"/>{{percent(c.score)}}
                </div>
                <p class="muted">前三项为预设类别间的相对分数，不代表拼图准确率。</p>
              </template>
              <template v-if="m==='ocr'">
                <p v-if="!result.ocr?.value.length">未检测到文字</p>
                <p v-for="(line,i) in result.ocr?.value" :key="i">{{line.text}}　{{percent(line.confidence)}}</p>
              </template>
            </template>
          </section>
        </template>
      </div>
    </div>
    <template v-if="items.length && Object.keys(reports).length>1">
      <h3>同模型对比 · 点击查看对应重建图</h3>
      <template v-for="item in items" :key="item.url">
        <button v-if="reports[item.url]" class="row" :aria-pressed="selected.url===item.url" @click="selected=item">
          <strong>{{item.title}}</strong>
          <span v-for="m in models" :key="m">{{m.toUpperCase()}} ·
            {{pending[item.url]?.includes(m)?'识别中':reports[item.url].results[m]?.error?'失败':
              m==='yolo'?objects(reports[item.url]):m==='clip'?reports[item.url].results.clip?.value?.label:
              reports[item.url].results.ocr?.value?.map(v=>v.text).join(' ')||'无文字'}}
          </span>
          <span>{{elapsed(reports[item.url].seconds)}}</span>
        </button>
      </template>
    </template>
    <p class="muted">累计耗时包含请求、首次加载和重试。</p>
  </template>
</dialog>
</template>

<style scoped>
.score{display:grid;grid-template-columns:5em 1fr 4em;gap:6px;align-items:center;font-size:13px;font-variant-numeric:tabular-nums}
progress{width:100%;height:10px;accent-color:var(--accent)}
.vision :focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.vision{width:min(830px,96vw);max-height:92dvh;overflow:auto;border:1px solid var(--line);border-radius:10px;color:var(--ink);padding:20px;box-shadow:0 16px 48px #18223024}
.vision::backdrop{background:#18223059}
.toolbar{justify-content:flex-start;margin:14px 0}
select{padding:8px;border:1px solid var(--line);border-radius:6px;color:var(--ink);background:white}
.analysis{display:grid;grid-template-columns:1.4fr 1fr;gap:18px;margin-bottom:16px;overflow-wrap:anywhere}
.frame{display:grid;place-items:center;min-width:0}
.frame svg,.frame img{display:block;width:100%;max-height:48vh;object-fit:contain}
section{border-top:1px solid var(--line);margin-top:10px;padding-top:10px}
p{margin:5px 0}
.row{display:grid;width:100%;grid-template-columns:1fr 1fr 1fr 1fr auto;overflow-wrap:anywhere;text-align:left;white-space:normal;height:auto;padding:10px;margin-top:5px}
.row[aria-pressed=true]{background:var(--tint);border-color:var(--accent)}
@media(max-width:640px){.analysis,.row{grid-template-columns:1fr;gap:6px}.vision{padding:14px}.frame svg,.frame img{max-height:32vh}}
</style>
