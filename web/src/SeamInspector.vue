<script setup lang="ts">
import {ref,computed,onMounted} from 'vue'
type Row=Record<string,any>
const props=defineProps<{sample:Row;files:string;answers:boolean}>()
const emit=defineEmits<{toggle:[]}>()
const show=ref(true),ids=ref(true),zoom=ref(1),pan=ref([0,0]),selected=ref<Row>(),trials=ref<Row[]>([]),trial=ref(0)
const root=computed(()=>props.sample.key+'/'+props.sample.number)
const item=computed(()=>trials.value[trial.value])
const problem=ref('')
onMounted(async()=>{
 try{
  const response=await fetch('/api/lab/trace/'+root.value)
  if(!response.ok)throw Error()
  trials.value=await response.json()
 }catch{problem.value='候选记录读取失败'}
})
function move(e:PointerEvent){
 if(e.buttons===1&&zoom.value>1){
  const svg=e.currentTarget as SVGElement
  svg.setPointerCapture(e.pointerId)
  pan.value=[pan.value[0]+e.movementX,pan.value[1]+e.movementY]
 }
}
function reset(){zoom.value=1;pan.value=[0,0]}
function select(m:string|number,c:Row){selected.value={...c,m}}
const fmt=(n:any)=>typeof n==='number'?n.toFixed(3):'—'
</script>
<template>
<div class="controls">
<label><input type="checkbox" :checked="answers" @change="emit('toggle')">真实答案</label>
<label><input type="checkbox" v-model="show">接缝</label>
<label><input type="checkbox" v-model="ids">编号</label>
<label>同步缩放 <input type="range" aria-label="同步缩放" min="1" max="4" step=".25" v-model.number="zoom"></label>
<button @click="reset">复位</button>
</div>
<p v-if="answers&&show"><span style="color:#08784c">● 正确</span>　<span style="color:#bf302f">● 错接</span>　<span style="color:#a95000">┄ 缺失</span>　黄色标记为弱证据，紫色轮廓为干扰片。选择边界查看评分。</p>
<div class="compare">
<div v-for="(r,m) in sample.methods" :key="m">
<strong>{{m}} <template v-if="answers"> · 几何 F1 {{fmt(r.geometryF1)}}</template></strong>
<p v-if="r.seconds!=null">{{fmt(r.seconds)}} 秒 <template v-if="m==='E'"> · 平均融合分 {{fmt(r.meanScore)}}（0–1）</template></p>
<p v-if="!r.layers?.length">没有可靠的拼接结果</p>
<div v-for="l in r.layers" :key="l.group" class="frame">
<svg :viewBox="'0 0 '+l.width+' '+l.height" @pointermove="move" :style="{transform:'translate('+pan[0]+'px,'+pan[1]+'px) scale('+zoom+')',touchAction:zoom>1?'none':'auto'}">
<image :href="files+m+'group_'+String(l.group).padStart(3,'0')+'.png'" :width="l.width" :height="l.height"/>
<g v-if="show" v-for="(c,j) in l.contacts" :key="j">
<g v-if="answers||!c.missing" tabindex="0" role="button" :aria-label="m+' 接缝 '+c.pair.join('–')" @click="select(m,c)" @keydown.enter="select(m,c)">
<g v-for="(path,k) in c.paths" :key="k">
<polyline :points="path.join(' ')" fill="none" stroke="transparent" stroke-width="8"/>
<polyline :points="path.join(' ')" fill="none" :stroke="!answers?'#3ac8ff':c.missing?'#ff9517':c.ok?'#15b875':'#f43545'" :stroke-dasharray="c.missing?'4 3':'none'" stroke-width="1.5" vector-effect="non-scaling-stroke"/>
</g>
<circle v-if="c.low&&c.paths.length" :cx="c.paths[0][0][0]" :cy="c.paths[0][0][1]" r="3" fill="#ffe259" stroke="#644500"/>
</g></g>
<g v-for="p in l.pieces" :key="p.id" pointer-events="none">
<template v-if="answers&&p.noise"><polygon v-for="(path,k) in p.outline" :key="k" :points="path.join(' ')" stroke="#b253df" fill="none" stroke-width="2"/></template>
<text v-if="ids" :x="p.x" :y="p.y" text-anchor="middle" fill="white" :font-size="l.width*.055" stroke="#152037" stroke-width="3" paint-order="stroke">{{p.id}}</text>
</g></svg></div>
<p v-if="!r.outputs">未输出</p>
<small>未使用 {{r.unused?.join('、')||'无'}}</small>
<small v-if="answers">缺失边 {{r.missingContacts?.map((p:number[])=>p.join('–')).join('、')||'无'}}</small>
</div></div>
<p role="status" v-if="selected&&show&&(answers||!selected.missing)">{{selected.m}} · 碎片 {{selected.pair.join('–')}}　{{selected.missing?'缺失连接':selected.score==null?'无确认分数':'接缝分 '+fmt(selected.score)}} <template v-if="answers">　姿态残差 {{fmt(selected.residual)}} px</template></p>
<p v-if="problem">{{problem}}</p>
<details v-if="trials.length"><summary>D · 候选调整对比（{{trials.length}}）</summary>
<select aria-label="候选调整" v-model="trial"><option v-for="(t,i) in trials" :key="i" :value="i">{{i+1}} · {{t.operation}} · {{t.pairs[0].join('–')}} · {{t.reason}}</option></select>
<p>综合变化 {{fmt(item?.delta.total)}} · 语义变化 {{fmt(item?.delta.semantic)}} <template v-if="answers"> · 候选几何 F1 {{fmt(item?.offline.geometryF1)}}</template></p>
<div class="pair"><div v-for="phase in ['initial','layout']" :key="phase">{{phase==='initial'?'调整前':'候选布局'}}<img :src="'/api/lab/trial/'+root+'/'+trial+'/'+phase" alt="原连接涉及碎片以金色轮廓标出"></div></div>
</details>
</template>
<style scoped>
.controls{display:flex;gap:14px;align-items:center;flex-wrap:wrap}.controls label{display:flex;gap:5px;align-items:center}
.compare,.pair{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(200px,100%),1fr));margin:16px 0}
.frame{background:#edf1f6;overflow:hidden;border-radius:6px;margin:8px 0}
svg,img{display:block;width:100%;height:220px;object-fit:contain}
svg{cursor:grab}g[role]{cursor:pointer}g[role]:focus-visible{outline:2px solid var(--accent)}
small{display:block;overflow-wrap:anywhere}summary{color:var(--accent);cursor:pointer;margin:12px 0}
.pair{grid-template-columns:1fr 1fr}select{max-width:100%;padding:7px}
@media(max-width:760px){.compare{grid-template-columns:1fr 1fr}svg,img{height:150px}.controls{gap:8px}}
</style>
