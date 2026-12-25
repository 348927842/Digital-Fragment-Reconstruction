<script setup lang="ts">
import { computed, ref } from 'vue'
export type ChartPoint={x:number;y:number;detail:string}
export type ChartSeries={name:string;color:string;points:ChartPoint[];marker?:ChartPoint;dashed?:boolean}
const props=defineProps<{title:string; xLabel:string; yLabel:string; xMax:number; percentX:boolean; series:ChartSeries[]}>()
const hovered=ref<{name:string;point:ChartPoint}>()
const axis=[0,.25,.5,.75,1]
const x=(v:number)=>49+v/props.xMax*326
const y=(v:number)=>186-v*155
const plot=computed(()=>props.series.flatMap(s=>s.points.map(point=>({name:s.name,point}))))
function hover(event:PointerEvent){
  const svg=event.currentTarget as SVGSVGElement
  const matrix=svg.getScreenCTM()
  if(!matrix)return
  const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(matrix.inverse())
  if(p.x<49||p.x>375||p.y<28||p.y>190){hovered.value=undefined;return}
  let best=Infinity
  for(const row of plot.value){
    const d=(x(row.point.x)-p.x)**2+(y(row.point.y)-p.y)**2
    if(d<best){best=d;hovered.value=row}
  }
}
</script>

<template>
<section class="metric-chart">
  <h3>{{title}}</h3>
  <svg viewBox="0 0 400 225" role="img" :aria-label="title+'，横轴 '+xLabel+'，纵轴 '+yLabel"
       @pointermove="hover" @pointerleave="hovered=undefined">
    <text x="49" y="17">{{yLabel}}</text>
    <g v-for="t in axis" :key="t">
      <line x1="49" x2="375" :y1="y(t)" :y2="y(t)" class="metric-rule"/>
      <text x="43" :y="y(t)+4" text-anchor="end">{{Math.round(t*100)}}%</text>
    </g>
    <g v-for="t in (percentX?axis:[1,...(xMax>3?[Math.round(xMax/2)]:[]),...(xMax>1?[xMax]:[])])" :key="t">
      <text :x="x(t)" y="202" text-anchor="middle">{{percentX?Math.round(t*100)+'%':t}}</text>
    </g>
    <text x="212" y="220" text-anchor="middle">{{xLabel}}</text>
    <g v-for="s in series" :key="s.name">
      <polyline :points="s.points.map(p=>x(p.x)+','+y(p.y)).join(' ')" fill="none"
          :stroke="s.color" stroke-width="2" :stroke-dasharray="s.dashed?'5 3':undefined"/>
      <circle v-if="s.points.length===1" :cx="x(s.points[0]!.x)" :cy="y(s.points[0]!.y)" r="3" :fill="s.color"/>
      <circle v-if="s.marker" :cx="x(s.marker.x)" :cy="y(s.marker.y)" r="5" fill="white" :stroke="s.color" stroke-width="2"
              @pointerenter="hovered={name:s.name,point:s.marker}" @pointermove.stop>
        <title>{{s.name}}部署阈值：{{s.marker.detail}}</title>
      </circle>
    </g>
    <circle v-if="hovered" :cx="x(hovered.point.x)" :cy="y(hovered.point.y)" r="3" fill="currentColor" pointer-events="none"/>
  </svg>
  <p class="metric-hover">{{hovered ? hovered.name+' · '+hovered.point.detail : '悬停查看数值，也可展开数据表。'}}</p>
</section>
</template>
