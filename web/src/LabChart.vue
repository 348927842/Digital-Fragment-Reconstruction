<script setup lang="ts">
import {onMounted,onUnmounted,ref,watch} from 'vue'
import * as ec from 'echarts/core'
import {BarChart,LineChart,ScatterChart} from 'echarts/charts'
import {GridComponent,LegendComponent,TooltipComponent,DataZoomComponent} from 'echarts/components'
import {CanvasRenderer} from 'echarts/renderers'
ec.use([BarChart,LineChart,ScatterChart,GridComponent,LegendComponent,TooltipComponent,DataZoomComponent,CanvasRenderer])
const props=defineProps<{option:any}>()
const node=ref<HTMLElement>()
let chart:ec.ECharts|undefined
const observer=new ResizeObserver(()=>chart?.resize())
function draw(){chart?.setOption(props.option,true)}
onMounted(()=>{chart=ec.init(node.value!);observer.observe(node.value!);draw()})
watch(()=>props.option,draw)
onUnmounted(()=>{observer.disconnect();chart?.dispose()})
function download(){
 const a=document.createElement('a')
 a.href=chart!.getDataURL({pixelRatio:2,backgroundColor:'#fff'})
 a.download='experiment.png';a.click()
}
</script>
<template><div ref="node" style="height:330px"></div><button @click="download">导出 PNG</button></template>
