<script setup lang="ts">
import { Plus, Minus, RotateCcw } from 'lucide-vue-next'
import { useTemplateRef } from 'vue'
import MainLayout from './layouts/MainLayout.vue'
import VisionDialog from './VisionDialog.vue'
import { provideWorkbench } from './composables/workbench'
const {
  schemeNames, seamDialog, seamFragments, seamPiece, seamCut, cutNames,
  pendingMethods, seamZones, seamZone, seamIds, seamLoading, seamError,
  cancelSeamRequest, seamOptions, pickZone, loadSeams, pairedCut,
  cleanupDialog, history, cleanupIds, confirming, loadingHistory, cleaning,
  cleanupError, ended, size, deleteTasks, job, error,
  notice, zoom, viewer, scale, pan,
  resetView, dragPreview, help, labels, piece
} = provideWorkbench(useTemplateRef<InstanceType<typeof VisionDialog>>('vision'))
</script>

<template>
<VisionDialog ref="vision"/>
<MainLayout @help="help?.showModal()">
<div v-if="error" role="alert" class="banner error">{{error}} <button aria-label="关闭提示" @click="error=''">×</button></div>
<div v-if="notice" role="status" class="banner">{{notice}}<button aria-label="关闭提示" @click="notice=''">×</button></div>
  <RouterView v-slot="{ Component }">
    <KeepAlive include="ExperimentCenter">
      <component :is="Component" />
    </KeepAlive>
  </RouterView>
</MainLayout>
<dialog ref="seamDialog" class="cleanup seam-dialog" aria-labelledby="seam-title" @close="cancelSeamRequest()">
  <div class="section"><h2 id="seam-title">接缝详情</h2><button autofocus @click="seamDialog?.close()">关闭</button></div>
  <p v-if="pairedCut" class="muted">{{cutNames[pairedCut.cut]}}</p>
  <div class="seam-controls">
    <label>查看碎片 <select v-model="seamPiece" @change="loadSeams">
      <option v-for="id in seamFragments" :key="id" :value="id">{{piece(id)?.name ?? id}}</option>
    </select></label>
    <label>局部断口 <select :value="seamZone" :disabled="!seamZones.length" @change="pickZone(($event.target as HTMLSelectElement).value)">
      <option v-for="z in seamZones" :key="z.zone" :value="z.zone">{{z.zone}} · {{z.candidates.length}} 个姿态</option>
    </select></label>
  </div>
  <p v-if="pendingMethods.length" class="muted message">待定方案：{{pendingMethods.join("、")}}</p>
  <p v-if="seamLoading" role="status">正在读取候选…</p>
  <p v-else-if="seamError" class="message error" role="alert">{{seamError}}</p>
  <p v-else-if="!seamOptions.length">该碎片没有记录到候选。</p>
  <template v-else>
    <p class="muted">同一断口内排名，分数越高越优先。圆点标记接缝采样位置。采纳表示该具体姿态成为一次合并的主接缝。</p>
    <div class="seam-pair">
      <article v-for="(_,index) in seamIds" :key="index">
        <label>候选 {{index+1}} <select v-model.number="seamIds[index]">
          <option :value="-1">未选择</option>
          <option v-for="c in seamOptions" :key="c.id" :value="c.id">#{{c.id}} · {{piece(c.neighbor)?.name ?? c.neighbor}}</option>
        </select></label>
        <template v-for="c in seamOptions.filter(c=>c.id===seamIds[index])" :key="c.id">
          <img class="checker" :src="'/api/jobs/'+job?.id+'/seams/'+c.id+'/preview'+(seamCut?'?cut='+seamCut:'')" :alt="'姿态 '+c.id+' 中两片对齐预览'">
          <p v-if="c.correct!==undefined"><strong>{{c.correct?'真值接缝正确':'与真值不符'}}</strong></p>
          <dl class="compare-metrics">
            <dt>轮廓代价 / 拟合误差</dt><dd>{{c.shape.toFixed(2)}} / {{c.fit_error.toFixed(2)}}</dd>
            <dt>像素差 / 像素分数</dt><dd>{{c.mae.toFixed(2)}} / {{c.pixel.toFixed(2)}}</dd>
            <dt>像素排名</dt><dd>{{c.pixel_rank}} / {{seamOptions.length}}</dd>
            <dt>CNN 分数 / 排名</dt><dd>{{c.cnn.toFixed(2)}} / {{c.cnn_rank}}</dd>
          </dl>
          <p v-for="(status,method) in c.methods" :key="method" class="seam-method">{{schemeNames[method]}} · {{!status.passed?'未过阈值':status.adopted?'已过阈值，已用作合并主接缝':'已过阈值，未用作合并主接缝'}}</p>
        </template>
      </article>
    </div>
  </template>
</dialog>
<dialog ref="cleanupDialog" class="cleanup" aria-labelledby="cleanup-title" @cancel="cleaning && $event.preventDefault()">
  <h2 id="cleanup-title">清理任务</h2>
  <p v-if="cleanupError" class="message error" role="alert">{{cleanupError}}</p>
  <template v-if="confirming">
    <p>将从磁盘删除所选 {{cleanupIds.length}} 个任务的输入副本、重建结果和任务记录。此操作无法撤销。</p>
    <div class="cleanup-actions">
      <button :disabled="cleaning" @click="confirming=false">返回选择</button>
      <button :disabled="cleaning" @click="cleanupDialog?.close()">取消清理</button>
      <button class="danger" :disabled="cleaning" @click="deleteTasks">{{cleaning?'正在删除':'确认删除'}}</button>
    </div>
  </template>
  <template v-else>
    <p v-if="loadingHistory" role="status">正在读取任务…</p>
    <p v-else-if="!history.length && !cleanupError">暂无任务记录。</p>
    <ul v-else class="task-list">
      <li v-for="row in history" :key="row.id">
        <label><input type="checkbox" v-model="cleanupIds" :value="row.id" :disabled="!ended(row.status)">
          <span><time :datetime="row.created_at">{{new Date(row.created_at).toLocaleString('zh-CN')}}</time>
            <small>任务 {{row.id.slice(0,8)}} · {{labels[row.status]}} · {{size(row.bytes)}}</small></span>
        </label>
      </li>
    </ul>
    <div class="cleanup-actions">
      <button autofocus @click="cleanupDialog?.close()">取消清理</button>
      <button class="danger" :disabled="!cleanupIds.length" @click="confirming=true">清理所选</button>
    </div>
  </template>
</dialog>
<dialog ref="help" class="cleanup guide">
  <div class="section"><h2>使用帮助</h2><button @click="help?.close()">关闭</button></div>
  <h3>添加素材</h3><p>载入示例，或在图库上传照片切片。选中所需碎片并加入工作台，每次最多 64 片。</p>
  <h3>整理碎片</h3><p>从选片区拖入碎片，或拖入 JPG、JPEG 和透明 PNG。JPEG 按矩形碎片处理。从网格空隙拖动框选，手机上长按可多选。</p>
  <h3>检查结果</h3><p>开始重建后，点击结果图定位对应碎片。点击「查看算法评估」比较本次所选算法的结果。历史任务中可以重新查看结果及下载图片。</p>
</dialog>
<dialog ref="viewer" class="viewer" @close="zoom=undefined" aria-label="图片预览">
  <div class="pan" @pointerdown="($event.currentTarget as HTMLElement).setPointerCapture($event.pointerId)" @pointermove="dragPreview" @wheel.prevent="scale=Math.max(0.5,Math.min(6,scale- $event.deltaY*0.002))">
    <img v-if="zoom" draggable="false" :src="zoom.url" class="checker" alt="图片预览" :style="{transform:'translate('+pan.x+'px,'+pan.y+'px) scale('+scale+')'}">
  </div>
  <div class="viewer-tools"><button aria-label="缩小" @click="scale=Math.max(.5,scale-.25)"><Minus/></button>{{Math.round(scale*100)}}%<button aria-label="放大" @click="scale=Math.min(6,scale+.25)"><Plus/></button><button aria-label="重置" @click="resetView"><RotateCcw/></button><button @click="viewer?.close()">关闭</button></div>
</dialog>
</template>
