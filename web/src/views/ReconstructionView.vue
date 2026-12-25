<script setup lang="ts">
import { Search, Plus, Upload, Play, PanelRight, Trash2, X, Images, Layers, ChevronRight, Maximize2 } from 'lucide-vue-next'
import { useWorkbench } from '../composables/workbench'
import { LIMIT } from '../stores/selection'
import OriginalComparison from '../OriginalComparison.vue'
const {
  pairedSeed, analyze, download, albums, opened, picked,
  submitted, job, active, focus,
  page, photo, preview, count, mode, grid,
  shuffle, rotate, keep, trays, slicing, uploading,
  zoom, resultsOpen, query, tileSize, selectedCount, categories,
  elapsed, windowTop, restoring, historyView, drop, endHold,
  startHold, clickPiece, marquee, startBox, busy, changed,
  activeGroup, labels, reasons, open, addPicked,
  example, pickPhoto, slice, upload, schemeNames, ceOnly, reconstruct,
  paired, locatePending, groupSelect, name, piece, pieces,
  marked, remaining, sources, router
} = useWorkbench()
</script>

<template>
<nav class="mobile" aria-label="工作区">
  <button v-for="tab in ['图库','工作台','结果']" :key="tab" :class="{selected:page===tab}" @click="page=tab;resultsOpen=tab==='结果';windowTop()">{{tab}}</button>
</nav>
<main class="layout" :class="{expanded:resultsOpen}">

  <aside class="library panel" :class="{'mobile-active':page==='图库'}">
    <div class="section"><h2><Images/>素材图库</h2><span>{{albums.length+trays.length}} 套</span></div>
    <label class="search"><Search/><input type="search" v-model="query" placeholder="搜索素材" aria-label="搜索素材"></label>
    <label class="button upload photo-upload"><Plus/>上传照片并切片<input type="file" accept=".jpg,.jpeg,.png" @change="pickPhoto"></label>
    <form v-if="photo" class="slice" @submit.prevent="slice">
      <img :src="preview" alt="待切片原图"><p>{{photo.name}}</p>
      <fieldset class="slice-options" :disabled="slicing">
        <label>分割方式 <select v-model="mode"><option value="irregular">不规则</option><option value="grid">规则网格</option></select></label>
        <label v-if="mode==='grid'">网格尺寸 <select v-model.number="grid"><option v-for="n in [2,3,4,5,6,7,8]" :key="n" :value="n">{{n}} × {{n}}</option></select></label>
        <label v-else>切片数量 <select v-model.number="count"><option v-for="n in [9,12,16,20,25,36]" :key="n" :value="n">{{n}} 片</option></select></label>
        <label><input type="checkbox" v-model="shuffle"> 打乱顺序</label>
        <label><input type="checkbox" v-model="rotate"> 随机旋转</label>
        <label><input type="checkbox" v-model="keep"> 保存到正式图库</label>
        <p v-if="mode==='grid'" class="muted batch-size">将生成 {{grid**2}} 片。<template v-if="grid**2===LIMIT">全部加入后，本轮无法再加入干扰片。</template></p>
      <button class="primary" :disabled="slicing">{{slicing?'切片中':'生成切片'}}</button>
      </fieldset>
      <details class="paired-controls"><summary>同图双切实验</summary>
        <label>双切种子 <input v-model="pairedSeed" type="number" min="0" max="4294967295" step="1" required></label>
        <button type="button" :disabled="busy||slicing||!/^\d+$/.test(pairedSeed)||Number(pairedSeed)>4294967295" @click="paired">同图双切对照</button>
        <p class="muted">生成 9 片规则和 9 片不规则切片，各跑 A、B、C、E 四种方案。</p>
      </details>
    </form>
    <section v-if="opened" class="picker">
      <div class="section"><h3>{{opened.name}}</h3><button class="text" aria-label="关闭选片" @click="opened=undefined">×</button></div>
      <div class="pick-actions"><button class="text" @click="picked=opened.fragments.map(p=>p.id)">全选</button><button class="text" @click="picked=[]">取消选择</button></div>
      <div class="pick-grid">
        <label v-for="p in opened.fragments" :key="p.id" class="pick checker" :title="p.name">
          <img draggable="true" @dragstart="$event.dataTransfer?.setData('application/x-fragment',p.id)" :src="p.url" :alt="p.name" loading="lazy">
          <input v-model="picked" type="checkbox" :value="p.id" :aria-label="'选择 '+p.name">
        </label>
      </div>
      <p class="muted">还可加入 {{remaining}} 片<span v-if="selectedCount>remaining">，请少选 {{selectedCount-remaining}} 片</span></p>
      <button class="primary" :disabled="!selectedCount||selectedCount>remaining" @click="addPicked">加入工作台 · {{selectedCount}} 片</button>
    </section>
    <section v-for="group in categories" :key="group.name" class="albums">
      <h3>{{group.name}}</h3>
      <button v-for="album in group.items" :key="album.id" class="album" :class="{selected:opened?.id===album.id}" @click="open(album.id)">
        <img :src="album.preview" alt="" loading="lazy">
        <span><strong>{{album.name}}</strong><small>{{album.count}} 片 <template v-if="album.width">· {{album.width}} × {{album.height}}</template></small></span><ChevronRight/>
      </button>
    </section>
    <p v-if="!categories.length" class="muted">没有匹配的素材</p>
  </aside>
  <section class="workspace panel" :class="{'mobile-active':page==='工作台'}" @dragover.prevent @drop.prevent="drop">
    <div class="section workspace-title">
      <h2>混拼工作台 <small>{{pieces.length}} / {{LIMIT}} 片</small></h2>
      <button class="toggle" :aria-expanded="resultsOpen" @click="resultsOpen=!resultsOpen;page='工作台'"><PanelRight/>{{resultsOpen?'收起结果':'重建结果'}}</button>
    </div>
    <div v-if="pieces.length" class="tools">
      <label class="button upload"><Upload/>添加碎片<input type="file" accept=".jpg,.jpeg,.png" multiple :disabled="uploading" @change="upload"></label>
      <button @click="marked=marked.length===pieces.length?[]:pieces.map(p=>p.id)">{{marked.length===pieces.length?'取消全选':'全选'}}</button>
      <button v-if="marked.length" @click="pieces=pieces.filter(p=>!marked.includes(p.id))"><Trash2/>移除 {{marked.length}}</button>
      <button v-else @click="pieces=[]">清空</button>
      <input type="range" min="90" max="200" step="2" v-model.number="tileSize" aria-label="缩略图大小" title="缩略图大小">
    </div>
    <p v-if="pieces.length>LIMIT" role="alert" class="message">单次最多重建 64 片，请移除部分碎片。</p>
    <p v-if="historyView && job" class="message">正在查看历史任务 {{job.id.slice(0,8)}}，结果对应当时提交的碎片。</p>
    <p v-else-if="changed" class="message">选片已变更，当前任务和结果对应上一次提交的碎片。</p>
    <div v-if="!pieces.length" class="empty">
      <div class="art" aria-hidden="true"><img v-for="n in [2,0,1]" :key="n" :src="'/api/library/example/fragments/'+n"></div>
      <h3>添加碎片，开始重建</h3>
      <p>从图库选择，或拖入 JPG、JPEG 和透明 PNG 碎片</p>
      <div class="choices">
        <label class="button upload"><Upload/>{{uploading?'上传中':'上传碎片'}}<input type="file" accept=".jpg,.jpeg,.png" multiple :disabled="uploading" @change="upload"></label>
        <button @click="example"><Layers/>载入双图示例</button>
      </div>
    </div>
    <div v-else class="tiles" :style="{'--size':tileSize+'px'}" @pointerdown="startBox">
      <div v-if="marquee" class="marquee" :style="{left:marquee.x+'px',top:marquee.y+'px',width:marquee.w+'px',height:marquee.h+'px'}"></div>
      <article v-for="p in pieces" :key="p.id" class="tile" :data-fragment="p.id" :class="{highlight:activeGroup?.fragments.includes(p.id),focused:focus===p.id,marked:marked.includes(p.id)}">
        <button class="tile-image checker" :title="p.source+' / '+p.name" :aria-label="'定位 '+p.name" @pointerdown="startHold($event,p.id)" @pointerup="endHold" @pointercancel="endHold" @click="clickPiece(p)">
          <img :src="p.url" :alt="p.name" loading="lazy" draggable="false">
        </button>
        <input class="mark" type="checkbox" v-model="marked" :value="p.id" :aria-label="'选中 '+p.name">
        <button class="magnify" :aria-label="'放大 '+p.name" @click="zoom=p"><Maximize2/></button>
        <div class="tile-meta"><div><strong>{{p.name}}</strong><small v-if="sources.length>1" :title="p.source">{{p.source}}</small></div><button class="text remove" :aria-label="'移除 '+p.name" @click="pieces=pieces.filter(x=>x.id!==p.id)"><X/></button></div>
      </article>
    </div>
    <p class="muted" v-if="pieces.length">重建后显示优选结果，可在「算法评估」查看各方案的拼接图和评分。</p>
    <footer class="actions">
      <span class="muted"><Layers/>还可加入 {{remaining}} 片</span>
      <label class="algorithm-choice">算法
        <select v-model="ceOnly" :disabled="busy" aria-label="重建算法">
          <option :value="false">全部 A、B、C、E</option>
          <option :value="true">仅 C、E</option>
        </select>
      </label>
      <button class="primary" :disabled="busy||uploading||!pieces.length||restoring" @click="reconstruct()"><Play/>{{busy?'任务执行中':'开始重建'}}</button>
    </footer>
  </section>
  <aside v-if="resultsOpen" class="results panel" :class="{'mobile-active':page==='结果'}">
    <div class="section"><h2>重建结果</h2><span v-if="job" class="status" :class="job.status">{{labels[job.status]}}</span></div>
    <p v-if="!job" class="muted result-empty">提交重建后，结果会在这里显示。</p>
    <p v-else-if="job.status==='queued'||job.status==='running'" role="status" class="message">{{job.status==='queued'?'任务已提交，等待执行。':'正在匹配轮廓与拼装碎片…'}} 已等待 {{elapsed}} 秒</p>
    <p v-else-if="job.status==='failed'" role="alert" class="message error">{{job.error}}<button v-if="!historyView&&submitted?.length&&!changed&&!busy" @click="reconstruct()">重试</button></p>
    <p v-else-if="job.recommended===undefined && (job.comparison || job.cuts)" class="muted">对比已完成。<button @click="router.push({name:'comparison'})">查看算法评估</button></p>
    <template v-else>
      <template v-if="job.recommended!==undefined">
        <strong>{{job.recommended ? '推荐 '+schemeNames[job.recommended] : '暂无高置信推荐'}}</strong>
        <template v-for="m in job.comparison" :key="m.method">
          <p class="muted" v-if="m.method==='fusion' && m.timing.irregular!=null">E 多特征融合 · 矩形 {{m.timing.rectangles}} 片 · 不规则 {{m.timing.irregular}} 片 · 输出 {{m.groups.length}} 幅</p>
        </template>
        <button class="text" @click="router.push({name:'comparison'})">查看算法评估（{{job.comparison?.length}} 种）</button>
      </template>
      <p v-if="job.routing" class="muted">自适应重建 · <span v-if="job.routing.C">C 不规则 {{job.routing.C}} 片</span><span v-if="job.routing.C && job.routing.E"> / </span><span v-if="job.routing.E">E 规则矩形 {{job.routing.E}} 片</span></p>
      <p class="muted">正式输出 {{job.groups?.length ?? 0}} 幅 · 匹配 {{job.groups?.reduce((n,g)=>n+g.fragments.length,0)??0}} 片 · 待定 {{job.pending?.length??0}} 片</p>
      <p v-if="!job.groups?.length" class="message">没有组通过输出条件，请查看待定碎片。</p>
      <article v-for="(g,i) in job.groups" :id="'group-'+g.id" :key="g.id" class="result" :class="{selected:active===g.id}">
        <button class="result-image checker" :aria-label="'选中结果 '+(i+1)" @click="groupSelect(g)"><img :src="g.url" :alt="'重建图 '+(i+1)"></button>
        <div class="result-body"><h3>重建图 {{i+1}} <span v-if="g.algorithm && !job.recommended">· {{g.algorithm}} </span><span>· {{g.fragments.length}} 片</span></h3>
          <p>{{g.coverage===null?'局部重建，完整度未知':'估计覆盖率 '+Math.round(g.coverage*100)+'%'}}</p>
          <div class="result-actions">
            <button class="text" @click="zoom=g">放大</button>
            <OriginalComparison :key="g.url" :group="g" :number="i+1" :albums="[...albums,...trays]"/>
            <button class="text" @click="analyze(g,i)">智能识别</button>
            <a :href="download(g.url)" download>下载 PNG</a>
          </div>
        </div>
      </article>
      <section v-if="job.pending?.length" id="pending" class="pending">
        <h3>待定碎片 <span>· {{job.pending.length}} 片</span></h3>
        <div class="pending-grid"><button v-for="p in job.pending" :key="p.id" :class="{selected:focus===p.id}" :title="reasons[p.reason]||p.reason" @click="locatePending(p.id)">
          <img v-if="piece(p.id)" class="checker" :src="piece(p.id)?.url" :alt="name(p.id)"><small>{{piece(p.id)?.name??p.id}} · {{reasons[p.reason]||p.reason}}</small>
        </button></div>
      </section>
      <details v-if="job.evidence?.length">
        <summary>接缝证据 · {{job.evidence.length}} 条</summary>
        <div v-for="(row,index) in job.evidence" :key="index" class="seam"><strong>{{row.pair.map(name).join(' ↔ ')}}</strong>
          <small v-if="row.length==null">融合分 {{row.score?.toFixed(3)}}</small><small v-else>接触长度 {{row.length}} · 拟合误差 {{row.error?.toFixed(2)}} · 分数 {{row.score?.toFixed(2)}}</small>
        </div>
      </details>
    </template>
  </aside>
</main>
</template>

<style scoped>
.result-actions{gap:6px}
.result-actions :deep(button.text){padding-inline:0}
.result-actions a{font-size:13px}
</style>
