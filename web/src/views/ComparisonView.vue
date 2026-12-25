<script setup lang="ts">
import { useWorkbench } from '../composables/workbench'
import AlgorithmMetrics from '../AlgorithmMetrics.vue'
const {
  schemeNames, cutNames, inspect, comparisonTab, visibleComparisons, analyze,
  download, percent, job,
  zoom, compared, name, piece, router
} = useWorkbench()
</script>

<template>
<section class="records assessment">
  <h2>算法评估</h2>
  <template v-if="!compared">
    <p>在工作台选择碎片后点击「开始重建」，或打开历史对比任务查看实测指标。</p>
    <button class="primary" @click="router.push({name:'reconstruction'})">前往工作台</button> <button @click="router.push({name:'history'})">历史任务</button>
  </template>
</section>
<section v-if="job && compared" class="comparison" aria-label="算法对比结果">
  <div class="section"><h2>{{job.cuts?'同图双切对照':job.comparison?.length===4?'四算法对比':job.comparison?.length===2?'C、E 算法对比':'算法对比'}}</h2><button @click="router.push({name:'reconstruction'})">返回工作台</button></div>
  <p v-if="job.cuts" class="muted">同一照片 · {{job.width}} × {{job.height}} 像素 · 种子 {{job.seed}}</p>
  <div v-else class="kpis">
    <div>共享候选<strong>{{job.candidate_count?.toLocaleString('zh-CN')??'—'}}</strong></div>
    <div>提取与对齐<strong>{{job.candidates?.toFixed(2)??'—'}} 秒</strong></div>
    <div v-for="method in job.comparison" :key="method.method">{{method.method==='fusion'?'E 多特征融合':method.method==='pixel'?'像素贪心':method.method==='cnn'?'CNN 贪心':'CNN 一致性'}} · 待定<strong>{{method.pending.length}} 片</strong></div>
  </div>
  <p class="muted"><template v-if="(job.comparison||job.cuts?.[0]?.comparison)?.some(m=>m.method==='cnn')">B、C 共享 CNN 评分。</template><template v-if="(job.comparison||job.cuts?.[0]?.comparison)?.some(m=>m.method==='fusion')">E 按轮廓选择网格或曲线接缝匹配。</template>拼装耗时不含图片导出。</p>
  <nav class="compare-tabs" :class="{'paired-tabs':job.cuts}" aria-label="对比方案">
    <button v-for="({method}) in (job.comparison || job.cuts?.[0]?.comparison)" :key="method" :aria-pressed="comparisonTab===method" :class="{selected:comparisonTab===method}"
      @click="comparisonTab=method">{{schemeNames[method]}}</button>
  </nav>
  <p v-if="job.recommended!==undefined" class="muted">仅推荐低风险方案。连通覆盖表示可信接缝连接的碎片面积占比，不能代表拼接正确率。<template v-if="job.comparison?.some(m=>(m.quality?.version ?? 0)>=3)">排序分综合连通覆盖、矩形填充、接缝闭环和重叠情况。</template></p>
  <p v-if="job.recommended===null" class="message">暂无高置信推荐</p>
  <AlgorithmMetrics :key="job.id" :job-id="job.id" :cuts="job.cuts"/>
  <div class="compare-grid" :class="{'paired-grid':job.cuts}">
    <article v-for="m in visibleComparisons" :key="m.cut??m.method" class="compare-method" :class="{'compare-active':comparisonTab===m.method}">
      <h3>{{m.cut?cutNames[m.cut]:schemeNames[m.method]}}</h3>
      <template v-if="m.quality?.risk">
        <strong :class="{error:m.quality.risk==='high'}">{{job.recommended===m.method?'系统推荐 · ':''}}{{m.quality.risk==='high'?'高风险':m.quality.risk==='low'?'低风险':'证据不足'}}</strong>
        <strong v-if="(m.quality.version ?? 0)>=3 && m.quality.risk==='low'"> · 排序分 {{(100*m.quality.score).toFixed(1)}}</strong>
        <p v-if="m.quality.layout_reason" class="muted">{{m.quality.layout_reason}}</p>
        <p class="muted">连通覆盖 {{percent(m.quality.reliable_coverage??0)}} · 矩形填充 {{percent(m.quality.fill)}}<template v-if="m.quality.loop_support!=null"> · 闭环支持 {{percent(m.quality.loop_support)}}</template> · 重叠 {{percent(m.quality.overlap)}}</p>
        <details v-if="m.quality.seams?.some(s=>s.risk!=='low')">
          <summary>接缝复检</summary>
          <ul>
            <template v-for="s in m.quality.seams" :key="s.group+':'+s.pair.join('-')">
              <li v-if="s.risk!=='low'">
                {{s.risk==='high'?'高风险':'低置信'}} ·
                {{s.pair.map(i=>'#'+String(i).padStart(3,'0')).join(' / ')}}
                <template v-if="s.large"> · {{s.bridge_sizes?.join('＋')}} 片桥接</template>
                · {{s.reasons.join('、')}}
              </li>
            </template>
          </ul>
        </details>
      </template>
      <p>{{m.groups.length}} 幅 · 使用 {{m.groups.reduce((n,g)=>n+g.fragments.length,0)}} 片 · 待定 {{m.pending.length}} 片</p>
      <p class="muted">评分 {{m.timing.scoring.toFixed(3)}} 秒 · 拼装 {{m.timing.assembly.toFixed(3)}} 秒</p>
      <p v-if="m.method==='fusion'" class="muted">矩形 {{m.timing.rectangles}} 片<template v-if="m.timing.irregular!=null"> · 不规则 {{m.timing.irregular}} 片</template> · 平均融合分 {{m.timing.meanScore?.toFixed(3) ?? '—'}}（0–1，匹配强度）</p>
      <dl v-if="m.metrics" class="compare-metrics">
        <template v-if="m.metrics.geometryF1!=null"><dt>几何 F1</dt><dd>{{percent(m.metrics.geometryF1)}}</dd></template>
        <template v-if="m.method!=='fusion'"><dt>候选覆盖率</dt><dd>{{percent(m.metrics.coverage)}}</dd></template>
        <template v-if="m.metrics.first!==null"><dt>正确邻居首选</dt><dd>{{percent(m.metrics.first)}}</dd></template>
        <dt>正确邻接率</dt><dd>{{percent(m.metrics.adj)}}</dd>
        <dt>组数命中</dt><dd>{{m.metrics.count_ok?'命中':'未命中'}}</dd>
        <dt>真实恢复面积</dt><dd>{{percent(m.metrics.area)}}</dd>
        <template v-if="m.metrics.noise!==null"><dt>干扰误接率</dt><dd>{{percent(m.metrics.noise)}}</dd></template>
      </dl>
      <p v-if="!m.groups.length" class="message">{{m.method==='fusion'?'融合接缝证据不足，碎片保留待定。':'运行完成，无正式重建图。'}}</p>
      <div v-for="(g,i) in m.groups" :key="g.id" class="result">
        <button class="result-image checker" :aria-label="'放大重建图 '+(i+1)" @click="zoom=g"><img :src="g.url" :alt="'重建图 '+(i+1)"></button>
        <div class="result-body">
          <h3>重建图 {{i+1}} · {{g.fragments.length}} 片</h3>
          <p>{{g.coverage===null?'局部重建，完整度未知':'估计覆盖率 '+percent(g.coverage)}}</p>
          <div class="result-actions"><button v-if="m.method!=='fusion'" class="text" @click="inspect(g.fragments,m.cut)">接缝详情</button><button class="text" @click="analyze(g,i,m)">智能识别</button><a :href="download(g.url)" download>下载 PNG</a></div>
        </div>
      </div>
      <section v-if="m.pending.length" class="pending">
        <h3>待定碎片 · {{m.pending.length}} 片</h3>
        <div class="pending-grid">
          <button v-for="p in m.pending" :key="p.id" :aria-label="'查看接缝：'+name(p.id)" @click="inspect([p.id],m.cut)">
            <img v-if="piece(p.id)" class="checker" :src="piece(p.id)?.url" alt="">
            <small>{{piece(p.id)?.name ?? p.id}}</small>
            <span>查看接缝</span>
          </button>
        </div>
      </section>
    </article>
  </div>
</section>
</template>
