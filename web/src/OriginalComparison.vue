<script setup lang="ts">
import { computed, onUnmounted, ref, shallowRef } from 'vue'
import { ChevronsLeftRight, X } from 'lucide-vue-next'
import type { Album, Group } from './types/workbench'
import { comparisonView } from './comparisonView'

const props = defineProps<{ group: Group; number: number; albums: Album[] }>()
const dialog = ref<HTMLDialogElement>()
const sources = computed(() => {
  const counts = new Map<string,number>()
  for (const fragment of props.group.fragments) {
    const id = fragment.split(':')[0]
    counts.set(id, (counts.get(id) ?? 0)+1)
  }
  return props.albums.filter(a=>counts.has(a.id) && a.preview.endsWith('/photo'))
    .map(a=>({...a, used:counts.get(a.id)!})).sort((a,b)=>b.used-a.used)
})
const source = ref(''), local = ref(''), error = ref('')
const swipe = ref(false), split = ref(50), angle = ref(0)
const view = shallowRef<ReturnType<typeof comparisonView>>()
let request = 0
function open() {
  swipe.value = false
  split.value = 50
  dialog.value?.showModal()
  load(sources.value[0]?.preview ?? '')
}
function release() {
  ++request
  if (local.value) URL.revokeObjectURL(local.value)
  local.value = source.value = ''
  view.value = undefined
}
onUnmounted(release)
function choose(event:Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return
  release()
  local.value = URL.createObjectURL(file)
  input.value = ''
  load(local.value)
}
async function load(url:string) {
  const id = ++request
  source.value = url
  view.value = undefined
  error.value = ''
  if (!url) return
  const original = new Image(), result = new Image()
  original.src = url
  result.src = props.group.url
  try {
    await Promise.all([original.decode(),result.decode()])
    if (id !== request) return
    view.value = comparisonView(original,result)
    angle.value = view.value.angle
  } catch {
    if (id === request) error.value = '图片无法读取，请重新选择原图。'
  }
}
</script>

<template>
  <button class="text" aria-haspopup="dialog" @click="open">原图对比</button>
  <Teleport to="body">
    <dialog ref="dialog" class="original-dialog" aria-label="原图对比" @close="release">
      <header>
        <h2>原图对比</h2>
        <span class="muted">重建图 {{number}} · {{group.fragments.length}} 片</span>
        <button class="close" aria-label="关闭原图对比" autofocus @click="dialog?.close()"><X/></button>
      </header>
      <div class="tools-row">
        <div class="modes" v-if="view">
          <button :aria-pressed="!swipe" @click="swipe=false">并排查看</button>
          <button :aria-pressed="swipe" @click="swipe=true">滑动对比</button>
        </div>
        <select v-if="sources.length>1 || (local && sources.length)" aria-label="选择原图来源"
          :value="source" @change="load(($event.target as HTMLSelectElement).value)">
          <option v-for="(a,i) in sources" :key="a.id" :value="a.preview">{{i+1}} · {{a.name}}（{{a.used}} 片）</option>
          <option v-if="local" :value="local">本地原图</option>
        </select>
        <span v-else-if="sources.length" class="muted filename">{{sources[0].name}}</span>
        <label class="button upload">{{source?'更换原图':'选择原图'}}<input type="file" accept="image/jpeg,image/png,image/webp" @change="choose"></label>
      </div>
      <p v-if="error" class="message error" role="alert">{{error}}</p>
      <p v-else-if="!source" class="message">这组碎片没有可用的原图。请选择本地照片进行对比，照片不会上传。</p>
      <p v-else-if="!view" role="status">正在加载图片…</p>
      <template v-else>
        <div class="pictures" :class="{swipe}" :style="{'--split':split+'%'}">
          <figure>
            <figcaption>原图</figcaption>
            <img class="checker" :src="source" alt="原图">
          </figure>
          <figure>
            <figcaption>重建图</figcaption>
            <svg class="checker" :viewBox="view.viewBox(angle)" role="img" aria-label="重建图预览">
              <image :href="group.url" :width="view.width" :height="view.height" preserveAspectRatio="none" :transform="'rotate('+angle+')'"/>
            </svg>
          </figure>
          <template v-if="swipe">
            <div class="divider"><ChevronsLeftRight/></div>
            <input type="range" min="0" max="100" v-model.number="split" aria-label="原图与重建图分界线">
          </template>
        </div>
        <footer>
          <label>预览角度 <input type="range" min="-180" max="180" v-model.number="angle"><output>{{angle}}°</output></label>
          <button @click="angle=view.angle">自动对齐</button>
        </footer>
        <p class="muted">仅调整预览方向和显示比例。局部重建可能无法与原图完全对齐。</p>
      </template>
    </dialog>
  </Teleport>
</template>

<style scoped>
.original-dialog{width:min(1120px,96vw);max-height:94dvh;padding:20px;border:1px solid var(--line);border-radius:12px;color:var(--ink)}
.original-dialog::backdrop{background:#101b32a3}
header,.tools-row,.modes,footer,footer label{display:flex;align-items:center;gap:10px}
header .close{margin-left:auto;padding:6px;border:0}
.tools-row{margin:10px 0 16px;flex-wrap:wrap}
.tools-row select,.filename{min-width:0;max-width:100%;text-overflow:ellipsis;overflow:hidden;white-space:nowrap}
.tools-row select{flex:1}
.upload{margin-left:auto}
.modes{gap:2px;background:#f1f4fa;border-radius:8px;padding:3px}
.modes button{border:1px solid transparent;background:transparent;min-height:32px;padding:4px 10px}
.modes [aria-pressed=true]{background:white;border-color:var(--line);color:#304fca}
.pictures{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;position:relative}
figure{margin:0;min-width:0}
figcaption{font-weight:600;height:30px}
figure img,figure svg{display:block;width:100%;height:clamp(180px,55dvh,640px);object-fit:contain;border-radius:6px}
.swipe{grid-template-columns:1fr;overflow:hidden}
.swipe figure{grid-area:1/1}
.swipe figure+figure figcaption{text-align:right}
.swipe figure svg{clip-path:inset(0 0 0 var(--split))}
.divider,.swipe input{position:absolute;top:30px;bottom:0}
.divider{left:var(--split);width:2px;background:white;box-shadow:0 0 4px #15234099;display:grid;place-items:center;transform:translateX(-50%)}
.divider svg{position:absolute;background:#fff;border-radius:50%;width:36px;height:36px;padding:7px;box-shadow:0 1px 6px #18223055}
.swipe input{width:100%;height:calc(100% - 30px);margin:0;opacity:0;cursor:ew-resize;touch-action:none}
.swipe:focus-within{outline:2px solid var(--accent);outline-offset:2px}
footer{justify-content:center;margin:16px 0 8px}
footer label{font-size:13px;min-width:0;white-space:nowrap}
footer input{width:min(28vw,280px);min-width:0}
output{min-width:40px;text-align:right}
footer+p{text-align:center}
@media(max-width:680px){
  .original-dialog{padding:12px}
  .pictures:not(.swipe){grid-template-columns:1fr;gap:10px}
  .pictures:not(.swipe) :is(img,svg){height:26dvh}
  .filename{display:none}
  footer,footer label{gap:5px}
  footer button{white-space:nowrap;padding-inline:7px}
}
</style>
