<script setup lang="ts">
import { ref, watch } from 'vue'
import { useRoute } from 'vue-router'
import { CircleHelp } from 'lucide-vue-next'
import { pages } from '../router'

defineEmits<{ help: [] }>()
const content = ref<HTMLElement>()
const route = useRoute()
watch(() => route.name, () => content.value?.focus({ preventScroll: true }), { flush: 'post' })
</script>

<template>
  <div class="shell">
    <header class="rail">
      <div class="identity">
        <img src="/mark.svg" width="34" height="34" alt="">
        <div><h1>数字碎片考古</h1><small>FragmentVision</small></div>
      </div>
      <nav aria-label="主导航">
        <RouterLink v-for="item in pages" :key="item.name" :to="{ name: item.name }">
          <component :is="item.icon" aria-hidden="true"/>{{ item.title }}
        </RouterLink>
      </nav>
      <button class="guide-link" aria-label="使用帮助" @click="$emit('help')">
        <CircleHelp/><span>使用帮助</span>
      </button>
    </header>
    <div ref="content" class="content" :class="{ 'work-area': route.name === 'reconstruction' }"  tabindex="-1">
      <slot/>
    </div>
  </div>
</template>

<style scoped>
.shell {display:grid;grid-template-columns:188px minmax(0,1fr);min-height:100dvh}
.rail {display:flex;flex-direction:column;position:sticky;top:0;height:100dvh;padding:22px 12px 16px;background:white;border-right:1px solid var(--line);overflow:auto}
.identity {display:flex;align-items:center;gap:10px;padding:0 6px}
.identity h1 {font-size:17px;line-height:1.4;margin:0}
.identity small {display:block;font-size:12px;color:var(--muted);letter-spacing:.04em}
nav {display:grid;gap:6px;margin-top:32px}
nav a,.guide-link {display:flex;align-items:center;gap:12px;padding:0 14px;min-height:44px;font-size:14px;color:#49566c;text-decoration:none;border-radius:8px;white-space:nowrap;font-weight:500}
nav a svg,.guide-link svg {width:18px;height:18px;stroke-width:1.8}
nav a:hover,.guide-link:hover {background:#f3f6fb}
nav a[aria-current] {color:#2e50cf;background:var(--tint);font-weight:600}
.guide-link {margin-top:auto;border:0;justify-content:flex-start}
.content {min-width:0;outline:none}
.content :deep(.records),.content :deep(.comparison) {width:min(1280px, calc(100% - 40px))}
@media(min-width:921px){
  .work-area {display:flex;flex-direction:column;height:calc(100dvh - 66px)}
  .work-area :deep(.layout) {flex:1;min-height:0}
}
@media(min-width:1280px){
  .work-area {height:100dvh}
  .content :deep(.expanded .actions span) {display:none}
}
@media(max-width:1279px){
  .shell {display:block}
  .rail {display:grid;grid-template-columns:auto 1fr auto;align-items:center;position:static;height:66px;padding:0 16px;border:0;border-bottom:1px solid var(--line)}
  nav {display:flex;justify-content:center;margin:0}
  .guide-link {margin:0}
}
@media(max-width:1060px){
  .guide-link span,.identity small {display:none}
  nav a {padding:0 9px;gap:6px}
}
@media(max-width:760px){
  .rail {grid-template-columns:1fr auto;grid-template-rows:54px 48px;height:auto;padding:0 8px 4px}
  .identity img {width:29px;height:29px}
  nav {grid-area:2/1/3/-1;display:grid;grid-template-columns:1fr 1fr 1fr 1.35fr 1fr;gap:1px}
  nav a {justify-content:center;padding:0;font-size:clamp(10px,3.05vw,13px)}
  nav a svg {display:none}
  .content :deep(.records),.content :deep(.comparison) {width:calc(100% - 20px)}
}
</style>
