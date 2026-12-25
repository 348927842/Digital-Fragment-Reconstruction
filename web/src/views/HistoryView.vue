<script setup lang="ts">
import { Trash2, ChevronRight } from 'lucide-vue-next'
import { useWorkbench } from '../composables/workbench'
import { onMounted } from 'vue'
const {
  history, loadingHistory, cleanupError, ended, size, openCleanup,
  loadHistory, restore, restoring, busy, labels
} = useWorkbench()
onMounted(loadHistory)
</script>

<template>
<main class="records">
  <div class="section"><h2>历史任务</h2><button :disabled="loadingHistory||restoring" @click="openCleanup"><Trash2/>清理任务</button></div>
  <p v-if="loadingHistory" role="status">正在读取任务…</p>
  <p v-else-if="cleanupError" role="alert">{{cleanupError}}</p>
  <p v-else-if="!history.length">暂无任务记录。</p>
  <article v-for="row in history" :key="row.id" class="record">
    <div><strong>任务 {{row.id.slice(0,8)}}</strong><p class="muted">{{new Date(row.created_at).toLocaleString('zh-CN')}} · {{size(row.bytes)}}</p></div>
    <span class="status" :class="row.status">{{labels[row.status]}}</span>
    <button :disabled="busy||restoring||!ended(row.status)" @click="restore(row)">查看结果<ChevronRight/></button>
  </article>
  <button v-if="history.some(row=>!ended(row.status))" @click="loadHistory">刷新状态</button>
</main>
</template>
