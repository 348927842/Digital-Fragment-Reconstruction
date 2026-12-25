import { defineStore } from 'pinia'
import { computed, ref, watch } from 'vue'
import type { Piece } from '../types/workbench'

export const LIMIT = 64

export const useSelectionStore = defineStore('selection', () => {
  const pieces = ref<Piece[]>([])
  const marked = ref<string[]>([])
  const remaining = computed(() => LIMIT - pieces.value.length)
  const sources = computed(() => [...new Set(pieces.value.map(p => p.source))])
  watch(pieces, items => {
    const ids = new Set(items.map(p => p.id))
    marked.value = marked.value.filter(id => ids.has(id))
  }, { deep: true })
  return { pieces, marked, remaining, sources }
})
