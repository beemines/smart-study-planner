<script setup lang="ts">
import { computed } from 'vue'
import type { ConflictItem } from '../types'
import { CONFLICT_META, groupConflicts } from '../conflict'

const props = defineProps<{
  conflicts: ConflictItem[]
}>()

const emit = defineEmits<{
  locate: [blockId: string]
}>()

const groups = computed(() => groupConflicts(props.conflicts))

function locate(item: ConflictItem) {
  const id = item.block_ids[0]
  if (id) emit('locate', id)
}
</script>

<template>
  <div class="space-y-2">
    <div
      v-for="g in groups"
      :key="g.type"
      class="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5"
    >
      <div class="flex items-center gap-1.5 mb-1.5">
        <a-tag :color="CONFLICT_META[g.type].color" class="!m-0 !text-[11px] !leading-5">
          {{ CONFLICT_META[g.type].label }}
        </a-tag>
        <span class="text-[11px] text-[var(--text-muted)]">
          {{ g.items.length }} 处 · {{ CONFLICT_META[g.type].hint }}
        </span>
      </div>

      <div class="space-y-0.5">
        <button
          v-for="(item, i) in g.items"
          :key="i"
          type="button"
          class="w-full text-left px-2 py-1.5 rounded text-[12px] leading-snug text-[var(--text-secondary)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
          @click="locate(item)"
        >
          {{ item.detail }}
        </button>
      </div>
    </div>
  </div>
</template>
