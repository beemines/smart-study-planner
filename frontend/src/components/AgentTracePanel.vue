<script setup lang="ts">
import type { TraceEvent } from '../types'

defineProps<{
  trace: TraceEvent[]
  running: boolean
  conflictCount: number
}>()

const dotColor: Record<TraceEvent['status'], string> = {
  ok: '#1677ff',
  warn: '#faad14',
  err: '#ff4d4f',
  pass: '#52c41a',
}
</script>

<template>
  <div class="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5 h-full flex flex-col min-h-0">
    <div class="flex items-center justify-between mb-2.5 shrink-0">
      <span class="text-[13px] font-semibold text-[var(--text-primary)]">Agent 执行轨迹</span>
      <a-badge v-if="running" status="processing" text="运行中" class="!text-xs" />
      <a-badge
        v-else-if="trace.length > 0 && conflictCount === 0"
        status="success"
        text="校验通过"
        class="!text-xs trace-success-pop"
      />
      <a-badge
        v-else-if="conflictCount > 0"
        status="error"
        :text="`${conflictCount} 处冲突`"
        class="!text-xs"
      />
      <span v-else class="text-xs text-[var(--text-muted)]">待执行</span>
    </div>

    <div
      v-if="trace.length === 0"
      class="text-xs text-[var(--text-muted)] text-center py-5 rounded-md border border-dashed border-[var(--border-hairline)] fade-in"
    >
      点击「生成计划」查看 LangGraph 节点流转
    </div>

    <div v-else class="flex-1 min-h-0 overflow-y-auto thin-scroll pr-1 pt-1">
      <a-timeline class="!mb-0">
        <a-timeline-item
          v-for="(item, idx) in trace"
          :key="idx"
          :color="dotColor[item.status]"
        >
          <div class="text-xs font-medium text-[var(--text-primary)] leading-snug">
            {{ item.node }}
          </div>
          <div class="text-[11px] text-[var(--text-secondary)] mt-0.5 leading-relaxed">
            {{ item.detail }}
          </div>
        </a-timeline-item>
      </a-timeline>
    </div>
  </div>
</template>
