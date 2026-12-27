<script setup lang="ts">
import type { TraceEvent } from '../types'

defineProps<{
  trace: TraceEvent[]
  running: boolean
  conflictCount: number
}>()

const statusClasses: Record<TraceEvent['status'], string> = {
  ok: 'border-l-blue-600 bg-slate-50 text-slate-700',
  warn: 'border-l-amber-500 bg-amber-50/70 text-amber-950',
  err: 'border-l-red-600 bg-red-50/80 text-red-950',
  pass: 'border-l-emerald-600 bg-emerald-50/80 text-emerald-950',
}

const titleClasses: Record<TraceEvent['status'], string> = {
  ok: 'text-blue-700',
  warn: 'text-amber-700',
  err: 'text-red-700',
  pass: 'text-emerald-700',
}
</script>

<template>
  <section class="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm space-y-3">
    <div class="flex items-center justify-between gap-2">
      <div>
        <h2 class="text-sm font-bold text-slate-900">③ Agent 校验证据流 (LangGraph SSE)</h2>
        <p class="text-xs text-slate-500 mt-0.5">Atomic 风格状态追踪：实时展示 RAG、估时与反思纠错</p>
      </div>
      <span
        class="text-xs font-bold px-2.5 py-0.5 rounded-full"
        :class="
          running
            ? 'bg-blue-100 text-blue-700'
            : conflictCount === 0
              ? 'bg-emerald-100 text-emerald-700'
              : 'bg-red-100 text-red-700'
        "
      >
        {{ running ? '流式执行中...' : conflictCount === 0 ? 'criteria_met' : `${conflictCount} 处冲突` }}
      </span>
    </div>

    <div v-if="trace.length === 0" class="text-xs text-slate-400 text-center py-6 bg-slate-50 rounded-xl border border-dashed border-slate-200">
      点击上方「运行 LangGraph Agent」查看实时节点流转
    </div>

    <div v-else class="space-y-2 max-h-[340px] overflow-y-auto pr-1">
      <div
        v-for="(item, idx) in trace"
        :key="idx"
        class="rounded-xl border border-slate-200 border-l-4 px-3 py-2 text-xs leading-relaxed"
        :class="statusClasses[item.status]"
      >
        <div class="font-bold" :class="titleClasses[item.status]">{{ item.node }}</div>
        <div class="mt-0.5 opacity-90">{{ item.detail }}</div>
      </div>
    </div>
  </section>
</template>
