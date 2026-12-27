<script setup lang="ts">
import type { ScheduleBlock } from '../types'

const props = defineProps<{
  block: ScheduleBlock | null
}>()

const emit = defineEmits<{
  close: []
  toggleDone: [block: ScheduleBlock]
  adjustHours: [payload: { block: ScheduleBlock; delta: number }]
}>()

const diffLabel: Record<string, string> = {
  easy: '简单 (Easy)',
  medium: '中等 (Medium)',
  hard: '困难 (Hard)',
}
</script>

<template>
  <div
    v-if="block"
    class="fixed inset-0 z-50 bg-slate-900/55 flex items-center justify-center p-4"
    @click.self="emit('close')"
  >
    <div class="bg-white border border-slate-200 rounded-2xl max-w-lg w-full p-5 shadow-2xl space-y-4">
      <div class="flex items-start justify-between gap-3">
        <div>
          <div class="flex flex-wrap items-center gap-1.5 mb-1.5">
            <span
              class="text-xs font-bold px-2 py-0.5 rounded-md text-white"
              :class="block.course === '操作系统' ? 'bg-violet-600' : 'bg-blue-600'"
            >
              {{ block.course }}
            </span>
            <span class="text-xs font-semibold px-2 py-0.5 rounded-md bg-slate-100 text-slate-700 border border-slate-200">
              {{ diffLabel[block.difficulty] || block.difficulty }}
            </span>
            <span
              v-if="block.is_moved"
              class="text-xs font-bold px-2 py-0.5 rounded-md bg-amber-500 text-white"
            >
              重排变动 Diff
            </span>
          </div>
          <h3 class="text-base font-bold text-slate-900">{{ block.title }}</h3>
          <p class="text-xs text-slate-500 mt-0.5 font-mono">
            {{ block.date }} {{ block.start_time }} - {{ block.end_time }} · DDL: {{ block.ddl || '无' }}
          </p>
        </div>
        <button
          class="text-xs px-2.5 py-1 rounded-lg border border-slate-200 text-slate-600 hover:bg-slate-100"
          @click="emit('close')"
        >
          关闭
        </button>
      </div>

      <!-- PyTorch Estimate Card -->
      <div class="rounded-xl bg-slate-50 border border-slate-200 p-3.5 space-y-2 text-xs">
        <div class="flex items-center justify-between font-bold text-slate-800">
          <span>🧠 PyTorch 本地估时模型推理</span>
          <span class="font-mono text-slate-500">置信度 {{ block.confidence.toFixed(2) }}</span>
        </div>
        <div class="flex items-center justify-between gap-2">
          <span class="text-slate-600">预测工时（微调后实时联动 MySQL 与红线校验）：</span>
          <div class="flex items-center gap-2">
            <button
              class="w-7 h-7 rounded-lg bg-white border border-slate-300 font-bold hover:bg-slate-100"
              @click="emit('adjustHours', { block, delta: -0.5 })"
            >
              -
            </button>
            <span class="font-mono font-bold text-sm w-12 text-center">{{ block.hours.toFixed(1) }}h</span>
            <button
              class="w-7 h-7 rounded-lg bg-white border border-slate-300 font-bold hover:bg-slate-100"
              @click="emit('adjustHours', { block, delta: 0.5 })"
            >
              +
            </button>
          </div>
        </div>
        <div class="text-slate-500">
          先修依赖：{{ block.depends_on.length ? block.depends_on.join(', ') : '无（首轮基础节点）' }}
        </div>
      </div>

      <!-- RAG Syllabus Citation Card -->
      <div class="rounded-xl bg-blue-50/60 border border-blue-200 p-3.5 space-y-1.5 text-xs">
        <div class="flex items-center justify-between font-bold text-blue-900">
          <span>📚 考纲知识库溯源 ({{ block.rag_source || '默认考纲' }})</span>
          <span class="font-mono text-blue-700">相似度 {{ block.rag_similarity.toFixed(2) }}</span>
        </div>
        <p class="text-slate-700 leading-relaxed whitespace-pre-line">{{ block.rag_excerpt }}</p>
      </div>

      <div class="flex items-center justify-between pt-3 border-t border-slate-200 text-xs">
        <span class="text-slate-500">勾选完成后，触发动态局部重排时将自动锁定</span>
        <button
          class="px-4 py-2 rounded-xl font-bold transition"
          :class="
            block.is_done
              ? 'bg-slate-100 text-slate-700 border border-slate-300 hover:bg-slate-200'
              : 'bg-emerald-600 text-white hover:bg-emerald-700'
          "
          @click="emit('toggleDone', block)"
        >
          {{ block.is_done ? '取消已完成' : '✓ 标记已完成 (锁定)' }}
        </button>
      </div>
    </div>
  </div>
</template>
