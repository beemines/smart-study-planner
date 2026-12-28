<script setup lang="ts">
import {
  BookOutlined,
  CheckOutlined,
  ClockCircleOutlined,
  ExperimentOutlined,
  UndoOutlined,
} from '@ant-design/icons-vue'
import type { ScheduleBlock } from '../types'

const props = defineProps<{
  block: ScheduleBlock | null
}>()

const emit = defineEmits<{
  close: []
  toggleDone: [block: ScheduleBlock]
  adjustHours: [payload: { block: ScheduleBlock; hours: number }]
}>()

const diffMap: Record<string, { text: string; color: string }> = {
  easy: { text: '简单', color: 'green' },
  medium: { text: '中等', color: 'blue' },
  hard: { text: '困难', color: 'volcano' },
}

function onHoursChange(val: number | string | null) {
  if (!props.block || val === null) return
  const num = Number(val)
  if (!Number.isFinite(num)) return
  const snapped = Math.max(0.5, Math.min(8.0, Math.round(num * 2) / 2))
  emit('adjustHours', { block: props.block, hours: snapped })
}
</script>

<template>
  <a-drawer
    :open="Boolean(block)"
    title="任务详情与考纲溯源"
    placement="right"
    :width="400"
    @close="emit('close')"
  >
    <div v-if="block" class="space-y-4">
      <div>
        <div class="flex flex-wrap items-center gap-1.5 mb-2">
          <a-tag :color="block.course === '操作系统' ? 'purple' : 'blue'" class="!m-0">
            {{ block.course }}
          </a-tag>
          <a-tag :color="diffMap[block.difficulty]?.color || 'default'" class="!m-0">
            难度：{{ diffMap[block.difficulty]?.text || block.difficulty }}
          </a-tag>
          <a-tag v-if="block.is_done" color="success" class="!m-0">已完成</a-tag>
          <a-tag v-if="block.is_moved" color="warning" class="!m-0">已调整</a-tag>
        </div>

        <h3 class="text-base font-semibold text-[var(--text-primary)] leading-snug mb-1">
          {{ block.title }}
        </h3>
        <div class="flex items-center gap-1.5 text-xs text-[var(--text-secondary)] tabular-nums">
          <ClockCircleOutlined />
          <span>{{ block.date }} {{ block.start_time }} - {{ block.end_time }}</span>
          <span class="mx-1 opacity-40">|</span>
          <span>DDL: {{ block.ddl || '无' }}</span>
        </div>
      </div>

      <a-divider class="!my-2" />

      <div class="rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-hairline)] p-3.5 space-y-2.5">
        <div class="flex items-center justify-between text-xs">
          <span class="font-semibold text-[var(--text-primary)] inline-flex items-center gap-1.5">
            <ExperimentOutlined class="text-[#1677ff]" />
            PyTorch 估时推理
          </span>
          <span class="text-[var(--text-muted)] tabular-nums">置信度 {{ block.confidence.toFixed(2) }}</span>
        </div>

        <div class="flex items-center justify-between gap-2">
          <span class="text-xs text-[var(--text-secondary)]">预计学习时长</span>
          <div class="inline-flex items-center gap-1.5">
            <a-input-number
              :value="block.hours"
              :min="0.5"
              :max="8"
              :step="0.5"
              size="small"
              class="!w-20"
              @change="onHoursChange"
            />
            <span class="text-xs text-[var(--text-muted)]">h</span>
          </div>
        </div>

        <a-slider
          :value="block.hours"
          :min="0.5"
          :max="6"
          :step="0.5"
          :tooltip-open="false"
          :marks="{ 0.5: '0.5h', 2: '2h', 4: '4h', 6: '6h' }"
          class="codex-slider"
          @change="(v: any) => onHoursChange(v)"
        />

        <div class="text-xs text-[var(--text-secondary)]">
          先修依赖：{{ block.depends_on.length ? block.depends_on.join(', ') : '无（基础前置节点）' }}
        </div>
      </div>

      <div class="rounded-lg bg-[var(--bg-surface)] border border-[var(--border-hairline)] p-3.5 space-y-2">
        <div class="flex items-center justify-between text-xs">
          <span class="font-semibold text-[var(--text-primary)] inline-flex items-center gap-1.5">
            <BookOutlined class="text-[#1677ff]" />
            考纲出处（{{ block.rag_source || '默认考纲' }}）
          </span>
          <span class="text-[#1677ff] font-medium tabular-nums">
            相似度 {{ block.rag_similarity.toFixed(2) }}
          </span>
        </div>
        <p class="text-xs text-[var(--text-secondary)] leading-relaxed whitespace-pre-line mb-0">
          {{ block.rag_excerpt }}
        </p>
      </div>
    </div>

    <template #footer>
      <div v-if="block" class="flex items-center justify-between">
        <span class="text-xs text-[var(--text-muted)]">完成后局部重排将自动锁定</span>
        <a-button
          :type="block.is_done ? 'default' : 'primary'"
          @click="emit('toggleDone', block)"
        >
          <template #icon>
            <UndoOutlined v-if="block.is_done" />
            <CheckOutlined v-else />
          </template>
          {{ block.is_done ? '取消完成' : '标记已完成' }}
        </a-button>
      </div>
    </template>
  </a-drawer>
</template>
