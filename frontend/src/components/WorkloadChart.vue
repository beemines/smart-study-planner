<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import * as echarts from 'echarts'

const props = defineProps<{
  dailyHours: Record<string, number>
  maxDailyHours: number
}>()

const chartEl = ref<HTMLDivElement | null>(null)
let chart: echarts.ECharts | null = null

const DATES = [
  { key: '2026-01-05', label: '周一 01/05' },
  { key: '2026-01-06', label: '周二 01/06' },
  { key: '2026-01-07', label: '周三 01/07' },
  { key: '2026-01-08', label: '周四 01/08' },
  { key: '2026-01-09', label: '周五 01/09' },
]

function renderChart() {
  if (!chart) return
  const values = DATES.map((d) => Number((props.dailyHours[d.key] || 0).toFixed(1)))
  const yMax = Math.max(6, props.maxDailyHours + 1, ...values)

  chart.setOption({
    tooltip: {
      trigger: 'axis',
      formatter: (params: any) => {
        const p = params[0]
        const over = p.value > props.maxDailyHours ? '（⚠️ 超出上限）' : '（✓ 正常）'
        return `${p.name}<br/>排程学习时长：<b>${p.value} h</b> ${over}`
      },
    },
    grid: { top: 28, right: 64, bottom: 26, left: 42 },
    xAxis: {
      type: 'category',
      data: DATES.map((d) => d.label),
      axisLine: { lineStyle: { color: '#cbd5e1' } },
      axisLabel: { color: '#475569', fontSize: 12 },
    },
    yAxis: {
      type: 'value',
      max: yMax,
      axisLabel: { color: '#64748b', formatter: '{value}h' },
      splitLine: { lineStyle: { color: '#f1f5f9' } },
    },
    series: [
      {
        type: 'bar',
        barWidth: 42,
        data: values.map((v) => ({
          value: v,
          itemStyle: {
            color: v > props.maxDailyHours ? '#dc2626' : '#2563eb',
            borderRadius: [7, 7, 0, 0],
          },
        })),
        label: {
          show: true,
          position: 'top',
          formatter: '{c}h',
          fontWeight: 700,
          color: '#0f172a',
        },
        markLine: {
          symbol: 'none',
          lineStyle: { color: '#dc2626', width: 2, type: 'dashed' },
          label: {
            formatter: `上限 ${props.maxDailyHours.toFixed(1)}h`,
            color: '#dc2626',
            fontWeight: 700,
          },
          data: [{ yAxis: props.maxDailyHours }],
        },
      },
    ],
  })
}

onMounted(() => {
  if (!chartEl.value) return
  chart = echarts.init(chartEl.value)
  renderChart()
  window.addEventListener('resize', handleResize)
})

function handleResize() {
  chart?.resize()
}

onBeforeUnmount(() => {
  window.removeEventListener('resize', handleResize)
  chart?.dispose()
})

watch(() => [props.dailyHours, props.maxDailyHours], renderChart, { deep: true })
</script>

<template>
  <div ref="chartEl" class="w-full h-44"></div>
</template>
