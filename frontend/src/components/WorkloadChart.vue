<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import * as echarts from 'echarts'

const props = defineProps<{
  dailyHours: Record<string, number>
  maxDailyHours: number
  isDark: boolean
  weekStartDate: string
}>()

const chartEl = ref<HTMLDivElement | null>(null)
let chart: echarts.ECharts | null = null

const WEEKDAYS = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']

function buildWeekDates(startIso: string) {
  const [y, m, d] = startIso.split('-').map(Number)
  const base = new Date(y, m - 1, d)
  return Array.from({ length: 7 }, (_, i) => {
    const dt = new Date(base.getFullYear(), base.getMonth(), base.getDate() + i)
    const key = `${dt.getFullYear()}-${String(dt.getMonth() + 1).padStart(2, '0')}-${String(dt.getDate()).padStart(2, '0')}`
    const label = `${WEEKDAYS[i]} ${String(dt.getMonth() + 1).padStart(2, '0')}/${String(dt.getDate()).padStart(2, '0')}`
    return { key, label }
  })
}

function renderChart() {
  if (!chart) return
  const allDates = buildWeekDates(props.weekStartDate)
  const activeDates = allDates.filter((d, i) => i < 5 || (props.dailyHours[d.key] || 0) > 0)
  const values = activeDates.map((d) => Number((props.dailyHours[d.key] || 0).toFixed(1)))
  const yMax = Math.max(6, Math.ceil(props.maxDailyHours + 1), Math.ceil(Math.max(0, ...values) + 1))

  const axisLineColor = props.isDark ? '#3a4254' : '#e5e7eb'
  const splitLineColor = props.isDark ? '#282f3e' : '#f3f4f6'
  const labelColor = props.isDark ? '#cbd5e1' : '#4b5563'
  const valueLabelColor = props.isDark ? '#f8fafc' : '#111827'

  chart.setOption({
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      backgroundColor: props.isDark ? '#1e222b' : '#111827',
      borderColor: props.isDark ? '#272c38' : 'transparent',
      borderWidth: 1,
      textStyle: { color: '#f9fafb', fontSize: 12 },
      formatter: (params: any) => {
        const p = params[0]
        const over = p.value > props.maxDailyHours ? '超出上限' : '正常'
        return `${p.name}<br/>学习时长：<b>${p.value} h</b>（${over}）`
      },
    },
    grid: { top: 32, right: 76, bottom: 32, left: 46 },
    xAxis: {
      type: 'category',
      data: activeDates.map((d) => d.label),
      axisLine: { lineStyle: { color: axisLineColor } },
      axisTick: { show: false },
      axisLabel: { color: labelColor, fontSize: 12 },
    },
    yAxis: {
      type: 'value',
      max: yMax,
      axisLabel: { color: labelColor, fontSize: 11.5, formatter: '{value}h' },
      splitLine: { lineStyle: { color: splitLineColor } },
    },
    series: [
      {
        type: 'bar',
        barWidth: 40,
        data: values.map((v) => ({
          value: v,
          itemStyle: {
            color: v > props.maxDailyHours ? '#ef4444' : props.isDark ? '#3b82f6' : '#1677ff',
            borderRadius: [5, 5, 0, 0],
          },
        })),
        label: {
          show: true,
          position: 'top',
          formatter: '{c}h',
          fontSize: 12,
          fontWeight: 600,
          color: valueLabelColor,
        },
        markLine: {
          symbol: 'none',
          lineStyle: { color: '#ef4444', width: 1.5, type: 'dashed' },
          label: {
            formatter: `上限 ${props.maxDailyHours.toFixed(1)}h`,
            color: '#ef4444',
            fontSize: 11.5,
            fontWeight: 600,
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

watch(() => [props.dailyHours, props.maxDailyHours, props.isDark, props.weekStartDate], renderChart, { deep: true })
</script>

<template>
  <div ref="chartEl" class="w-full h-full min-h-[320px]"></div>
</template>
