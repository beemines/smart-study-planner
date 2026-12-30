<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { message, Modal, theme } from 'ant-design-vue'
import zhCN from 'ant-design-vue/es/locale/zh_CN'
import {
  AimOutlined,
  CalendarOutlined,
  CheckOutlined,
  DownloadOutlined,
  FileTextOutlined,
  LeftOutlined,
  PlayCircleOutlined,
  PlusOutlined,
  ReloadOutlined,
  RightOutlined,
  SwapOutlined,
  UndoOutlined,
  UploadOutlined,
  WarningOutlined,
} from '@ant-design/icons-vue'
import { Moon, Sun } from 'lucide-vue-next'
import ScheduleCalendar from './components/ScheduleCalendar.vue'
import WorkloadChart from './components/WorkloadChart.vue'
import AgentTracePanel from './components/AgentTracePanel.vue'
import TaskDetailModal from './components/TaskDetailModal.vue'
import ConflictPanel from './components/ConflictPanel.vue'
import ResizablePanel from './components/ResizablePanel.vue'
import { useResizable } from './composables/useResizable'
import { useCountUp } from './composables/useCountUp'
import {
  fetchDocs,
  fetchPresets,
  fetchVersions,
  patchBlockApi,
  replaceFixedSlotsApi,
  streamPlanApi,
  uploadSyllabusDoc,
  validateBlocksApi,
} from './api'
import type {
  ConflictItem,
  DemoPreset,
  EngineMode,
  FixedSlot,
  ScheduleBlock,
  ScheduleVersion,
  SyllabusDoc,
  TraceEvent,
} from './types'
import { CONFLICT_META } from './conflict'

function formatISO(d: Date): string {
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

function getMondayISO(refDate: Date): string {
  const day = refDate.getDay()
  const diff = day === 0 ? -6 : 1 - day
  const mon = new Date(refDate.getFullYear(), refDate.getMonth(), refDate.getDate() + diff)
  return formatISO(mon)
}

function addDaysISO(iso: string, delta: number): string {
  const [y, m, d] = iso.split('-').map(Number)
  const dt = new Date(y, m - 1, d + delta)
  return formatISO(dt)
}

const isDark = ref<boolean>(localStorage.getItem('ssp-theme') === 'dark')
const engine = ref<EngineMode>('ours_api')
const maxDailyHours = ref<number>(4.5)
const safeMaxHours = computed(() => {
  const n = Number(maxDailyHours.value)
  return Number.isFinite(n) && n >= 1 && n <= 12 ? n : 4.5
})
const promptText = ref<string>('')
const running = ref<boolean>(false)
const focusDate = ref<string>(getMondayISO(new Date()))
const weekStartDate = computed(() => {
  const [y, m, d] = focusDate.value.split('-').map(Number)
  return getMondayISO(new Date(y, m - 1, d))
})
const weekEndDate = computed(() => addDaysISO(weekStartDate.value, 4))

type StageTab = 'timeGridWeek' | 'timeGridDay' | 'dayGridMonth' | 'workload'
const activeStageTab = ref<StageTab>('timeGridWeek')

const WEEKDAY_SHORT = ['周日', '周一', '周二', '周三', '周四', '周五', '周六']
const navDateLabel = computed(() => {
  if (activeStageTab.value === 'dayGridMonth') {
    const [y, m] = focusDate.value.split('-')
    return `${y}年${m}月`
  }
  if (activeStageTab.value === 'timeGridDay') {
    const [y, m, d] = focusDate.value.split('-').map(Number)
    const wd = WEEKDAY_SHORT[new Date(y, m - 1, d).getDay()]
    return `${focusDate.value.slice(5).replace('-', '/')} ${wd}`
  }
  const s = weekStartDate.value.slice(5).replace('-', '/')
  const e = addDaysISO(weekStartDate.value, 6).slice(5).replace('-', '/')
  return `${s} - ${e}`
})

const presets = ref<DemoPreset[]>([])
const docs = ref<SyllabusDoc[]>([])
const activeDocIds = ref<string[]>([])

const fixedSlots = ref<FixedSlot[]>([])
const blocks = ref<ScheduleBlock[]>([])
const conflicts = ref<ConflictItem[]>([])
const dailyHours = ref<Record<string, number>>({})
const trace = ref<TraceEvent[]>([])
const retryCount = ref<number>(0)
const showConflicts = ref<boolean>(false)
const pendingUndo = ref<{
  blockId: string
  prev: { date: string; start_time: string; end_time: string; hours: number }
} | null>(null)

const sidebarWidth = ref<number>(340)
const sidebarResize = useResizable({
  axis: 'x',
  min: 280,
  max: 520,
  getSize: () => sidebarWidth.value,
  setSize: (s) => (sidebarWidth.value = s),
  onEnd: () => window.dispatchEvent(new Event('resize')),
})

const initLoading = ref<boolean>(true)
const planDoneFlash = ref<boolean>(false)
const conflictPulse = ref<boolean>(false)
let planFlashTimer: number | undefined
let conflictPulseTimer: number | undefined

const selectedBlockId = ref<string | null>(null)
const selectedBlock = computed(
  () => blocks.value.find((b) => b.id === selectedBlockId.value) || null
)

// 8 curated random palettes for generated study tasks (distinct, harmonious, no adjacent repeats)
const RANDOM_PALETTE_CLASSES = [
  'fc-ev-c0',
  'fc-ev-c1',
  'fc-ev-c2',
  'fc-ev-c3',
  'fc-ev-c4',
  'fc-ev-c5',
  'fc-ev-c6',
  'fc-ev-c7',
]

const blockColorMap = ref<Record<string, string>>({})

function assignRandomColors(list: ScheduleBlock[], forceShuffle = false) {
  const next: Record<string, string> = forceShuffle ? {} : { ...blockColorMap.value }
  let pool = [...RANDOM_PALETTE_CLASSES].sort(() => Math.random() - 0.5)
  let prevColor = ''
  for (const b of list) {
    if (!forceShuffle && next[b.id]) {
      prevColor = next[b.id]
      continue
    }
    if (pool.length === 0) {
      pool = [...RANDOM_PALETTE_CLASSES].sort(() => Math.random() - 0.5)
    }
    let pickIdx = pool.findIndex((c) => c !== prevColor)
    if (pickIdx === -1) pickIdx = 0
    const [chosen] = pool.splice(pickIdx, 1)
    next[b.id] = chosen
    prevColor = chosen
  }
  blockColorMap.value = next
}

// Add custom fixed slot modal (Google Calendar / Notion Calendar style single-click time selects)
const fixedModalOpen = ref(false)
const newFixed = ref({
  title: '',
  date: focusDate.value,
  start_time: '08:00',
  end_time: '10:00',
})

const TIME_SLOT_OPTIONS = (() => {
  const opts: Array<{ value: string; label: string }> = []
  for (let m = 8 * 60; m <= 22 * 60; m += 15) {
    const t = `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`
    opts.push({ value: t, label: t })
  }
  return opts
})()

const startTimeOptions = TIME_SLOT_OPTIONS.slice(0, -2) // 08:00 .. 21:30
const endTimeOptions = computed(() =>
  TIME_SLOT_OPTIONS.filter((o) => o.value > newFixed.value.start_time)
)

function handleFixedStartChange(val: string) {
  newFixed.value.start_time = val
  if (newFixed.value.end_time <= val) {
    const [h, m] = val.split(':').map(Number)
    const nextEnd = Math.min(22 * 60, h * 60 + m + 120)
    newFixed.value.end_time = `${String(Math.floor(nextEnd / 60)).padStart(2, '0')}:${String(nextEnd % 60).padStart(2, '0')}`
  }
}

const WEEKDAY_LABELS = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
const fixedDateOptions = computed(() => {
  const opts = WEEKDAY_LABELS.map((w, i) => {
    const dt = addDaysISO(weekStartDate.value, i)
    return { value: dt, label: `${w} ${dt.slice(5).replace('-', '/')}` }
  })
  const cur = newFixed.value.date
  if (cur && !opts.some((o) => o.value === cur)) {
    const [y, m, d] = cur.split('-').map(Number)
    const wd = WEEKDAY_LABELS[(new Date(y, m - 1, d).getDay() + 6) % 7]
    opts.unshift({ value: cur, label: `${wd} ${cur.slice(5).replace('-', '/')}` })
  }
  return opts
})

const doneCount = computed(() => blocks.value.filter((b) => b.is_done).length)
const donePercent = computed(() =>
  blocks.value.length ? Math.round((doneCount.value / blocks.value.length) * 100) : 0
)

const conflictTypeLabels = computed(() =>
  [...new Set(conflicts.value.map((c) => c.type))].map((t) => CONFLICT_META[t]?.label || t)
)

const totalHoursNum = computed(() => blocks.value.reduce((acc, b) => acc + b.hours, 0))
const animatedTotalHours = useCountUp(() => totalHoursNum.value)
const animatedDonePercent = useCountUp(() => donePercent.value)
const animatedRetryRound = useCountUp(() => retryCount.value + 1)

watch(
  () => conflicts.value.length,
  (nv, ov) => {
    if (nv > ov) {
      conflictPulse.value = true
      window.clearTimeout(conflictPulseTimer)
      conflictPulseTimer = window.setTimeout(() => (conflictPulse.value = false), 600)
    }
  }
)

const sliderMarks = {
  2: '2h',
  4: '4h',
  8: '8h',
  12: '12h',
}

const engineOptions = [
  { value: 'ours_api', label: 'DeepSeek + 反思闭环' },
  { value: 'baseline_zero', label: 'Zero-shot 基线对比' },
]

const stageTabOptions = [
  { label: '周视图', value: 'timeGridWeek' },
  { label: '日视图', value: 'timeGridDay' },
  { label: '月视图', value: 'dayGridMonth' },
  { label: '负荷分布', value: 'workload' },
]

const antTheme = computed(() => ({
  algorithm: isDark.value ? theme.darkAlgorithm : theme.defaultAlgorithm,
  token: {
    colorPrimary: isDark.value ? '#3b82f6' : '#1677ff',
    borderRadius: 6,
    colorBgContainer: isDark.value ? '#161920' : '#ffffff',
    colorBgElevated: isDark.value ? '#1e222b' : '#ffffff',
    colorBorderSecondary: isDark.value ? '#272c38' : '#e5e7eb',
    fontSize: 13,
  },
}))

function toggleTheme() {
  isDark.value = !isDark.value
  localStorage.setItem('ssp-theme', isDark.value ? 'dark' : 'light')
}

function shiftNav(dir: -1 | 1) {
  if (activeStageTab.value === 'dayGridMonth') {
    const [y, m] = focusDate.value.split('-').map(Number)
    const next = new Date(y, m - 1 + dir, 1)
    focusDate.value = formatISO(next)
  } else if (activeStageTab.value === 'timeGridDay') {
    focusDate.value = addDaysISO(focusDate.value, dir)
  } else {
    focusDate.value = addDaysISO(weekStartDate.value, dir * 7)
  }
  newFixed.value.date = weekStartDate.value
}

function jumpActivePlanWeek() {
  if (blocks.value.length > 0 && blocks.value[0].date) {
    const [y, m, d] = blocks.value[0].date.split('-').map(Number)
    focusDate.value = getMondayISO(new Date(y, m - 1, d))
  } else {
    focusDate.value = getMondayISO(new Date())
  }
  newFixed.value.date = weekStartDate.value
}

function handleMaxHoursChange(val: number | string | null) {
  if (val === null || val === '') return
  const num = Number(val)
  if (!Number.isFinite(num)) return
  const clamped = Math.max(1, Math.min(12, Math.round(num * 2) / 2))
  maxDailyHours.value = clamped
  revalidateLocal()
}

function toggleDoc(id: string) {
  if (activeDocIds.value.includes(id)) {
    activeDocIds.value = activeDocIds.value.filter((x) => x !== id)
  } else {
    activeDocIds.value = [...activeDocIds.value, id]
  }
}

async function handleBeforeUpload(file: File) {
  try {
    const cleanName = file.name.replace(/\.[^.]+$/, '')
    const course = cleanName.includes('操作')
      ? '操作系统'
      : cleanName.includes('深度')
        ? '深度学习'
        : cleanName.slice(0, 40)
    const res = await uploadSyllabusDoc(file, course)
    docs.value = [res.doc, ...docs.value]
    activeDocIds.value = [...activeDocIds.value, res.doc.id]
    message.success(`已入库《${res.doc.filename}》（${res.doc.chunk_count} 段向量切片）`)
  } catch (err: any) {
    message.error(`上传失败：${err.message}`)
  }
  return false
}

async function persistFixedSlots(nextSlots: FixedSlot[]) {
  fixedSlots.value = nextSlots
  try {
    const res = await replaceFixedSlotsApi(nextSlots, safeMaxHours.value)
    conflicts.value = res.conflicts
    dailyHours.value = res.daily_hours
  } catch {
    await revalidateLocal()
  }
}

async function addCustomFixedSlot() {
  const title = newFixed.value.title.trim()
  if (!title) {
    message.warning('请输入固定日程名称')
    return
  }
  const { start_time, end_time } = newFixed.value
  if (!start_time || !end_time) {
    message.warning('请选择起止时间')
    return
  }
  if (start_time < '08:00' || end_time > '22:00') {
    message.warning('固定日程时间需在日历可展示时段 08:00 - 22:00 内')
    return
  }
  if (start_time >= end_time) {
    message.warning('结束时间必须晚于开始时间')
    return
  }
  const clashExisting = fixedSlots.value.find(
    (f) => f.date === newFixed.value.date && start_time < f.end_time && f.start_time < end_time
  )
  if (clashExisting) {
    message.warning(`与已有固定日程「${clashExisting.title}」(${clashExisting.start_time}-${clashExisting.end_time}) 时间重叠`)
    return
  }
  const next: FixedSlot[] = [
    ...fixedSlots.value,
    {
      id: `fx_custom_${Date.now()}`,
      date: newFixed.value.date,
      start_time,
      end_time,
      title,
      is_new: false,
    },
  ]
  newFixed.value.title = ''
  fixedModalOpen.value = false
  await persistFixedSlots(next)
  message.success(`已添加固定日程「${title}」(${newFixed.value.date} ${start_time}-${end_time})`)
}

function handleSelectSlot(payload: { date: string; start_time: string; end_time: string }) {
  newFixed.value.title = ''
  newFixed.value.date = payload.date
  newFixed.value.start_time = payload.start_time
  newFixed.value.end_time = payload.end_time
  fixedModalOpen.value = true
}

async function clearAllFixedSlots() {
  fixedModalOpen.value = false
  await persistFixedSlots([])
  message.info('已清空全部固定课表')
}

async function restoreDemoFixedSlots() {
  try {
    const p = await fetchPresets(weekStartDate.value)
    fixedModalOpen.value = false
    await persistFixedSlots(p.fixed_slots)
    message.success('已恢复本周示例固定课表')
  } catch {
    message.error('恢复失败')
  }
}

function handleSelectFixed(fixedId: string) {
  const target = fixedSlots.value.find((f) => f.id === fixedId)
  if (!target) return
  Modal.confirm({
    title: '管理固定日程',
    content: `确定删除「${target.title}」（${target.date} ${target.start_time}-${target.end_time}）吗？`,
    okText: '删除',
    okType: 'danger',
    cancelText: '取消',
    async onOk() {
      const next = fixedSlots.value.filter((f) => f.id !== fixedId)
      await persistFixedSlots(next)
      message.success(`已删除「${target.title}」`)
    },
  })
}

async function hydrateDefaultsIfEmpty() {
  if (docs.value.length > 0 && presets.value.length > 0) return
  try {
    const [p, d] = await Promise.all([fetchPresets(weekStartDate.value), fetchDocs()])
    if (presets.value.length === 0) presets.value = p.presets
    if (docs.value.length === 0) {
      docs.value = d.docs
      activeDocIds.value = d.docs.map((x) => x.id)
    }
  } catch {
    // ignore
  }
}

async function runAgent(mode: 'plan' | 'replan' = 'plan') {
  if (running.value) return
  running.value = true
  trace.value = []

  try {
    await hydrateDefaultsIfEmpty()
    // On fresh plan, keep user's permanent fixed slots and clear temporary LLM-extracted slots from prior runs
    const requestFixedSlots =
      mode === 'plan' ? fixedSlots.value.filter((f) => !f.is_new) : fixedSlots.value
    await streamPlanApi(
      {
        user_query: promptText.value || '本周三考深度学习、周五考操作系统，每天最多学 4.5 小时',
        mode,
        engine: engine.value,
        start_date: weekStartDate.value,
        end_date: weekEndDate.value,
        max_daily_hours: safeMaxHours.value,
        fixed_slots: requestFixedSlots,
        existing_blocks: mode === 'replan' ? blocks.value : [],
        active_doc_ids: activeDocIds.value,
      },
      {
        onTrace(ev) {
          trace.value = [...trace.value, ev]
        },
        onFinal(data) {
          if (typeof data.max_daily_hours === 'number' && Number.isFinite(data.max_daily_hours)) {
            maxDailyHours.value = data.max_daily_hours
          }
          fixedSlots.value = data.fixed_slots
          blocks.value = data.blocks
          assignRandomColors(data.blocks, mode === 'plan')
          pendingUndo.value = null
          conflicts.value = data.conflicts
          dailyHours.value = data.daily_hours
          retryCount.value = data.retry_count
          if (data.conflicts.length === 0) {
            message.success('排程已更新，0 冲突通过硬约束校验')
          } else {
            message.warning(`检出 ${data.conflicts.length} 处硬约束冲突`)
          }
          planDoneFlash.value = true
          window.clearTimeout(planFlashTimer)
          planFlashTimer = window.setTimeout(() => (planDoneFlash.value = false), 1400)
        },
      }
    )
  } catch (err: any) {
    message.error(`连接后端失败：${err.message}`)
  } finally {
    running.value = false
  }
}

function applyPreset(preset: DemoPreset) {
  promptText.value = preset.query
  if (preset.mode === 'replan' && engine.value === 'baseline_zero') {
    engine.value = 'ours_api'
  }
  runAgent(preset.mode)
}

function loadLatestVersion(v: ScheduleVersion) {
  engine.value = v.engine
  maxDailyHours.value = v.max_daily_hours
  promptText.value = v.user_query
  fixedSlots.value = v.fixed_slots || []
  blocks.value = v.blocks || []
  assignRandomColors(blocks.value, false)
  pendingUndo.value = null
  conflicts.value = v.conflicts || []
  trace.value = v.trace || []
  retryCount.value = v.retry_count || 0
  if (blocks.value.length > 0 && blocks.value[0].date) {
    const [y, m, d] = blocks.value[0].date.split('-').map(Number)
    focusDate.value = getMondayISO(new Date(y, m - 1, d))
    newFixed.value.date = weekStartDate.value
  }
  revalidateLocal()
}

async function revalidateLocal() {
  if (!blocks.value.length) return
  try {
    const res = await validateBlocksApi(blocks.value, fixedSlots.value, safeMaxHours.value)
    if (Array.isArray(res.conflicts)) {
      conflicts.value = res.conflicts
    }
    if (res.daily_hours) {
      dailyHours.value = res.daily_hours
    }
  } catch {
    // ignore transient validation errors
  }
}

async function handleDragBlock(payload: {
  id: string
  date: string
  start_time: string
  end_time: string
  hours: number
}) {
  const target = blocks.value.find((b) => b.id === payload.id)
  if (!target) return
  const prev = {
    date: target.date,
    start_time: target.start_time,
    end_time: target.end_time,
    hours: target.hours,
  }
  pendingUndo.value = { blockId: payload.id, prev }
  target.date = payload.date
  target.start_time = payload.start_time
  target.end_time = payload.end_time
  target.hours = payload.hours
  target.is_moved = true

  try {
    const res = await patchBlockApi(payload.id, {
      date: payload.date,
      start_time: payload.start_time,
      end_time: payload.end_time,
      hours: payload.hours,
      max_daily_hours: safeMaxHours.value,
    })
    conflicts.value = res.conflicts
    dailyHours.value = res.daily_hours
    if (res.conflicts.length === 0) {
      message.success(`已调整至 ${payload.date} ${payload.start_time}-${payload.end_time}（0 冲突）`)
    } else {
      message.warning(`调整后触发 ${res.conflicts.length} 处硬约束冲突`)
    }
  } catch {
    await revalidateLocal()
  }
}

async function handleToggleDone(blk: ScheduleBlock) {
  blk.is_done = !blk.is_done
  blk.is_locked = blk.is_done
  try {
    const res = await patchBlockApi(blk.id, {
      is_done: blk.is_done,
      is_locked: blk.is_locked,
      max_daily_hours: safeMaxHours.value,
    })
    conflicts.value = res.conflicts
    dailyHours.value = res.daily_hours
    message.success(blk.is_done ? `已完成并锁定：${blk.title}` : `已恢复待办：${blk.title}`)
  } catch {
    message.info('状态已更新')
  }
}

async function handleAdjustHours(payload: { block: ScheduleBlock; hours: number }) {
  payload.block.hours = payload.hours
  const [sh, sm] = payload.block.start_time.split(':').map(Number)
  const endMin = Math.min(22 * 60, sh * 60 + sm + Math.round(payload.hours * 60))
  payload.block.end_time = `${String(Math.floor(endMin / 60)).padStart(2, '0')}:${String(endMin % 60).padStart(2, '0')}`
  try {
    const res = await patchBlockApi(payload.block.id, {
      hours: payload.hours,
      end_time: payload.block.end_time,
      max_daily_hours: safeMaxHours.value,
    })
    conflicts.value = res.conflicts
    dailyHours.value = res.daily_hours
  } catch {
    await revalidateLocal()
  }
}

async function undoLastDrag() {
  const u = pendingUndo.value
  if (!u) return
  const target = blocks.value.find((b) => b.id === u.blockId)
  if (!target) return
  target.date = u.prev.date
  target.start_time = u.prev.start_time
  target.end_time = u.prev.end_time
  target.hours = u.prev.hours
  target.is_moved = false
  pendingUndo.value = null
  try {
    const res = await patchBlockApi(u.blockId, {
      date: u.prev.date,
      start_time: u.prev.start_time,
      end_time: u.prev.end_time,
      hours: u.prev.hours,
      max_daily_hours: safeMaxHours.value,
    })
    conflicts.value = res.conflicts
    dailyHours.value = res.daily_hours
    message.success('已撤销上次调整')
  } catch {
    await revalidateLocal()
  }
}

function autoFixConflicts() {
  engine.value = 'ours_api'
  if (maxDailyHours.value < 4.0) maxDailyHours.value = 4.0
  runAgent('plan')
}

onMounted(async () => {
  try {
    const [p, d, v] = await Promise.all([
      fetchPresets(weekStartDate.value),
      fetchDocs(),
      fetchVersions(),
    ])
    presets.value = p.presets
    docs.value = d.docs
    activeDocIds.value = d.docs.map((x) => x.id)

    if (v.versions.length > 0) {
      loadLatestVersion(v.versions[0])
    } else {
      fixedSlots.value = p.fixed_slots
      if (p.presets.length > 0) {
        promptText.value = p.presets[0].query
        await runAgent('plan')
      }
    }
  } catch {
    message.error('未连接到后端服务，请确认 8000 端口已启动')
  } finally {
    initLoading.value = false
  }
})
</script>

<template>
  <a-config-provider :locale="zhCN" :theme="antTheme">
    <div
      :class="[
        isDark ? 'theme-dark' : '',
        'lg:h-screen lg:overflow-hidden min-h-screen w-full flex flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)]',
      ]"
    >
      <!-- Minimalist Flat Top Bar (48px) -->
      <header class="h-12 shrink-0 bg-[var(--bg-surface)] border-b border-[var(--border-hairline)] px-4 flex items-center justify-between gap-3">
        <div class="flex items-center gap-2.5 min-w-0">
          <div class="w-7 h-7 rounded-md bg-[var(--text-primary)] text-[var(--bg-surface)] flex items-center justify-center shrink-0">
            <CalendarOutlined class="text-[13px]" />
          </div>
          <span class="text-[14px] font-semibold tracking-tight text-[var(--text-primary)] truncate">
            Smart Study Planner
          </span>
        </div>

        <div class="flex items-center gap-2 shrink-0">
          <a-select
            v-model:value="engine"
            :options="engineOptions"
            size="small"
            class="!w-44"
            @change="() => runAgent('plan')"
          />

          <a-tooltip :title="isDark ? '切换浅色模式' : '切换深色模式'">
            <button
              type="button"
              :aria-label="isDark ? '切换浅色模式' : '切换深色模式'"
              class="w-7 h-7 rounded-md border inline-flex items-center justify-center transition-colors cursor-pointer"
              :class="
                isDark
                  ? 'bg-[#1e222b] border-[#323846] text-[#f3f4f6] hover:bg-[#282e3b]'
                  : 'bg-white border-[#d9dde3] text-[#374151] hover:bg-[#f3f4f6] hover:text-[#111827]'
              "
              @click="toggleTheme"
            >
              <Sun v-if="isDark" :size="14" :stroke-width="2" />
              <Moon v-else :size="14" :stroke-width="2" />
            </button>
          </a-tooltip>

          <a-button size="small" href="/api/export/ics">
            <template #icon><DownloadOutlined /></template>
            导出 .ics
          </a-button>
        </div>
      </header>

      <!-- Responsive Full-Viewport Workspace -->
      <div class="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
        <!-- Left Sidebar -->
        <aside
          class="sidebar-resizable shrink-0 lg:h-full lg:overflow-y-auto thin-scroll border-b lg:border-b-0 border-[var(--border-hairline)] p-3.5 space-y-3 bg-[var(--bg-canvas)]"
          :style="{ '--sidebar-w': `${sidebarWidth}px` }"
        >
          <template v-if="initLoading">
            <div class="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5">
              <a-skeleton active :title="false" :paragraph="{ rows: 3 }" />
            </div>
            <div class="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5">
              <a-skeleton active :title="false" :paragraph="{ rows: 2 }" />
            </div>
            <div class="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5">
              <a-skeleton active :title="false" :paragraph="{ rows: 3 }" />
            </div>
          </template>
          <template v-else>
          <!-- Panel 1: Planning Prompt -->
          <ResizablePanel :min="200" :max="560">
            <div class="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5 flex flex-col space-y-2.5 h-full">
              <div class="flex items-center justify-between shrink-0">
                <span class="text-[13px] font-semibold text-[var(--text-primary)]">学习目标与排程</span>
                <span class="text-[11px] text-[var(--text-muted)]">支持任意科目与日期</span>
              </div>

              <div v-if="presets.length" class="flex flex-wrap gap-1.5 shrink-0">
                <a-button
                  v-for="p in presets"
                  :key="p.id"
                  size="small"
                  @click="applyPreset(p)"
                >
                  <template #icon>
                    <AimOutlined v-if="p.mode === 'plan'" />
                    <SwapOutlined v-else />
                  </template>
                  {{ p.label }}
                </a-button>
              </div>

              <div class="flex-1 min-h-0">
                <a-textarea
                  v-model:value="promptText"
                  :rows="3"
                  placeholder="输入任意科目、考试/作业截止日、突发会议（如：周三考高数、周五交数据库实验、周二下午有体育课）..."
                  class="!h-full !text-[12.5px]"
                  :style="{ resize: 'none' }"
                />
              </div>

              <div class="flex items-center justify-end gap-2 shrink-0">
                <a-button
                  size="small"
                  :disabled="running || blocks.length === 0"
                  @click="runAgent('replan')"
                >
                  <template #icon><ReloadOutlined /></template>
                  局部重排
                </a-button>
                <a-button
                  size="small"
                  type="primary"
                  :loading="running"
                  :class="{ 'btn-success-flash': planDoneFlash }"
                  @click="runAgent('plan')"
                >
                  <template #icon>
                    <CheckOutlined v-if="planDoneFlash" />
                    <PlayCircleOutlined v-else />
                  </template>
                  {{ running ? '规划中' : '生成计划' }}
                </a-button>
              </div>
            </div>
          </ResizablePanel>

          <!-- Panel 2: Daily Hours Limit -->
          <ResizablePanel :min="140" :max="320">
            <div class="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5 h-full">
              <div class="flex items-center justify-between gap-2 mb-1">
                <span class="text-[13px] font-semibold text-[var(--text-primary)]">每日学习时长上限</span>
                <div class="inline-flex items-center gap-1 shrink-0">
                  <a-input-number
                    :value="safeMaxHours"
                    :min="1"
                    :max="12"
                    :step="0.5"
                    :precision="1"
                    size="small"
                    class="!w-[68px]"
                    @change="handleMaxHoursChange"
                  />
                  <span class="text-xs text-[var(--text-muted)]">h/天</span>
                </div>
              </div>

              <a-slider
                :value="safeMaxHours"
                :min="1"
                :max="12"
                :step="0.5"
                :tooltip-open="false"
                :marks="sliderMarks"
                class="codex-slider"
                @change="(v: any) => handleMaxHoursChange(v)"
              />
            </div>
          </ResizablePanel>

          <!-- Panel 3: Syllabus Docs -->
          <ResizablePanel :min="160" :max="480">
            <div class="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5 flex flex-col h-full min-h-0">
              <div class="flex items-center justify-between mb-2 shrink-0">
                <span class="text-[13px] font-semibold text-[var(--text-primary)]">考纲知识库</span>
                <a-upload
                  accept=".pdf,.md,.txt"
                  :show-upload-list="false"
                  :before-upload="handleBeforeUpload"
                >
                  <a-button type="link" size="small" class="!px-0 !h-auto !text-xs">
                    <template #icon><UploadOutlined /></template>
                    上传考纲
                  </a-button>
                </a-upload>
              </div>

              <div class="space-y-1.5 flex-1 min-h-0 overflow-y-auto thin-scroll">
                <div
                  v-for="doc in docs"
                  :key="doc.id"
                  class="flex items-center justify-between px-2.5 py-1.5 rounded-md border text-xs cursor-pointer transition-colors"
                  :class="
                    activeDocIds.includes(doc.id)
                      ? 'border-[#1677ff]/50 bg-[#1677ff]/10 text-[var(--text-primary)]'
                      : 'border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-muted)]'
                  "
                  @click="toggleDoc(doc.id)"
                >
                  <span class="inline-flex items-center gap-1.5 truncate">
                    <FileTextOutlined
                      :class="activeDocIds.includes(doc.id) ? 'text-[#1677ff]' : ''"
                    />
                    <span class="truncate">{{ doc.filename }}</span>
                  </span>
                  <span class="text-[11px] tabular-nums shrink-0 ml-2 opacity-75">
                    {{ doc.chunk_count }}段
                  </span>
                </div>
              </div>
            </div>
          </ResizablePanel>

          <!-- Panel 4: Agent Trace -->
          <ResizablePanel :min="160" :max="480">
            <AgentTracePanel :trace="trace" :running="running" :conflict-count="conflicts.length" />
          </ResizablePanel>
          </template>
        </aside>

        <!-- Sidebar width drag handle (desktop only) -->
        <div
          class="hidden lg:flex shrink-0 w-[7px] cursor-col-resize items-stretch justify-center border-l border-[var(--border-hairline)] hover:bg-[var(--brand-primary)]/15 transition-colors touch-none select-none"
          title="拖动调整侧栏宽度"
          @pointerdown="sidebarResize.start"
        ></div>

        <!-- Right Main Canvas -->
        <main class="flex-1 min-w-0 min-h-0 flex flex-col p-3.5 gap-3 overflow-hidden">
          <!-- Compact Unified Metric Strip -->
          <div class="shrink-0 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-2.5 grid grid-cols-2 sm:grid-cols-4 gap-3 items-center">
            <div class="sm:border-r sm:border-[var(--border-hairline)] sm:pr-3">
              <div class="text-[11px] text-[var(--text-muted)]">硬约束状态</div>
              <div class="mt-0.5">
                <a-badge
                  v-if="conflicts.length === 0"
                  status="success"
                  text="0 冲突 · 通过"
                  class="!font-semibold !text-[13px]"
                />
                <a-badge
                  v-else
                  status="error"
                  :text="`${conflicts.length} 处冲突`"
                  class="!font-semibold !text-[13px]"
                />
              </div>
            </div>

            <div class="sm:border-r sm:border-[var(--border-hairline)] sm:pr-3">
              <div class="text-[11px] text-[var(--text-muted)]">本周总工时</div>
              <div class="text-[15px] font-semibold text-[var(--text-primary)] tabular-nums">
                {{ animatedTotalHours.toFixed(1) }} <span class="text-xs font-normal text-[var(--text-muted)]">h</span>
              </div>
            </div>

            <div class="sm:border-r sm:border-[var(--border-hairline)] sm:pr-3">
              <div class="text-[11px] text-[var(--text-muted)]">反思收敛轮次</div>
              <div class="text-[14px] font-semibold text-[var(--text-primary)] tabular-nums">
                第 {{ Math.round(animatedRetryRound) }} 轮
              </div>
            </div>

            <div>
              <div class="flex items-center justify-between text-[11px] text-[var(--text-muted)] mb-1">
                <span>完成进度</span>
                <span class="font-medium text-[var(--text-primary)] tabular-nums">
                  {{ doneCount }}/{{ blocks.length }} ({{ Math.round(animatedDonePercent) }}%)
                </span>
              </div>
              <a-progress
                :percent="donePercent"
                :show-info="false"
                :stroke-width="5"
                :stroke-color="isDark ? '#3b82f6' : '#1677ff'"
                :trail-color="isDark ? '#272c38' : '#e5e7eb'"
                class="!mb-0"
              />
            </div>
          </div>

          <!-- Conditional Conflict Banner + Grouped Detail Panel -->
          <div
            v-if="conflicts.length > 0"
            class="shrink-0 rounded-lg border border-[#ef4444]/40 bg-[#ef4444]/[0.06] px-3 py-2 space-y-2"
            :class="{ 'conflict-shake': conflictPulse }"
          >
            <div class="flex items-center justify-between gap-3 flex-nowrap min-w-0">
              <div class="flex items-center gap-2 min-w-0">
                <WarningOutlined class="text-[#ef4444] shrink-0 text-[15px]" />
                <div class="min-w-0">
                  <div class="text-[12.5px] font-semibold text-[var(--text-primary)] leading-tight">
                    检出 {{ conflicts.length }} 处硬约束冲突
                  </div>
                  <div class="text-[11px] text-[var(--text-muted)] truncate">
                    {{ conflictTypeLabels.join(' · ') }}
                  </div>
                </div>
              </div>
              <div class="flex items-center gap-2 shrink-0">
                <a-button size="small" @click="showConflicts = !showConflicts">
                  {{ showConflicts ? '收起' : '查看详情' }}
                </a-button>
                <a-button type="primary" danger size="small" @click="autoFixConflicts">
                  自动反思修复
                </a-button>
              </div>
            </div>

            <ConflictPanel
              v-if="showConflicts"
              :conflicts="conflicts"
              @locate="(id: string) => (selectedBlockId = id)"
            />
          </div>

          <!-- Main Adaptive Card -->
          <div class="flex-1 min-h-0 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5 flex flex-col gap-2.5 overflow-hidden">
            <!-- View Switcher + Week Navigator + Dynamic Course Legend -->
            <div class="shrink-0 flex flex-wrap items-center justify-between gap-2">
              <div class="flex flex-wrap items-center gap-2">
                <a-segmented
                  v-model:value="activeStageTab"
                  :options="stageTabOptions"
                  size="small"
                />

                <!-- Context-Aware Date Navigator -->
                <div class="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1 py-0.5 text-xs">
                  <button
                    type="button"
                    class="w-5 h-5 inline-flex items-center justify-center rounded hover:bg-[var(--bg-surface)] text-[var(--text-secondary)] cursor-pointer"
                    @click="shiftNav(-1)"
                  >
                    <LeftOutlined class="text-[10px]" />
                  </button>
                  <button
                    type="button"
                    class="px-1.5 text-[11.5px] font-medium tabular-nums text-[var(--text-primary)] cursor-pointer"
                    title="点击回到当前计划周"
                    @click="jumpActivePlanWeek"
                  >
                    {{ navDateLabel }}
                  </button>
                  <button
                    type="button"
                    class="w-5 h-5 inline-flex items-center justify-center rounded hover:bg-[var(--bg-surface)] text-[var(--text-secondary)] cursor-pointer"
                    @click="shiftNav(1)"
                  >
                    <RightOutlined class="text-[10px]" />
                  </button>
                </div>
              </div>

              <div class="flex flex-wrap items-center gap-2.5 text-[11.5px] text-[var(--text-secondary)]">
                <template v-if="activeStageTab !== 'workload'">
                  <a-button type="primary" size="small" @click="fixedModalOpen = true">
                    <template #icon><PlusOutlined /></template>
                    添加固定日程
                  </a-button>
                  <span class="mx-0.5 h-3 w-px bg-[var(--border-hairline)]"></span>
                  <span class="inline-flex items-center gap-1" title="学习任务（随机配色）">
                    <span class="w-2 h-2 rounded-full bg-[#1677ff]"></span>学习任务
                  </span>
                  <span class="inline-flex items-center gap-1" title="已完成并锁定">
                    <span class="w-2 h-2 rounded-full bg-[#10b981]"></span>已完成
                  </span>
                  <span class="inline-flex items-center gap-1" title="存在硬约束冲突">
                    <span class="w-2 h-2 rounded-full bg-[#ef4444]"></span>冲突
                  </span>
                  <span
                    class="inline-flex items-center gap-1"
                    title="灰色块=固定课表：点击可删除；点击日历空白处可快速添加"
                  >
                    <span class="w-2 h-2 rounded-full bg-[#94a3b8]"></span>固定
                  </span>
                </template>
                <span v-else class="text-[11.5px] text-[var(--text-secondary)]">
                  虚线为每日上限 {{ safeMaxHours.toFixed(1) }}h/天
                </span>
              </div>
            </div>

            <!-- Adaptive Calendar or Workload Chart -->
            <div class="relative flex-1 min-h-[420px] lg:min-h-0 overflow-hidden">
              <ScheduleCalendar
                v-if="activeStageTab !== 'workload'"
                :blocks="blocks"
                :fixed-slots="fixedSlots"
                :conflicts="conflicts"
                :view-mode="activeStageTab"
                :focus-date="focusDate"
                :block-color-map="blockColorMap"
                @select-block="(id) => (selectedBlockId = id)"
                @select-fixed="handleSelectFixed"
                @drag-block="handleDragBlock"
                @select-slot="handleSelectSlot"
              />
              <WorkloadChart
                v-else
                :daily-hours="dailyHours"
                :max-daily-hours="safeMaxHours"
                :is-dark="isDark"
                :week-start-date="weekStartDate"
              />

              <!-- First-use Empty State Hint -->
              <div
                v-if="activeStageTab !== 'workload' && blocks.length === 0 && !running"
                class="pointer-events-none absolute inset-0 flex items-center justify-center"
              >
                <div class="text-center space-y-1.5 px-6 fade-in">
                  <div class="text-[13px] font-medium text-[var(--text-secondary)]">
                    还没有排程计划
                  </div>
                  <div class="text-[12px] text-[var(--text-muted)]">
                    在左侧输入学习目标或点击预设场景，再点「生成计划」
                  </div>
                </div>
              </div>

              <!-- Undo Last Drag / Resize -->
              <a-button
                v-if="pendingUndo"
                size="small"
                class="!absolute !bottom-4 !right-4 z-20 shadow-md"
                @click="undoLastDrag"
              >
                <template #icon><UndoOutlined /></template>
                撤销上次调整
              </a-button>
            </div>
          </div>
        </main>
      </div>

      <!-- Right Slide-out Task Drawer -->
      <TaskDetailModal
        :block="selectedBlock"
        @close="selectedBlockId = null"
        @toggle-done="handleToggleDone"
        @adjust-hours="handleAdjustHours"
      />

      <!-- Manage Fixed Class / Meeting Modal -->
      <a-modal
        v-model:open="fixedModalOpen"
        title="添加固定日程（课表 / 会议）"
        ok-text="添加并校验"
        cancel-text="取消"
        :width="400"
        @ok="addCustomFixedSlot"
      >
        <div class="space-y-3 pt-2">
          <div>
            <div class="text-xs text-[var(--text-secondary)] mb-1">日程名称</div>
            <a-input
              v-model:value="newFixed.title"
              autofocus
              placeholder="例如：概率论课、体育课、实验室例会"
            />
          </div>
          <div>
            <div class="text-xs text-[var(--text-secondary)] mb-1">日期</div>
            <a-select
              v-model:value="newFixed.date"
              :options="fixedDateOptions"
              class="w-full"
            />
          </div>
          <div class="grid grid-cols-2 gap-3">
            <div>
              <div class="text-xs text-[var(--text-secondary)] mb-1">开始时间</div>
              <a-select
                :value="newFixed.start_time"
                :options="startTimeOptions"
                show-search
                class="w-full"
                @change="(v: any) => handleFixedStartChange(String(v))"
              />
            </div>
            <div>
              <div class="text-xs text-[var(--text-secondary)] mb-1">结束时间</div>
              <a-select
                v-model:value="newFixed.end_time"
                :options="endTimeOptions"
                show-search
                class="w-full"
              />
            </div>
          </div>
          <div class="flex items-center justify-between pt-2 border-t border-[var(--border-hairline)] text-xs">
            <span class="text-[var(--text-muted)]">提示：点击日历上任意灰色块可单独删除</span>
            <div class="flex items-center gap-2">
              <a-button type="link" size="small" class="!px-0 !text-xs" @click="restoreDemoFixedSlots">
                恢复示例
              </a-button>
              <a-button type="link" danger size="small" class="!px-0 !text-xs" @click="clearAllFixedSlots">
                全部清空
              </a-button>
            </div>
          </div>
        </div>
      </a-modal>
    </div>
  </a-config-provider>
</template>
