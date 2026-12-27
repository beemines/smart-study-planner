<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import ScheduleCalendar from './components/ScheduleCalendar.vue'
import WorkloadChart from './components/WorkloadChart.vue'
import AgentTracePanel from './components/AgentTracePanel.vue'
import TaskDetailModal from './components/TaskDetailModal.vue'
import {
  fetchDocs,
  fetchHealth,
  fetchPresets,
  fetchVersions,
  patchBlockApi,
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

const engine = ref<EngineMode>('ours_api')
const maxDailyHours = ref<number>(4.0)
const promptText = ref<string>('')
const running = ref<boolean>(false)
const toastMsg = ref<string>('')

const backendInfo = ref<{ database?: string; rag_backend?: string; estimator_backend?: string }>({})
const presets = ref<DemoPreset[]>([])
const docs = ref<SyllabusDoc[]>([])
const activeDocIds = ref<string[]>([])
const versions = ref<ScheduleVersion[]>([])
const activeVersionLabel = ref<string>('v1')

const fixedSlots = ref<FixedSlot[]>([])
const blocks = ref<ScheduleBlock[]>([])
const conflicts = ref<ConflictItem[]>([])
const dailyHours = ref<Record<string, number>>({})
const trace = ref<TraceEvent[]>([])
const retryCount = ref<number>(0)

const selectedBlockId = ref<string | null>(null)
const selectedBlock = computed(
  () => blocks.value.find((b) => b.id === selectedBlockId.value) || null
)

const totalHours = computed(() =>
  blocks.value.reduce((acc, b) => acc + b.hours, 0).toFixed(1)
)
const doneCount = computed(() => blocks.value.filter((b) => b.is_done).length)

function showToast(msg: string) {
  toastMsg.value = msg
  setTimeout(() => {
    if (toastMsg.value === msg) toastMsg.value = ''
  }, 2800)
}

function toggleDoc(id: string) {
  if (activeDocIds.value.includes(id)) {
    activeDocIds.value = activeDocIds.value.filter((x) => x !== id)
  } else {
    activeDocIds.value = [...activeDocIds.value, id]
  }
}

async function handleFileUpload(e: Event) {
  const input = e.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return
  try {
    const course = file.name.includes('操作') ? '操作系统' : '深度学习'
    const res = await uploadSyllabusDoc(file, course)
    docs.value = [res.doc, ...docs.value]
    activeDocIds.value = [...activeDocIds.value, res.doc.id]
    showToast(`已入库《${res.doc.filename}》(${res.doc.chunk_count} 段向量切片)`)
  } catch (err: any) {
    showToast(`上传失败：${err.message}`)
  } finally {
    input.value = ''
  }
}

async function runAgent(mode: 'plan' | 'replan' = 'plan') {
  if (running.value) return
  running.value = true
  trace.value = []

  try {
    await streamPlanApi(
      {
        user_query: promptText.value || '下周三考深度学习、周五考操作系统，每天最多学 4 小时',
        mode,
        engine: engine.value,
        start_date: '2026-01-05',
        end_date: '2026-01-09',
        max_daily_hours: maxDailyHours.value,
        fixed_slots: fixedSlots.value,
        existing_blocks: mode === 'replan' ? blocks.value : [],
        active_doc_ids: activeDocIds.value,
      },
      {
        onTrace(ev) {
          trace.value = [...trace.value, ev]
        },
        onFinal(data) {
          activeVersionLabel.value = data.version.version_label
          fixedSlots.value = data.fixed_slots
          blocks.value = data.blocks
          conflicts.value = data.conflicts
          dailyHours.value = data.daily_hours
          retryCount.value = data.retry_count
          showToast(
            data.conflicts.length === 0
              ? `排程 ${data.version.version_label} 完成：0 冲突通过硬约束校验！`
              : `检出 ${data.conflicts.length} 处冲突，可点击自动反思修复`
          )
        },
      }
    )
    const verRes = await fetchVersions()
    versions.value = verRes.versions
  } catch (err: any) {
    showToast(`请求失败，请确认 FastAPI 后端已启动：${err.message}`)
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

function loadVersion(v: ScheduleVersion) {
  activeVersionLabel.value = v.version_label
  engine.value = v.engine
  maxDailyHours.value = v.max_daily_hours
  promptText.value = v.user_query
  fixedSlots.value = v.fixed_slots
  blocks.value = v.blocks
  conflicts.value = v.conflicts
  trace.value = v.trace
  retryCount.value = v.retry_count
  revalidateLocal()
}

async function revalidateLocal() {
  if (!blocks.value.length) return
  try {
    const res = await validateBlocksApi(blocks.value, fixedSlots.value, maxDailyHours.value)
    conflicts.value = res.conflicts
    dailyHours.value = res.daily_hours
  } catch {
    // ignore transient errors
  }
}

async function handleDragBlock(payload: { id: string; date: string; start_time: string; end_time: string }) {
  const target = blocks.value.find((b) => b.id === payload.id)
  if (!target) return
  target.date = payload.date
  target.start_time = payload.start_time
  target.end_time = payload.end_time
  target.is_moved = true

  try {
    const res = await patchBlockApi(payload.id, {
      date: payload.date,
      start_time: payload.start_time,
      end_time: payload.end_time,
    })
    conflicts.value = res.conflicts
    dailyHours.value = res.daily_hours
    showToast(
      res.conflicts.length === 0
        ? '已同步至 MySQL：0 冲突'
        : `拖拽后触发 ${res.conflicts.length} 处硬约束冲突！`
    )
  } catch {
    await revalidateLocal()
  }
}

async function handleToggleDone(blk: ScheduleBlock) {
  blk.is_done = !blk.is_done
  blk.is_locked = blk.is_done
  try {
    const res = await patchBlockApi(blk.id, { is_done: blk.is_done, is_locked: blk.is_locked })
    conflicts.value = res.conflicts
    dailyHours.value = res.daily_hours
    showToast(blk.is_done ? `已标记完成并写入 MySQL：${blk.title}` : `已恢复待办：${blk.title}`)
  } catch {
    showToast('本地状态已更新')
  }
}

async function handleAdjustHours(payload: { block: ScheduleBlock; delta: number }) {
  const next = Math.max(0.5, Math.min(4.0, Number((payload.block.hours + payload.delta).toFixed(1))))
  payload.block.hours = next
  // Also shift end_time accordingly
  const [sh, sm] = payload.block.start_time.split(':').map(Number)
  const endMin = sh * 60 + sm + Math.round(next * 60)
  payload.block.end_time = `${String(Math.floor(endMin / 60)).padStart(2, '0')}:${String(endMin % 60).padStart(2, '0')}`
  try {
    const res = await patchBlockApi(payload.block.id, {
      hours: next,
      end_time: payload.block.end_time,
    })
    conflicts.value = res.conflicts
    dailyHours.value = res.daily_hours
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
    const [h, p, d, v] = await Promise.all([
      fetchHealth(),
      fetchPresets(),
      fetchDocs(),
      fetchVersions(),
    ])
    backendInfo.value = h
    fixedSlots.value = p.fixed_slots
    presets.value = p.presets
    docs.value = d.docs
    activeDocIds.value = d.docs.map((x) => x.id)
    versions.value = v.versions

    if (v.versions.length > 0) {
      loadVersion(v.versions[0])
    } else if (p.presets.length > 0) {
      promptText.value = p.presets[0].query
      await runAgent('plan')
    }
  } catch {
    showToast('未连接到后端服务，请先在 backend/ 目录启动 uvicorn app.main:app --port 8000')
  }
})
</script>

<template>
  <div class="min-h-screen bg-slate-100 text-slate-900">
    <div class="max-w-[1440px] mx-auto px-4 py-4 space-y-4">
      <!-- Header -->
      <header class="rounded-2xl bg-gradient-to-r from-slate-900 via-blue-900 to-blue-600 text-white px-5 py-4 shadow-lg flex flex-wrap items-center justify-between gap-3">
        <div class="flex items-center gap-3">
          <div class="w-10 h-10 rounded-xl bg-white/15 border border-white/25 flex items-center justify-center font-extrabold text-sm">
            AI
          </div>
          <div>
            <div class="flex flex-wrap items-center gap-2">
              <h1 class="text-lg font-bold tracking-tight">智能日程与学习计划规划器</h1>
              <span class="text-xs px-2.5 py-0.5 rounded-full bg-white/15 border border-white/25 text-blue-100">
                Vue 3 + Schedule-X + FastAPI + LangGraph + {{ (backendInfo.database || 'MySQL').toUpperCase() }}
              </span>
            </div>
            <p class="text-xs text-blue-100 mt-0.5">
              RAG: {{ backendInfo.rag_backend || '本地向量检索' }} · 估时: {{ backendInfo.estimator_backend || 'PyTorch MLP' }}
            </p>
          </div>
        </div>

        <div class="flex flex-wrap items-center gap-2 text-xs">
          <select
            v-model="engine"
            class="bg-white/15 border border-white/30 text-white rounded-xl px-3 py-1.5 font-medium focus:outline-none"
            @change="runAgent('plan')"
          >
            <option value="ours_api" class="text-slate-900">Ours · DeepSeek API + 反思闭环</option>
            <option value="ours_lora" class="text-slate-900">Ours · Colab Pro Qwen2.5-7B LoRA</option>
            <option value="baseline_zero" class="text-slate-900">Baseline · Zero-shot 直出 (无校验)</option>
          </select>

          <select
            v-if="versions.length"
            class="bg-white/15 border border-white/30 text-white rounded-xl px-3 py-1.5 font-medium focus:outline-none"
            :value="activeVersionLabel"
            @change="
              (e) => {
                const v = versions.find((x) => x.version_label === (e.target as HTMLSelectElement).value)
                if (v) loadVersion(v)
              }
            "
          >
            <option v-for="v in versions" :key="v.id" :value="v.version_label" class="text-slate-900">
              历史版本 {{ v.version_label }} ({{ v.mode }})
            </option>
          </select>

          <a
            href="/api/export/ics"
            class="px-3.5 py-1.5 rounded-xl bg-white text-blue-900 font-bold hover:bg-blue-50 transition"
          >
            导出 .ics
          </a>
        </div>
      </header>

      <!-- Main Dual-Column Workbench -->
      <div class="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        <!-- Left Sidebar (4 cols) -->
        <aside class="lg:col-span-4 space-y-4">
          <!-- Panel 1: Hard Constraints & Syllabus Docs -->
          <section class="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm space-y-3">
            <div class="flex items-center justify-between">
              <h2 class="text-sm font-bold text-slate-900">① 硬约束与考纲知识库 (RAG)</h2>
              <label class="text-xs font-bold text-blue-600 hover:underline cursor-pointer">
                + 上传考纲 PDF/MD
                <input type="file" accept=".pdf,.md,.txt" class="hidden" @change="handleFileUpload" />
              </label>
            </div>

            <div class="rounded-xl bg-slate-50 border border-slate-200 p-3 space-y-1.5">
              <div class="flex items-center justify-between text-xs">
                <span class="text-slate-600">每日学习时长上限（防过载约束）</span>
                <span class="font-mono font-bold text-blue-600">{{ maxDailyHours.toFixed(1) }} h/天</span>
              </div>
              <input
                v-model.number="maxDailyHours"
                type="range"
                min="2.5"
                max="6"
                step="0.5"
                class="w-full accent-blue-600 cursor-pointer"
                @input="revalidateLocal"
              />
            </div>

            <div class="flex flex-wrap gap-1.5">
              <button
                v-for="doc in docs"
                :key="doc.id"
                class="text-xs px-2.5 py-1 rounded-lg border transition font-medium"
                :class="
                  activeDocIds.includes(doc.id)
                    ? 'bg-blue-50 border-blue-300 text-blue-700'
                    : 'bg-slate-50 border-slate-200 text-slate-400 line-through'
                "
                @click="toggleDoc(doc.id)"
              >
                📄 {{ doc.filename }} ({{ doc.chunk_count }}段)
              </button>
            </div>
          </section>

          <!-- Panel 2: Prompt & Presets -->
          <section class="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm space-y-3">
            <div class="flex items-center justify-between">
              <h2 class="text-sm font-bold text-slate-900">② 自然语言目标 / 突发重排</h2>
              <span class="text-xs text-slate-400">一键答辩演示</span>
            </div>

            <div class="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <button
                v-for="p in presets"
                :key="p.id"
                class="text-left text-xs font-bold px-3 py-2 rounded-xl border transition"
                :class="
                  p.mode === 'plan'
                    ? 'bg-blue-50 border-blue-300 text-blue-700 hover:bg-blue-100'
                    : 'bg-amber-50 border-amber-300 text-amber-800 hover:bg-amber-100'
                "
                @click="applyPreset(p)"
              >
                {{ p.mode === 'plan' ? '🚀 ' : '⚡ ' }}{{ p.label }}
              </button>
            </div>

            <textarea
              v-model="promptText"
              rows="3"
              class="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs leading-relaxed focus:outline-none focus:border-blue-500"
              placeholder="输入考试科目、截止日期或突发变动..."
            />

            <div class="flex items-center justify-end gap-2">
              <button
                class="px-3.5 py-2 rounded-xl border border-amber-300 bg-amber-50 text-amber-800 text-xs font-bold hover:bg-amber-100 transition disabled:opacity-50"
                :disabled="running || blocks.length === 0"
                @click="runAgent('replan')"
              >
                ⚡ 局部重排
              </button>
              <button
                class="px-4 py-2 rounded-xl bg-blue-600 text-white text-xs font-bold hover:bg-blue-700 transition disabled:opacity-50"
                :disabled="running"
                @click="runAgent('plan')"
              >
                {{ running ? 'Agent 规划中...' : '▶ 运行 LangGraph Agent' }}
              </button>
            </div>
          </section>

          <!-- Panel 3: SSE Trace -->
          <AgentTracePanel :trace="trace" :running="running" :conflict-count="conflicts.length" />
        </aside>

        <!-- Right Main Stage (8 cols) -->
        <main class="lg:col-span-8 space-y-4">
          <!-- KPI Row -->
          <div class="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div class="bg-white border border-slate-200 rounded-2xl p-3.5 shadow-sm">
              <div class="text-xs text-slate-500">硬约束校验 (Validator)</div>
              <div
                class="text-base font-extrabold mt-1"
                :class="conflicts.length === 0 ? 'text-emerald-600' : 'text-red-600'"
              >
                {{ conflicts.length === 0 ? '0 冲突 · 通过' : `检出 ${conflicts.length} 冲突` }}
              </div>
            </div>
            <div class="bg-white border border-slate-200 rounded-2xl p-3.5 shadow-sm">
              <div class="text-xs text-slate-500">本周复习总工时</div>
              <div class="text-base font-extrabold font-mono mt-1 text-slate-900">{{ totalHours }} h</div>
            </div>
            <div class="bg-white border border-slate-200 rounded-2xl p-3.5 shadow-sm">
              <div class="text-xs text-slate-500">反思重排收敛</div>
              <div class="text-base font-extrabold font-mono mt-1 text-blue-600">
                第 {{ retryCount + 1 }} 轮 ({{ activeVersionLabel }})
              </div>
            </div>
            <div class="bg-white border border-slate-200 rounded-2xl p-3.5 shadow-sm">
              <div class="text-xs text-slate-500">已完成任务进度</div>
              <div class="text-base font-extrabold font-mono mt-1 text-slate-900">
                {{ doneCount }} / {{ blocks.length }} 项
              </div>
            </div>
          </div>

          <!-- Conflict Alert Banner -->
          <div
            v-if="conflicts.length > 0"
            class="rounded-2xl border-2 border-red-300 bg-red-50 px-4 py-3 space-y-2 text-xs"
          >
            <div class="flex flex-wrap items-center justify-between gap-2">
              <span class="font-bold text-red-700">⚠️ 硬约束校验器检出排程冲突（Symbolic Validator）</span>
              <button
                class="px-3.5 py-1.5 rounded-lg bg-blue-600 text-white font-bold hover:bg-blue-700 transition"
                @click="autoFixConflicts"
              >
                ✨ 触发 LangGraph 自动反思修复
              </button>
            </div>
            <ul class="list-disc pl-5 text-red-900 space-y-0.5">
              <li v-for="(c, idx) in conflicts" :key="idx">{{ c.detail }}</li>
            </ul>
          </div>

          <!-- Schedule-X Calendar Panel -->
          <section class="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm space-y-3">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 class="text-sm font-bold text-slate-900">
                  ④ Schedule-X 交互式周视图日历（支持拖拽调整时间 + 点击查看考纲溯源与估时）
                </h2>
                <p class="text-xs text-slate-500 mt-0.5">
                  蓝=深度学习 · 紫=操作系统 · 绿=已完成 · 橙=重排 Diff · 红=冲突 · 灰=固定课表
                </p>
              </div>
            </div>
            <ScheduleCalendar
              :blocks="blocks"
              :fixed-slots="fixedSlots"
              :conflicts="conflicts"
              @select-block="(id) => (selectedBlockId = id)"
              @drag-block="handleDragBlock"
            />
          </section>

          <!-- ECharts Daily Workload Panel -->
          <section class="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm space-y-2">
            <div class="flex items-center justify-between">
              <h2 class="text-sm font-bold text-slate-900">⑤ ECharts 每日学习负荷统计（红虚线为单日上限）</h2>
              <span class="text-xs text-slate-500">拖动左侧滑块实时联动校验</span>
            </div>
            <WorkloadChart :daily-hours="dailyHours" :max-daily-hours="maxDailyHours" />
          </section>
        </main>
      </div>
    </div>

    <!-- Task Detail Modal -->
    <TaskDetailModal
      :block="selectedBlock"
      @close="selectedBlockId = null"
      @toggle-done="handleToggleDone"
      @adjust-hours="handleAdjustHours"
    />

    <!-- Toast -->
    <div
      v-if="toastMsg"
      class="fixed bottom-5 right-5 z-50 bg-slate-900 text-white text-xs font-semibold px-4 py-2.5 rounded-xl shadow-xl"
    >
      {{ toastMsg }}
    </div>
  </div>
</template>
