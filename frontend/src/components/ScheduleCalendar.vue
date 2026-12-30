<script setup lang="ts">
import { onBeforeUnmount, ref, watch } from 'vue'
import FullCalendar from '@fullcalendar/vue3'
import dayGridPlugin from '@fullcalendar/daygrid'
import timeGridPlugin from '@fullcalendar/timegrid'
import interactionPlugin from '@fullcalendar/interaction'
import zhCnLocale from '@fullcalendar/core/locales/zh-cn'
import type { CalendarOptions, DateSelectArg, EventClickArg, EventDropArg, EventInput } from '@fullcalendar/core'
import type { DateClickArg, EventDragStartArg, EventResizeDoneArg } from '@fullcalendar/interaction'
import type { ConflictItem, FixedSlot, ScheduleBlock } from '../types'

const props = defineProps<{
  blocks: ScheduleBlock[]
  fixedSlots: FixedSlot[]
  conflicts: ConflictItem[]
  viewMode: 'timeGridWeek' | 'timeGridDay' | 'dayGridMonth'
  focusDate: string
  blockColorMap: Record<string, string>
}>()

const emit = defineEmits<{
  selectBlock: [blockId: string]
  selectFixed: [fixedId: string]
  dragBlock: [payload: { id: string; date: string; start_time: string; end_time: string; hours: number }]
  selectSlot: [payload: { date: string; start_time: string; end_time: string }]
}>()

const wrapperRef = ref<HTMLDivElement | null>(null)
const fcRef = ref<InstanceType<typeof FullCalendar> | null>(null)

// CapCut / Premiere Pro magnetic guide & floating timecode HUD state
const activeDragId = ref<string | null>(null)
const snapGuide = ref<{
  visible: boolean
  y: number
  timeLabel: string
  reason: string
}>({ visible: false, y: 0, timeLabel: '', reason: '' })

const timecodeHud = ref<{
  visible: boolean
  x: number
  y: number
  text: string
  snapped: boolean
}>({ visible: false, x: 0, y: 0, text: '', snapped: false })

const SLOT_START_MIN = 8 * 60 // 08:00
const SLOT_END_MIN = 22 * 60 // 22:00
const TOTAL_SPAN_MIN = SLOT_END_MIN - SLOT_START_MIN

let rafId: number | null = null

function toMin(hhmm: string): number {
  const [h, m] = hhmm.split(':').map(Number)
  return h * 60 + m
}

function minToHhmm(total: number): string {
  const clamped = Math.max(SLOT_START_MIN, Math.min(SLOT_END_MIN, Math.round(total)))
  const h = Math.floor(clamped / 60)
  const m = clamped % 60
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`
}

function fmtDate(d: Date): string {
  const y = d.getFullYear()
  const m = String(d.getMonth() + 1).padStart(2, '0')
  const day = String(d.getDate()).padStart(2, '0')
  return `${y}-${m}-${day}`
}

function fmtTime(d: Date): string {
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}

function emitSlotSelection(date: string, start_time: string, end_time: string) {
  emit('selectSlot', { date, start_time, end_time })
}

function handleDateClick(info: DateClickArg) {
  if (info.allDay) {
    emitSlotSelection(fmtDate(info.date), '08:00', '10:00')
    return
  }
  const sMin = Math.round(toMin(fmtTime(info.date)) / 15) * 15
  const eMin = Math.min(SLOT_END_MIN, sMin + 60)
  emitSlotSelection(fmtDate(info.date), minToHhmm(sMin), minToHhmm(eMin))
}

function handleSelect(info: DateSelectArg) {
  if (info.allDay) {
    emitSlotSelection(fmtDate(info.start), '08:00', '10:00')
    info.view.calendar.unselect()
    return
  }
  const sMin = Math.max(SLOT_START_MIN, Math.round(toMin(fmtTime(info.start)) / 15) * 15)
  const eMin = Math.max(
    sMin + 30,
    Math.min(SLOT_END_MIN, Math.round(toMin(fmtTime(info.end)) / 15) * 15)
  )
  emitSlotSelection(fmtDate(info.start), minToHhmm(sMin), minToHhmm(eMin))
  info.view.calendar.unselect()
}

function collectMagneticAnchors(excludeId: string): Array<{ min: number; reason: string }> {
  const anchors: Array<{ min: number; reason: string }> = []
  for (const b of props.blocks) {
    if (b.id === excludeId) continue
    const s = toMin(b.start_time)
    const e = toMin(b.end_time)
    anchors.push({ min: s, reason: '边缘对齐' })
    anchors.push({ min: e, reason: '边缘对齐' })
    if (e + 15 <= SLOT_END_MIN) anchors.push({ min: e + 15, reason: '+15m 休息磁吸' })
    if (s - 15 >= SLOT_START_MIN) anchors.push({ min: s - 15, reason: '-15m 休息磁吸' })
  }
  for (const fx of props.fixedSlots) {
    anchors.push({ min: toMin(fx.start_time), reason: '课表边缘对齐' })
    anchors.push({ min: toMin(fx.end_time), reason: '课表边缘对齐' })
  }
  return anchors
}

function updateMagneticOverlay(e: PointerEvent) {
  if (!activeDragId.value || !wrapperRef.value) return
  if (rafId !== null) cancelAnimationFrame(rafId)
  rafId = requestAnimationFrame(() => {
    rafId = null
    const wrap = wrapperRef.value
    if (!wrap || !activeDragId.value) return
    const mirror = wrap.querySelector('.fc-event-mirror') as HTMLElement | null
    const slotsEl = wrap.querySelector('.fc-timegrid-slots') as HTMLElement | null
    if (!mirror || !slotsEl) {
      snapGuide.value.visible = false
      timecodeHud.value.visible = false
      return
    }

    const wrapRect = wrap.getBoundingClientRect()
    const slotsRect = slotsEl.getBoundingClientRect()
    const mRect = mirror.getBoundingClientRect()
    if (slotsRect.height <= 0) return

    const pxPerMin = slotsRect.height / TOTAL_SPAN_MIN
    const rawStartMin = SLOT_START_MIN + (mRect.top - slotsRect.top) / pxPerMin
    const rawEndMin = SLOT_START_MIN + (mRect.bottom - slotsRect.top) / pxPerMin
    const snappedStart = Math.round(rawStartMin / 15) * 15
    const snappedEnd = Math.round(rawEndMin / 15) * 15
    const durHours = Math.max(0.5, Math.round(((snappedEnd - snappedStart) / 60) * 4) / 4)

    // Check CapCut-style magnetic alignment against other clips' edges & 15-min rest buffers
    const anchors = collectMagneticAnchors(activeDragId.value)
    let matched: { min: number; reason: string } | null = null
    let bestDist = 6 // snap visually within 6 minutes of any anchor
    for (const a of anchors) {
      const ds = Math.abs(snappedStart - a.min)
      if (ds <= bestDist) {
        bestDist = ds
        matched = a
      }
      const de = Math.abs(snappedEnd - a.min)
      if (de < bestDist) {
        bestDist = de
        matched = a
      }
    }

    if (matched) {
      const guideY = slotsRect.top - wrapRect.top + (matched.min - SLOT_START_MIN) * pxPerMin
      snapGuide.value = {
        visible: true,
        y: Math.round(guideY),
        timeLabel: minToHhmm(matched.min),
        reason: matched.reason,
      }
    } else {
      snapGuide.value.visible = false
    }

    const hudX = Math.max(8, Math.min(wrapRect.width - 190, e.clientX - wrapRect.left + 14))
    const hudY = Math.max(8, Math.min(wrapRect.height - 34, e.clientY - wrapRect.top - 34))
    timecodeHud.value = {
      visible: true,
      x: Math.round(hudX),
      y: Math.round(hudY),
      text: `${minToHhmm(snappedStart)} - ${minToHhmm(snappedEnd)} · ${durHours.toFixed(1)}h`,
      snapped: Boolean(matched),
    }
  })
}

function startMagneticTracking(eventId: string) {
  activeDragId.value = eventId
  window.addEventListener('pointermove', updateMagneticOverlay, { passive: true })
}

function stopMagneticTracking() {
  activeDragId.value = null
  window.removeEventListener('pointermove', updateMagneticOverlay)
  if (rafId !== null) {
    cancelAnimationFrame(rafId)
    rafId = null
  }
  snapGuide.value.visible = false
  timecodeHud.value.visible = false
}

onBeforeUnmount(() => {
  stopMagneticTracking()
})

function buildEvents(): EventInput[] {
  const badIds = new Set(props.conflicts.flatMap((c) => c.block_ids))

  const fixedEvents: EventInput[] = props.fixedSlots.map((fx) => ({
    id: `fixed__${fx.id}`,
    title: fx.title.replace(/^⚡\s*/, ''),
    start: `${fx.date}T${fx.start_time}:00`,
    end: `${fx.date}T${fx.end_time}:00`,
    editable: false,
    startEditable: false,
    durationEditable: false,
    classNames: [fx.is_new ? 'fc-ev-fixed-new' : 'fc-ev-fixed'],
    extendedProps: { isFixed: true, fixedId: fx.id },
  }))

  const taskEvents: EventInput[] = props.blocks.map((b) => {
    let cls = props.blockColorMap[b.id] || 'fc-ev-c0'
    if (b.is_done) cls = 'fc-ev-done'
    if (badIds.has(b.id)) cls = 'fc-ev-conflict'

    return {
      id: b.id,
      title: b.title,
      start: `${b.date}T${b.start_time}:00`,
      end: `${b.date}T${b.end_time}:00`,
      editable: true,
      startEditable: true,
      durationEditable: true,
      classNames: [cls],
      extendedProps: { isFixed: false, hours: b.hours, isDone: b.is_done, course: b.course },
    }
  })

  return [...fixedEvents, ...taskEvents]
}

function syncEventsToCalendar() {
  const api = fcRef.value?.getApi()
  if (!api) return
  const desired = buildEvents()
  api.batchRendering(() => {
    const existingMap = new Map(api.getEvents().map((e) => [e.id, e]))
    const desiredIds = new Set<string>()

    for (const item of desired) {
      const id = String(item.id)
      desiredIds.add(id)
      const prev = existingMap.get(id)
      if (!prev) {
        api.addEvent(item)
      } else {
        const nextStart = String(item.start)
        const nextEnd = String(item.end)
        const prevStart = prev.start ? `${fmtDate(prev.start)}T${fmtTime(prev.start)}:00` : ''
        const prevEnd = prev.end ? `${fmtDate(prev.end)}T${fmtTime(prev.end)}:00` : ''
        if (prevStart !== nextStart || prevEnd !== nextEnd) {
          prev.setDates(nextStart, nextEnd)
        }
        if (prev.title !== item.title) {
          prev.setProp('title', String(item.title || ''))
        }
        const nextClasses = (item.classNames as string[]) || []
        if (prev.classNames.join(' ') !== nextClasses.join(' ')) {
          prev.setProp('classNames', nextClasses)
        }
        if (item.extendedProps) {
          for (const [k, v] of Object.entries(item.extendedProps)) {
            if (prev.extendedProps[k] !== v) {
              prev.setExtendedProp(k, v)
            }
          }
        }
      }
    }

    for (const [id, ev] of existingMap.entries()) {
      if (!desiredIds.has(id)) {
        ev.remove()
      }
    }
  })
}

function emitMovedOrResized(id: string, start: Date | null, end: Date | null, isDrop: boolean) {
  if (!start || !end || id.startsWith('fixed__')) return
  const date = fmtDate(start)
  let sMin = start.getHours() * 60 + start.getMinutes()
  let eMin = end.getHours() * 60 + end.getMinutes()
  const dur = Math.max(30, eMin - sMin)

  // Magnetic auto-snap on drop: if dropped right up against a same-day task (0..10m gap),
  // gently snap into the clean +15min rest buffer when space allows!
  if (isDrop) {
    const sameDay = props.blocks.filter((b) => b.id !== id && b.date === date)
    for (const other of sameDay) {
      const oEnd = toMin(other.end_time)
      if (sMin >= oEnd && sMin < oEnd + 15 && oEnd + 15 + dur <= SLOT_END_MIN) {
        sMin = oEnd + 15
        eMin = sMin + dur
        break
      }
    }
  }

  const hours = Math.max(0.5, Math.min(12.0, Math.round(((eMin - sMin) / 60) * 4) / 4))
  emit('dragBlock', {
    id,
    date,
    start_time: minToHhmm(sMin),
    end_time: minToHhmm(eMin),
    hours,
  })
}

const calendarOptions: CalendarOptions = {
  plugins: [dayGridPlugin, timeGridPlugin, interactionPlugin],
  locale: zhCnLocale,
  initialView: props.viewMode,
  initialDate: props.focusDate,
  firstDay: 1,
  headerToolbar: false,
  allDaySlot: false,
  slotMinTime: '08:00:00',
  slotMaxTime: '22:00:00',
  slotDuration: '01:00:00',
  snapDuration: '00:15:00',
  slotLabelInterval: '01:00',
  slotLabelFormat: { hour: '2-digit', minute: '2-digit', hour12: false },
  eventTimeFormat: { hour: '2-digit', minute: '2-digit', hour12: false },
  height: '100%',
  expandRows: true,
  editable: true,
  selectable: true,
  eventStartEditable: true,
  eventDurationEditable: true,
  eventOverlap: true,
  dragScroll: true,
  dragRevertDuration: 140,
  nowIndicator: false,
  views: {
    timeGridWeek: { dayHeaderFormat: { weekday: 'short', month: '2-digit', day: '2-digit' } },
    timeGridDay: { dayHeaderFormat: { weekday: 'short', month: '2-digit', day: '2-digit' } },
    dayGridMonth: { dayHeaderFormat: { weekday: 'short' } },
  },
  events: buildEvents(),
  eventClick(info: EventClickArg) {
    const id = String(info.event.id)
    if (id.startsWith('fixed__')) {
      emit('selectFixed', String(info.event.extendedProps.fixedId || id.replace('fixed__', '')))
    } else {
      emit('selectBlock', id)
    }
  },
  dateClick(info: DateClickArg) {
    handleDateClick(info)
  },
  select(info: DateSelectArg) {
    handleSelect(info)
  },
  eventDragStart(info: EventDragStartArg) {
    startMagneticTracking(String(info.event.id))
  },
  eventDragStop() {
    stopMagneticTracking()
  },
  eventResizeStart(info: any) {
    startMagneticTracking(String(info.event.id))
  },
  eventResizeStop() {
    stopMagneticTracking()
  },
  eventDrop(info: EventDropArg) {
    stopMagneticTracking()
    const el = info.el
    el?.classList.add('fc-ev-settled')
    setTimeout(() => el?.classList.remove('fc-ev-settled'), 200)
    emitMovedOrResized(String(info.event.id), info.event.start, info.event.end, true)
  },
  eventResize(info: EventResizeDoneArg) {
    stopMagneticTracking()
    const el = info.el
    el?.classList.add('fc-ev-settled')
    setTimeout(() => el?.classList.remove('fc-ev-settled'), 200)
    emitMovedOrResized(String(info.event.id), info.event.start, info.event.end, false)
  },
}

watch(
  () => props.viewMode,
  (v) => {
    fcRef.value?.getApi().changeView(v)
  }
)

watch(
  () => props.focusDate,
  (d) => {
    if (d) fcRef.value?.getApi().gotoDate(d)
  }
)

watch(
  () => [props.blocks, props.fixedSlots, props.conflicts, props.blockColorMap],
  () => {
    syncEventsToCalendar()
  },
  { deep: true }
)
</script>

<template>
  <div ref="wrapperRef" class="minimal-fc" :class="{ 'is-snapped': snapGuide.visible }">
    <FullCalendar ref="fcRef" :options="calendarOptions">
      <template #eventContent="arg">
        <div
          v-if="!arg.event.extendedProps.isFixed && Number(arg.event.extendedProps.hours || 1) <= 0.75"
          class="group relative leading-none overflow-hidden h-full flex items-center justify-between gap-1 select-none"
        >
          <span
            class="font-semibold text-[11px] truncate"
            :class="arg.event.extendedProps.isDone ? 'line-through opacity-70' : ''"
          >
            {{ arg.event.title }}
          </span>
          <span class="text-[10px] opacity-80 tabular-nums shrink-0">
            {{ Number(arg.event.extendedProps.hours || 0).toFixed(1) }}h
          </span>
        </div>

        <div v-else class="group relative leading-tight overflow-hidden h-full flex flex-col justify-start select-none">
          <div class="flex items-center justify-between gap-1 text-[10.5px] opacity-85 tabular-nums font-medium">
            <span class="truncate">{{ arg.timeText }}</span>
            <span v-if="!arg.event.extendedProps.isFixed" class="shrink-0">
              {{ Number(arg.event.extendedProps.hours || 0).toFixed(1) }}h
            </span>
            <span v-else class="shrink-0">固定</span>
          </div>
          <div
            class="font-semibold text-[11.5px] leading-snug line-clamp-2 mt-0.5"
            :class="arg.event.extendedProps.isDone ? 'line-through opacity-70' : ''"
          >
            {{ arg.event.title }}
          </div>
          <div
            v-if="!arg.event.extendedProps.isFixed"
            class="pointer-events-none absolute bottom-0.5 left-1/2 -translate-x-1/2 w-7 h-[3px] rounded-full bg-current opacity-0 group-hover:opacity-40 transition-opacity duration-100"
          />
        </div>
      </template>
    </FullCalendar>

    <!-- CapCut-style Horizontal Magnetic Alignment Guide Line -->
    <div
      v-if="snapGuide.visible"
      class="pointer-events-none absolute left-0 right-0 z-[1000] flex items-center"
      :style="{ top: `${snapGuide.y}px` }"
    >
      <div class="w-full h-[1.5px] bg-[#00a8ff] shadow-[0_0_8px_rgba(0,168,255,0.75)]" />
      <span
        class="absolute left-1 -top-2.5 px-1.5 py-0.5 rounded bg-[#00a8ff] text-white text-[10px] font-semibold tabular-nums shadow-sm whitespace-nowrap"
      >
        {{ snapGuide.timeLabel }} · {{ snapGuide.reason }}
      </span>
    </div>

    <!-- Floating Timeline Timecode HUD -->
    <div
      v-if="timecodeHud.visible"
      class="pointer-events-none absolute z-[1001] px-2 py-1 rounded-md text-[11px] font-semibold tabular-nums shadow-lg whitespace-nowrap border"
      :class="
        timecodeHud.snapped
          ? 'bg-[#00a8ff] text-white border-[#38bdf8]'
          : 'bg-[#111827]/95 text-white border-white/15'
      "
      :style="{ left: `${timecodeHud.x}px`, top: `${timecodeHud.y}px` }"
    >
      {{ timecodeHud.text }}
    </div>
  </div>
</template>
