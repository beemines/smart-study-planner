<script setup lang="ts">
import { watch } from 'vue'
import { ScheduleXCalendar } from '@schedule-x/vue'
import {
  createCalendar,
  createViewDay,
  createViewMonthGrid,
  createViewWeek,
} from '@schedule-x/calendar'
import { createDragAndDropPlugin } from '@schedule-x/drag-and-drop'
import { createEventsServicePlugin } from '@schedule-x/events-service'
import 'temporal-polyfill/global'
import type { ConflictItem, FixedSlot, ScheduleBlock } from '../types'

const props = defineProps<{
  blocks: ScheduleBlock[]
  fixedSlots: FixedSlot[]
  conflicts: ConflictItem[]
}>()

const emit = defineEmits<{
  selectBlock: [blockId: string]
  dragBlock: [payload: { id: string; date: string; start_time: string; end_time: string }]
}>()

const TZ = 'Asia/Shanghai'

function toZdt(dateStr: string, hhmm: string) {
  return Temporal.ZonedDateTime.from(`${dateStr}T${hhmm}:00+08:00[${TZ}]`)
}

function buildEvents() {
  const badIds = new Set(props.conflicts.flatMap((c) => c.block_ids))

  const fixedEvents = props.fixedSlots.map((fx) => ({
    id: `fixed__${fx.id}`,
    title: `🔒 ${fx.title}`,
    start: toZdt(fx.date, fx.start_time),
    end: toZdt(fx.date, fx.end_time),
    calendarId: fx.is_new ? 'conflict' : 'fixed',
  }))

  const taskEvents = props.blocks.map((b) => {
    let calId = b.course === '操作系统' ? 'os' : 'dl'
    if (b.is_done) calId = 'done'
    if (badIds.has(b.id)) calId = 'conflict'
    else if (b.is_moved) calId = 'moved'

    const prefix = b.is_done ? '✓ ' : b.is_moved ? '⚡ ' : ''
    return {
      id: b.id,
      title: `${prefix}${b.title} (${b.hours}h)`,
      start: toZdt(b.date, b.start_time),
      end: toZdt(b.date, b.end_time),
      calendarId: calId,
    }
  })

  return [...fixedEvents, ...taskEvents]
}

const eventsService = createEventsServicePlugin()
const dragAndDropPlugin = createDragAndDropPlugin()

const calendarApp = createCalendar({
  locale: 'zh-CN',
  timezone: TZ,
  selectedDate: Temporal.PlainDate.from('2026-01-05'),
  defaultView: 'week',
  dayBoundaries: {
    start: '08:00',
    end: '22:00',
  },
  views: [createViewWeek(), createViewDay(), createViewMonthGrid()],
  calendars: {
    dl: {
      colorName: 'dl',
      lightColors: { main: '#2563eb', container: '#dbeafe', onContainer: '#1e3a8a' },
    },
    os: {
      colorName: 'os',
      lightColors: { main: '#7c3aed', container: '#ede9fe', onContainer: '#4c1d95' },
    },
    done: {
      colorName: 'done',
      lightColors: { main: '#059669', container: '#d1fae5', onContainer: '#065f46' },
    },
    moved: {
      colorName: 'moved',
      lightColors: { main: '#d97706', container: '#fef3c7', onContainer: '#92400e' },
    },
    conflict: {
      colorName: 'conflict',
      lightColors: { main: '#dc2626', container: '#fee2e2', onContainer: '#991b1b' },
    },
    fixed: {
      colorName: 'fixed',
      lightColors: { main: '#64748b', container: '#e2e8f0', onContainer: '#334155' },
    },
  },
  events: buildEvents(),
  plugins: [eventsService, dragAndDropPlugin],
  callbacks: {
    onEventClick(event) {
      const id = String(event.id)
      if (!id.startsWith('fixed__')) {
        emit('selectBlock', id)
      }
    },
    onEventUpdate(updated) {
      const id = String(updated.id)
      if (id.startsWith('fixed__')) {
        eventsService.set(buildEvents())
        return
      }
      const s = updated.start as Temporal.ZonedDateTime
      const e = updated.end as Temporal.ZonedDateTime
      const date = `${s.year}-${String(s.month).padStart(2, '0')}-${String(s.day).padStart(2, '0')}`
      const start_time = `${String(s.hour).padStart(2, '0')}:${String(s.minute).padStart(2, '0')}`
      const end_time = `${String(e.hour).padStart(2, '0')}:${String(e.minute).padStart(2, '0')}`
      emit('dragBlock', { id, date, start_time, end_time })
    },
  },
})

watch(
  () => [props.blocks, props.fixedSlots, props.conflicts],
  () => {
    eventsService.set(buildEvents())
  },
  { deep: true }
)
</script>

<template>
  <div class="sx-vue-calendar-wrapper">
    <ScheduleXCalendar :calendar-app="calendarApp" />
  </div>
</template>
