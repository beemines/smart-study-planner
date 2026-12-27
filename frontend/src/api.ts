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

export async function fetchHealth() {
  const res = await fetch('/api/health')
  return res.json()
}

export async function fetchPresets(): Promise<{ fixed_slots: FixedSlot[]; presets: DemoPreset[] }> {
  const res = await fetch('/api/demo-presets')
  return res.json()
}

export async function fetchDocs(): Promise<{ docs: SyllabusDoc[]; rag_backend: string }> {
  const res = await fetch('/api/docs')
  return res.json()
}

export async function uploadSyllabusDoc(file: File, course: string): Promise<{ doc: SyllabusDoc }> {
  const form = new FormData()
  form.append('file', file)
  form.append('course', course)
  const res = await fetch('/api/docs/upload', { method: 'POST', body: form })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function fetchVersions(): Promise<{ versions: ScheduleVersion[] }> {
  const res = await fetch('/api/schedules/versions')
  return res.json()
}

export async function validateBlocksApi(
  blocks: ScheduleBlock[],
  fixed_slots: FixedSlot[],
  max_daily_hours: number
): Promise<{ passed: boolean; conflicts: ConflictItem[]; daily_hours: Record<string, number> }> {
  const res = await fetch('/api/validate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ blocks, fixed_slots, max_daily_hours }),
  })
  return res.json()
}

export async function patchBlockApi(
  blockId: string,
  patch: Partial<Pick<ScheduleBlock, 'date' | 'start_time' | 'end_time' | 'hours' | 'is_done' | 'is_locked'>>
) {
  const res = await fetch(`/api/blocks/${encodeURIComponent(blockId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  })
  return res.json()
}

export async function streamPlanApi(
  payload: {
    user_query: string
    mode: 'plan' | 'replan'
    engine: EngineMode
    start_date: string
    end_date: string
    max_daily_hours: number
    fixed_slots: FixedSlot[]
    existing_blocks: ScheduleBlock[]
    active_doc_ids: string[]
  },
  callbacks: {
    onTrace: (event: TraceEvent) => void
    onFinal: (data: {
      version: { id: number; version_label: string }
      fixed_slots: FixedSlot[]
      blocks: ScheduleBlock[]
      conflicts: ConflictItem[]
      daily_hours: Record<string, number>
      retry_count: number
      summary: string
    }) => void
  }
) {
  const res = await fetch('/api/plan/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok || !res.body) {
    throw new Error(`流式规划接口请求失败 (${res.status})`)
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const parts = buffer.split('\n\n')
    buffer = parts.pop() || ''

    for (const part of parts) {
      const line = part.trim()
      if (!line.startsWith('data:')) continue
      const jsonStr = line.slice(5).trim()
      if (!jsonStr) continue
      const msg = JSON.parse(jsonStr)
      if (msg.type === 'trace' && msg.event) {
        callbacks.onTrace(msg.event)
      } else if (msg.type === 'final') {
        callbacks.onFinal(msg)
      }
    }
  }
}
