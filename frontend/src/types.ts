export type DifficultyLevel = 'easy' | 'medium' | 'hard'
export type EngineMode = 'ours_api' | 'ours_lora' | 'baseline_zero'

export interface FixedSlot {
  id: string
  date: string
  start_time: string
  end_time: string
  title: string
  is_new?: boolean
}

export interface ScheduleBlock {
  id: string
  task_id: string
  course: string
  title: string
  date: string
  start_time: string
  end_time: string
  hours: number
  difficulty: DifficultyLevel
  confidence: number
  ddl: string
  depends_on: string[]
  rag_excerpt: string
  rag_source: string
  rag_similarity: number
  is_done: boolean
  is_locked: boolean
  is_moved: boolean
}

export type ConflictType =
  | 'overlap'
  | 'fixed_clash'
  | 'daily_overload'
  | 'after_ddl'
  | 'dep_order'
  | 'out_of_hours'
  | 'short_break'

export interface ConflictItem {
  type: ConflictType
  block_ids: string[]
  detail: string
}

export interface TraceEvent {
  node: string
  status: 'ok' | 'warn' | 'err' | 'pass'
  detail: string
}

export interface SyllabusDoc {
  id: string
  filename: string
  course: string
  chunk_count: number
  preview: string
  created_at: string
}

export interface ScheduleVersion {
  id: number
  version_label: string
  engine: EngineMode
  mode: 'plan' | 'replan'
  user_query: string
  max_daily_hours: number
  fixed_slots: FixedSlot[]
  blocks: ScheduleBlock[]
  conflicts: ConflictItem[]
  trace: TraceEvent[]
  retry_count: number
  created_at: string
}

export interface DemoPreset {
  id: string
  label: string
  mode: 'plan' | 'replan'
  query: string
}
