import type { ConflictItem, ConflictType } from './types'

export interface ConflictMeta {
  label: string
  color: string
  hint: string
}

export const CONFLICT_META: Record<ConflictType, ConflictMeta> = {
  overlap: { label: '时间重叠', color: 'red', hint: '任务之间时间重叠，请错开或缩短时长' },
  fixed_clash: { label: '撞固定课表', color: 'volcano', hint: '与固定课表/会议冲突，请避开该时段' },
  daily_overload: { label: '单日超载', color: 'orange', hint: '超过单日学习上限，请减少当日任务或调高上限' },
  after_ddl: { label: '逾期 DDL', color: 'magenta', hint: '排在截止日之后，请提前完成' },
  dep_order: { label: '先修倒置', color: 'purple', hint: '先修顺序颠倒，请先完成前置任务' },
  out_of_hours: { label: '作息越界', color: 'cyan', hint: '超出允许学习时间窗，请调整时段' },
  short_break: { label: '休息缓冲不足', color: 'gold', hint: '相邻任务间隔少于 15 分钟，请留出缓冲' },
}

export function groupConflicts(conflicts: ConflictItem[]) {
  const order = Object.keys(CONFLICT_META) as ConflictType[]
  const map = new Map<ConflictType, ConflictItem[]>()
  for (const c of conflicts) {
    const arr = map.get(c.type) ?? []
    arr.push(c)
    map.set(c.type, arr)
  }
  return order
    .filter((t) => map.has(t))
    .map((t) => ({ type: t, items: map.get(t)! }))
}
