import { onBeforeUnmount, ref, watch } from 'vue'

const prefersReduced =
  typeof window !== 'undefined' &&
  window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

/**
 * Smoothly animates a number from its previous value to its new value
 * whenever the source getter changes. Returns a reactive display value.
 */
export function useCountUp(source: () => number, duration = 420) {
  const display = ref(Number.isFinite(source()) ? source() : 0)
  let rafId = 0

  function animate(from: number, to: number) {
    if (prefersReduced || duration <= 0 || from === to) {
      display.value = to
      return
    }
    if (rafId) cancelAnimationFrame(rafId)
    const start = performance.now()
    const step = (now: number) => {
      const p = Math.min(1, (now - start) / duration)
      const eased = 1 - Math.pow(1 - p, 3) // easeOutCubic
      display.value = from + (to - from) * eased
      if (p < 1) rafId = requestAnimationFrame(step)
      else display.value = to
    }
    rafId = requestAnimationFrame(step)
  }

  watch(source, (nv, ov) => {
    const next = Number.isFinite(nv) ? nv : 0
    const prev = Number.isFinite(ov) ? ov : next
    animate(prev, next)
  })

  onBeforeUnmount(() => {
    if (rafId) cancelAnimationFrame(rafId)
  })

  return display
}
