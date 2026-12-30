import { onBeforeUnmount, ref } from 'vue'

export interface ResizeOptions {
  axis: 'x' | 'y'
  min: number
  max: number
  getSize: () => number
  setSize: (px: number) => void
  onEnd?: () => void
}

/**
 * Generic pointer-based resize helper (no third-party deps).
 * Attach the returned `start` to a handle's `@pointerdown`.
 */
export function useResizable(options: ResizeOptions) {
  const dragging = ref(false)
  let startPos = 0
  let startSize = 0
  let detach: (() => void) | null = null

  function start(e: PointerEvent) {
    e.preventDefault()
    const target = e.currentTarget as HTMLElement | null
    target?.setPointerCapture?.(e.pointerId)
    startPos = options.axis === 'x' ? e.clientX : e.clientY
    startSize = options.getSize()
    dragging.value = true
    document.body.classList.add('is-resizing')

    const move = (ev: PointerEvent) => {
      const pos = options.axis === 'x' ? ev.clientX : ev.clientY
      const size = Math.round(
        Math.max(options.min, Math.min(options.max, startSize + (pos - startPos)))
      )
      options.setSize(size)
    }
    const stop = () => {
      if (!detach) return
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', stop)
      window.removeEventListener('pointercancel', stop)
      detach = null
      dragging.value = false
      document.body.classList.remove('is-resizing')
      options.onEnd?.()
    }

    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', stop)
    window.addEventListener('pointercancel', stop)
    detach = stop
  }

  onBeforeUnmount(() => detach?.())

  return { start, dragging }
}
