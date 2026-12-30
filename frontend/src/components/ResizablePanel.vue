<script setup lang="ts">
import { ref } from 'vue'
import { useResizable } from '../composables/useResizable'

const props = withDefaults(
  defineProps<{ min?: number; max?: number }>(),
  { min: 140, max: 560 }
)

const rootEl = ref<HTMLElement | null>(null)
const height = ref<number | null>(null)

const { start, dragging } = useResizable({
  axis: 'y',
  min: props.min,
  max: props.max,
  getSize: () => rootEl.value?.offsetHeight ?? props.min,
  setSize: (s) => (height.value = s),
})
</script>

<template>
  <div
    ref="rootEl"
    class="resizable-panel flex flex-col"
    :class="{ 'is-resizing': dragging }"
    :style="height !== null ? { height: `${height}px` } : undefined"
  >
    <div class="flex-1 min-h-0">
      <slot />
    </div>
    <div
      class="resize-handle shrink-0"
      title="拖动调整板块高度"
      @pointerdown="start"
    >
      <span class="resize-handle-line" />
    </div>
  </div>
</template>
