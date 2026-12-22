<script setup lang="ts">
type Point = [number, number]

// Real January 2018 resampled vessel track (vessel anonymized), 180 s steps.
const points: Point[] = [
  [107.5, 22.0], [132.0, 40.1], [161.6, 50.5], [192.2, 57.1], [223.6, 60.4],
  [248.6, 41.8], [240.3, 66.4], [242.8, 98.2], [237.8, 130.6], [232.8, 163.7],
  [237.1, 196.9], [243.1, 229.2], [251.3, 260.8], [262.0, 291.8], [272.1, 322.6],
  [282.9, 344.6], [288.6, 347.3], [290.3, 352.4], [292.0, 354.2], [289.7, 358.5],
  [283.4, 361.0], [275.2, 363.3], [264.9, 361.5], [254.3, 362.0], [244.0, 365.2],
  [237.0, 370.5], [228.7, 375.2], [219.4, 378.0], [209.3, 375.8], [199.4, 371.4],
  [188.8, 365.7], [176.8, 362.6], [166.8, 361.8], [154.8, 361.0], [143.4, 359.5],
  [130.3, 353.3], [118.3, 350.2], [106.6, 352.2], [95.8, 354.8], [90.9, 349.3],
  [92.7, 346.5], [92.3, 346.5], [91.5, 347.2], [90.8, 348.0], [88.9, 350.2],
  [92.1, 357.3], [94.8, 360.2], [102.1, 352.0], [126.8, 330.8], [147.3, 305.1],
  [164.6, 276.9], [182.9, 249.2], [201.3, 221.4], [218.3, 193.0], [234.9, 164.3],
  [259.8, 142.5], [270.9, 114.6], [296.9, 102.4], [311.1, 111.1], [309.6, 111.8],
  [309.5, 111.8],
]

const path = `M ${points.map(([x, y]) => `${x} ${y}`).join(' L ')}`
const dots = points.map(([x, y], index) => ({ x, y, index }))
const last = points[points.length - 1]
</script>

<template>
  <figure class="route-trace">
    <svg
      viewBox="60 0 290 400"
      role="img"
      aria-label="A real vessel track from January 2018 on a 3-minute grid: 61 positions over three hours in the Saronic Gulf."
    >
      <path class="route" :d="path" />
      <circle v-for="d in dots" :key="d.index" :cx="d.x" :cy="d.y" r="2.4" class="dot" />
      <circle :cx="points[0][0]" :cy="points[0][1]" r="6" class="start" />
      <circle :cx="last[0]" :cy="last[1]" r="7" class="end" />
    </svg>
    <figcaption>A real ship, January 2018 · one dot every 3 minutes</figcaption>
  </figure>
</template>

<style scoped>
.route-trace {
  margin: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 18px;
}
.route-trace svg { width: 100%; max-width: 330px; height: auto; display: block; overflow: visible; }
.route { fill: none; stroke: var(--accent); stroke-width: 2.4; stroke-linecap: round; stroke-linejoin: round; opacity: 0.55; }
.dot { fill: var(--accent); }
.start { fill: var(--bg); stroke: var(--muted); stroke-width: 2; }
.end { fill: var(--accent); stroke: var(--bg); stroke-width: 3; }
figcaption { font-size: 15px; color: var(--faint); text-align: center; }
</style>
