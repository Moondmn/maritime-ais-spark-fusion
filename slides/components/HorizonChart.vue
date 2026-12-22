<script setup lang="ts">
// Underway Haversine MAE (km), reports/metrics_trajectory.json
const xs = [110, 290, 470]
const top = 26
const bottom = 286
const max = 8.5
const y = (v: number) => bottom - (v / max) * (bottom - top)

const series = [
  { key: 'dr', name: 'Straight-line (dead reckoning)', values: [1.4808, 3.5167, 7.9825], end: '7.98 km' },
  { key: 'stay', name: 'Assume ship stays put', values: [2.3340, 3.2386, 3.2078], end: '3.21 km' },
  { key: 'gru', name: 'Our model (FusionGRU + context)', values: [0.5830, 1.1110, 1.6898], end: '1.69 km' },
].map(s => ({ ...s, points: s.values.map((v, i) => `${xs[i]},${y(v)}`).join(' ') }))

const ticks = [0, 2, 4, 6, 8]
</script>

<template>
  <figure class="horizon">
    <svg
      viewBox="0 0 620 336"
      role="img"
      aria-label="Average error in kilometres for moving ships at 15, 30 and 60 minutes. Straight-line: 1.48, 3.52, 7.98. Stay put: 2.33, 3.24, 3.21. Our model: 0.58, 1.11, 1.69."
    >
      <g v-for="t in ticks" :key="t">
        <line x1="70" x2="500" :y1="y(t)" :y2="y(t)" :class="t === 0 ? 'axis' : 'grid'" />
        <text x="58" :y="y(t) + 5" text-anchor="end" class="tick">{{ t }}</text>
      </g>
      <text x="58" y="14" text-anchor="end" class="tick">km</text>
      <text v-for="(x, i) in xs" :key="x" :x="x" y="318" text-anchor="middle" class="tick">{{ ['15 min', '30 min', '60 min'][i] }}</text>

      <polyline v-for="s in series" :key="s.key" :points="s.points" :class="['line', s.key]" fill="none" />
      <g v-for="s in series" :key="'d' + s.key">
        <circle v-for="(v, i) in s.values" :key="i" :cx="xs[i]" :cy="y(v)" r="5" :class="['pt', s.key]" />
      </g>

      <text x="490" :y="y(7.9825) + 6" class="end dr" text-anchor="start" dx="0">7.98</text>
      <text x="490" :y="y(3.2078) + 6" class="end stay">3.21</text>
      <text x="490" :y="y(1.6898) + 6" class="end gru">1.69</text>
    </svg>
    <div class="legend">
      <span v-for="s in series" :key="'l' + s.key"><i :class="s.key" />{{ s.name }}</span>
    </div>
  </figure>
</template>

<style scoped>
.horizon { margin: 0; }
svg { width: 100%; height: auto; display: block; }
.grid { stroke: var(--line); stroke-width: 1; }
.axis { stroke: var(--line-strong); stroke-width: 1.2; }
.tick { font-size: 16px; fill: var(--faint); }
.line { stroke-width: 3; stroke-linejoin: round; }
.line.dr { stroke: var(--warn); }
.line.stay { stroke: var(--faint); stroke-dasharray: 6 6; stroke-width: 2.4; }
.line.gru { stroke: var(--accent); stroke-width: 4.5; }
.pt { stroke: var(--bg); stroke-width: 2.5; }
.pt.dr { fill: var(--warn); }
.pt.stay { fill: var(--faint); }
.pt.gru { fill: var(--accent); }
.end { font-size: 20px; font-weight: 700; transform: translateX(16px); }
.end.dr { fill: var(--warn); }
.end.stay { fill: var(--faint); }
.end.gru { fill: var(--accent); }
.legend { display: flex; flex-wrap: wrap; gap: 8px 24px; margin-top: 10px; font-size: 16px; color: var(--muted); padding-left: 40px; }
.legend span { display: inline-flex; align-items: center; gap: 8px; }
.legend i { display: inline-block; width: 18px; height: 4px; border-radius: 2px; }
.legend i.dr { background: var(--warn); }
.legend i.stay { background: var(--faint); }
.legend i.gru { background: var(--accent); }
</style>
