<script setup lang="ts">
// 60-minute LightGBM, underway MAE improvement vs motion-only set A,
// paired vessel-level bootstrap 95% CI. reports/metrics_trajectory.json (bootstrap, p3600)
type Row = { label: string; tag: string; m: number; lo: number; hi: number; kind: 'pos' | 'neg' | 'zero' | 'all' }

const rows: Row[] = [
  { label: 'Vessel type & flag', tag: 'B', m: 118.4, lo: 87.2, hi: 150.0, kind: 'pos' },
  { label: 'Local time of day', tag: 'T', m: 29.2, lo: 19.3, hi: 38.8, kind: 'pos' },
  { label: 'Geography', tag: 'C', m: 6.8, lo: -2.4, hi: 15.8, kind: 'zero' },
  { label: 'Weather (3-hourly)', tag: 'D', m: -22.6, lo: -35.9, hi: -9.8, kind: 'neg' },
  { label: 'All except weather', tag: 'E', m: 129.5, lo: 99.8, hi: 159.4, kind: 'all' },
]

const min = -50
const max = 170
const left = 290
const width = 270
const x = (v: number) => left + ((v - min) / (max - min)) * width
const zero = x(0)
const rowY = [36, 92, 148, 204, 280]
const bar = 26
const geo = rows.map((r, i) => ({
  ...r,
  y: rowY[i],
  x0: Math.min(x(r.m), zero),
  w: Math.abs(x(r.m) - zero),
  text: `${r.m >= 0 ? '+' : '−'}${Math.abs(Math.round(r.m))} m`,
}))
</script>

<template>
  <figure class="contrib">
    <svg
      viewBox="0 0 660 320"
      role="img"
      aria-label="Metres of 60-minute error removed compared with motion only. Vessel type plus 118 metres. Local time plus 29. Geography plus 7, not significant. Weather minus 23, worse. All except weather plus 130."
    >
      <line :x1="zero" :x2="zero" y1="10" y2="302" class="zero" />
      <line x1="20" x2="640" y1="243" y2="243" class="sep" />
      <g v-for="r in geo" :key="r.label">
        <text x="270" :y="r.y + 6" text-anchor="end" :class="['row', r.kind]">{{ r.label }}</text>
        <rect :x="r.x0" :y="r.y - bar / 2" :width="r.w" :height="bar" rx="3" :class="['bar', r.kind]" />
        <line :x1="x(r.lo)" :x2="x(r.hi)" :y1="r.y" :y2="r.y" class="ci" />
        <line :x1="x(r.lo)" :x2="x(r.lo)" :y1="r.y - 8" :y2="r.y + 8" class="ci" />
        <line :x1="x(r.hi)" :x2="x(r.hi)" :y1="r.y - 8" :y2="r.y + 8" class="ci" />
        <text x="584" :y="r.y + 7" :class="['val', r.kind]">{{ r.text }}</text>
      </g>
      <text :x="zero" y="318" text-anchor="middle" class="axis-note">0 = same as motion only</text>
    </svg>
  </figure>
</template>

<style scoped>
.contrib { margin: 0; }
svg { width: 100%; height: auto; display: block; }
.zero { stroke: var(--muted); stroke-width: 1.2; opacity: 0.6; }
.sep { stroke: var(--line); stroke-dasharray: 3 5; }
.row { font-size: 19px; fill: var(--muted); }
.row.all { fill: var(--text); font-weight: 700; }
.bar.pos { fill: var(--accent); opacity: 0.75; }
.bar.all { fill: var(--accent); }
.bar.zero { fill: var(--faint); }
.bar.neg { fill: var(--warn); }
.ci { stroke: var(--text); stroke-width: 1.6; opacity: 0.8; }
.val { font-size: 19px; font-weight: 700; fill: var(--text); }
.val.zero { fill: var(--faint); }
.val.neg { fill: var(--warn); }
.val.all, .val.pos { fill: var(--accent); }
.axis-note { font-size: 14px; fill: var(--faint); }
</style>
