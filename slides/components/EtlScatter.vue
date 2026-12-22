<script setup lang="ts">
// Spark ETL wall time per month vs raw rows. reports/pipeline.json
const months = [
  { label: '2019-01', m: 4.480731, s: 37.14 }, { label: '2018-12', m: 4.690581, s: 40.25 },
  { label: '2018-11', m: 5.123636, s: 37.01 }, { label: '2018-01', m: 5.458182, s: 51.04 },
  { label: '2018-02', m: 5.562330, s: 36.41 }, { label: '2018-03', m: 6.338935, s: 45.78 },
  { label: '2019-04', m: 7.139650, s: 52.23 }, { label: '2018-05', m: 7.469644, s: 51.66 },
  { label: '2018-04', m: 7.608586, s: 48.80 }, { label: '2018-10', m: 8.362095, s: 55.67 },
  { label: '2018-06', m: 8.815515, s: 60.55 }, { label: '2019-07', m: 9.276166, s: 67.11 },
  { label: '2019-10', m: 10.944763, s: 74.86 }, { label: '2018-09', m: 12.759118, s: 70.94 },
  { label: '2018-08', m: 13.359220, s: 68.46 }, { label: '2018-07', m: 13.813130, s: 73.10 },
]

const L = 70
const R = 580
const T = 20
const B = 300
const x = (m: number) => L + (m / 15) * (R - L)
const y = (s: number) => B - (s / 80) * (B - T)
const fit = (m: number) => 4.001 * m + 21.63
</script>

<template>
  <figure class="etl">
    <svg
      viewBox="0 0 600 360"
      role="img"
      aria-label="Spark processing time per month against raw rows. 16 months, from 36 to 75 seconds as rows grow from 4.5 to 13.8 million; roughly 4 seconds per extra million rows."
    >
      <g v-for="t in [0, 20, 40, 60, 80]" :key="'y' + t">
        <line :x1="L" :x2="R" :y1="y(t)" :y2="y(t)" :class="t === 0 ? 'axis' : 'grid'" />
        <text :x="L - 12" :y="y(t) + 5" text-anchor="end" class="tick">{{ t }}</text>
      </g>
      <text v-for="t in [0, 5, 10, 15]" :key="'x' + t" :x="x(t)" :y="B + 26" text-anchor="middle" class="tick">{{ t }}M</text>
      <text :x="(L + R) / 2" y="356" text-anchor="middle" class="title">raw AIS rows in the month</text>
      <text :x="L - 12" y="10" text-anchor="end" class="title">sec</text>

      <line :x1="x(4)" :y1="y(fit(4))" :x2="x(14.4)" :y2="y(fit(14.4))" class="fit" />
      <text :x="x(9.6)" :y="y(fit(14.4)) - 8" class="fit-label">≈ 4 s per extra million rows</text>

      <circle v-for="p in months" :key="p.label" :cx="x(p.m)" :cy="y(p.s)" r="6.5" class="dot">
        <title>{{ p.label }}: {{ p.m.toFixed(2) }}M rows, {{ p.s.toFixed(1) }} s</title>
      </circle>
    </svg>
  </figure>
</template>

<style scoped>
.etl { margin: 0; }
svg { width: 100%; height: auto; display: block; }
.grid { stroke: var(--line); }
.axis { stroke: var(--line-strong); stroke-width: 1.2; }
.tick, .title { font-size: 16px; fill: var(--faint); }
.dot { fill: var(--accent); stroke: var(--bg); stroke-width: 2; }
.fit { stroke: var(--muted); stroke-width: 1.6; stroke-dasharray: 6 6; }
.fit-label { font-size: 16px; fill: var(--muted); }
</style>
