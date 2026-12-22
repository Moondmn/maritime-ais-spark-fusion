<script setup lang="ts">
// Validation (Nov-Dec 2018) vs Test (4 seasons 2019) Underway MAE (km) at 60 min (p3600)
// Source: reports/metrics_trajectory.json (full_16m)
const rows = [
  { name: 'LightGBM (A)', val: 2.072, test: 2.016 },
  { name: 'LightGBM (E nowx)', val: 1.944, test: 1.887 },
  { name: 'LightGBM (E)', val: 1.924, test: 1.899 },
  { name: 'MLP (A)', val: 2.019, test: 1.999 },
  { name: 'MLP (E)', val: 1.812, test: 1.855 },
  { name: 'FusionGRU (A)', val: 1.815, test: 1.742 },
  { name: 'FusionGRU (E)', val: 1.737, test: 1.715 },
  { name: 'FusionGRU (E nowx)', val: 1.768, test: 1.690, best: true },
]

const L = 190
const R = 570
const minV = 1.60
const maxV = 2.15
const x = (v: number) => L + ((v - minV) / (maxV - minV)) * (R - L)
const rowH = 34
const top = 26
</script>

<template>
  <figure class="vt">
    <svg
      viewBox="0 0 620 350"
      role="img"
      aria-label="Validation versus test 60-minute underway MAE for full_16m models showing tight generalization and no overfitting."
    >
      <g v-for="t in [1.65, 1.75, 1.85, 1.95, 2.05, 2.15]" :key="t">
        <line :x1="x(t)" :x2="x(t)" y1="12" :y2="top + rows.length * rowH - 8" class="grid" />
        <text :x="x(t)" :y="top + rows.length * rowH + 14" text-anchor="middle" class="tick">{{ t.toFixed(2) }}</text>
      </g>
      <text :x="(L + R) / 2" :y="top + rows.length * rowH + 38" text-anchor="middle" class="axis-lbl">60-min Underway MAE (km) - lower is better</text>

      <g v-for="(r, i) in rows" :key="r.name">
        <text :x="L - 12" :y="top + i * rowH + 16" text-anchor="end" :class="['lbl', { best: r.best }]">{{ r.name }}</text>
        <line
          :x1="Math.min(x(r.val), x(r.test))"
          :x2="Math.max(x(r.val), x(r.test))"
          :y1="top + i * rowH + 11"
          :y2="top + i * rowH + 11"
          :class="['conn', { warn: r.test > r.val }]"
        />
        <circle :cx="x(r.val)" :cy="top + i * rowH + 11" r="5.5" class="dot-val" />
        <circle :cx="x(r.test)" :cy="top + i * rowH + 11" :r="r.best ? 6.5 : 5.5" :class="['dot-test', { best: r.best }]" />
        <text
          :x="Math.max(x(r.val), x(r.test)) + 10"
          :y="top + i * rowH + 15"
          :class="['delta', { warn: r.test > r.val }]"
        >
          {{ (r.test - r.val >= 0 ? '+' : '') + ((r.test - r.val) * 1000).toFixed(0) }} m
        </text>
      </g>
    </svg>
    <div class="legend">
      <span><i class="v" />Validation (Nov–Dec 2018)</span>
      <span><i class="t" />Unseen Test (4 seasons 2019)</span>
    </div>
  </figure>
</template>

<style scoped>
.vt { margin: 0; }
svg { width: 100%; height: auto; display: block; }
.grid { stroke: var(--line); stroke-width: 1; }
.tick { font-size: 12.5px; fill: var(--faint); }
.axis-lbl { font-size: 12.5px; fill: var(--muted); }
.lbl { font-size: 14px; fill: var(--muted); font-weight: 500; }
.lbl.best { fill: var(--accent); font-weight: 700; }
.conn { stroke: var(--good); stroke-width: 2.6; opacity: 0.75; }
.conn.warn { stroke: var(--warn); }
.dot-val { fill: var(--indigo); stroke: var(--bg); stroke-width: 1.8; }
.dot-test { fill: var(--good); stroke: var(--bg); stroke-width: 1.8; }
.dot-test.best { fill: var(--accent); }
.delta { font-size: 12px; fill: var(--good); font-weight: 650; }
.delta.warn { fill: var(--warn); }
.legend { display: flex; gap: 22px; margin-top: 4px; font-size: 13.5px; color: var(--muted); padding-left: 16px; }
.legend span { display: inline-flex; align-items: center; gap: 7px; }
.legend i { display: inline-block; width: 11px; height: 11px; border-radius: 50%; }
.legend i.v { background: var(--indigo); }
.legend i.t { background: var(--good); }
</style>
