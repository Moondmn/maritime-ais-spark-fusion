<script setup lang="ts">
// 60-min Underway MAE (km): full_16m (Local, 131.2M raw) vs full_31m (Colab, 243.7M raw)
const rows = [
  { name: 'LightGBM (A)', m16: 2.016, m31: 2.015 },
  { name: 'LightGBM (E)', m16: 1.899, m31: 1.886 },
  { name: 'MLP (E)', m16: 1.855, m31: 1.770 },
  { name: 'FusionGRU (A)', m16: 1.742, m31: 1.686 },
  { name: 'FusionGRU (E)', m16: 1.715, m31: 1.634 },
  { name: 'FusionGRU (E nowx)', m16: 1.690, m31: 1.623, best: true },
]

const L = 195
const R = 570
const minV = 1.4
const maxV = 2.15
const x = (v: number) => L + ((v - minV) / (maxV - minV)) * (R - L)
const rowH = 44
const top = 16
</script>

<template>
  <figure class="cmp">
    <svg
      viewBox="0 0 640 306"
      role="img"
      aria-label="60-minute underway MAE comparison between full_16m local and full_31m Colab runs. Every model improves with 31 months; FusionGRU E_nowx drops from 1.690 km to 1.623 km."
    >
      <g v-for="t in [1.5, 1.7, 1.9, 2.1]" :key="t">
        <line :x1="x(t)" :x2="x(t)" y1="10" :y2="top + rows.length * rowH - 6" class="grid" />
        <text :x="x(t)" :y="top + rows.length * rowH + 14" text-anchor="middle" class="tick">{{ t.toFixed(1) }} km</text>
      </g>

      <g v-for="(r, i) in rows" :key="r.name">
        <text :x="L - 14" :y="top + i * rowH + 20" text-anchor="end" :class="['lbl', { best: r.best }]">{{ r.name }}</text>
        <!-- 16m bar -->
        <rect :x="L" :y="top + i * rowH + 2" :width="x(r.m16) - L" height="12" rx="3" class="bar16" />
        <text :x="x(r.m16) + 8" :y="top + i * rowH + 13" class="val16">{{ r.m16.toFixed(3) }}</text>
        <!-- 31m bar -->
        <rect :x="L" :y="top + i * rowH + 18" :width="x(r.m31) - L" height="12" rx="3" class="bar31" :class="{ best: r.best }" />
        <text :x="x(r.m31) + 8" :y="top + i * rowH + 29" :class="['val31', { best: r.best }]">{{ r.m31.toFixed(3) }}</text>
      </g>
    </svg>
    <div class="legend">
      <span><i class="b16" />full_16m (Local · 131.2M raw)</span>
      <span><i class="b31" />full_31m (Colab L4 · 243.7M raw)</span>
    </div>
  </figure>
</template>

<style scoped>
.cmp { margin: 0; }
svg { width: 100%; height: auto; display: block; }
.grid { stroke: var(--line); stroke-width: 1; }
.tick { font-size: 14px; fill: var(--faint); }
.lbl { font-size: 16px; fill: var(--muted); font-weight: 500; }
.lbl.best { fill: var(--accent); font-weight: 700; }
.bar16 { fill: var(--line-strong); }
.bar31 { fill: var(--accent); opacity: 0.85; }
.bar31.best { opacity: 1; }
.val16 { font-size: 14px; fill: var(--faint); }
.val31 { font-size: 14px; fill: var(--text); font-weight: 650; }
.val31.best { fill: var(--accent); font-weight: 700; }
.legend { display: flex; gap: 24px; margin-top: 8px; font-size: 15px; color: var(--muted); padding-left: 14px; }
.legend span { display: inline-flex; align-items: center; gap: 8px; }
.legend i { display: inline-block; width: 16px; height: 10px; border-radius: 3px; }
.legend i.b16 { background: var(--line-strong); }
.legend i.b31 { background: var(--accent); }
</style>
