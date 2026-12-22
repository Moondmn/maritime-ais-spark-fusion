<script setup lang="ts">
// 60-minute LightGBM, full context set E, same untouched test set.
// reports/metrics_trajectory.json (adaptive_vs_uniform)
const rows = [
  { label: 'Smart sample', meta: '223k rows · 8 s', value: 1.9719, best: true },
  { label: 'Random sample, same size', meta: '223k rows · 8 s', value: 2.3515 },
  { label: 'Random sample, 6.7× bigger', meta: '1.5M rows · 41 s', value: 2.2071 },
]
const max = 2.5
</script>

<template>
  <figure class="sampling" role="img" aria-label="60-minute error for moving ships. Smart sample: 1.97 km. Random sample of the same size: 2.35 km. Random sample 6.7 times bigger: 2.21 km.">
    <div v-for="r in rows" :key="r.label" class="row" :class="{ best: r.best }">
      <div class="head">
        <span class="name">{{ r.label }} <small>{{ r.meta }}</small></span>
        <span class="val">{{ r.value.toFixed(2) }} km</span>
      </div>
      <div class="track"><div class="fill" :style="{ width: `${(r.value / max) * 100}%` }" /></div>
    </div>
  </figure>
</template>

<style scoped>
.sampling { margin: 0; display: flex; flex-direction: column; gap: 20px; }
.head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
.name { font-size: 18px; color: var(--text); font-weight: 600; }
.name small { font-size: 15px; color: var(--faint); font-weight: 400; margin-left: 8px; }
.val { font-size: 20px; font-weight: 700; color: var(--muted); }
.best .val { color: var(--accent); }
.track { height: 14px; background: var(--surface-2); border-radius: 7px; overflow: hidden; }
.fill { height: 100%; background: var(--faint); border-radius: 7px; }
.best .fill { background: var(--accent); }
</style>
