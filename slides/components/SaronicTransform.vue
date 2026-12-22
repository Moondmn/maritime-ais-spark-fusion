<script setup lang="ts">
// Real Saronic Gulf corridor around Piraeus, Perama and Salamina.
// Track: real 18-step, 3-minute resampled passage from the January 2018 data.
const lonMin = 23.47
const lonMax = 23.69
const latMin = 37.87
const latMax = 38.02

const W = 500
const H = 270
const pad = 22

const px = (lon: number) => +(pad + ((lon - lonMin) / (lonMax - lonMin)) * (W - pad * 2)).toFixed(1)
const py = (lat: number) => +(H - pad - ((lat - latMin) / (latMax - latMin)) * (H - pad * 2)).toFixed(1)

const track: [number, number][] = [
  [23.5520, 38.0009], [23.5495, 37.9920], [23.5471, 37.9830], [23.5455, 37.9739],
  [23.5464, 37.9651], [23.5513, 37.9567], [23.5612, 37.9541], [23.5721, 37.9516],
  [23.5832, 37.9494], [23.5934, 37.9473], [23.5995, 37.9452], [23.6034, 37.9422],
  [23.6033, 37.9374], [23.5999, 37.9296], [23.5993, 37.9200], [23.6005, 37.9100],
  [23.6017, 37.9004], [23.6027, 37.8911],
]

// Real sampled berthed / background positions around the ports.
const parked: [number, number][] = [
  [23.648, 37.938], [23.647, 37.932], [23.640, 37.942], [23.625, 37.941],
  [23.623, 37.935], [23.669, 37.940], [23.682, 37.933], [23.682, 37.930],
  [23.609, 37.956], [23.595, 37.954], [23.568, 37.954], [23.569, 37.955],
  [23.552, 37.954], [23.538, 37.897], [23.549, 37.874], [23.641, 37.945],
  [23.635, 37.939], [23.653, 37.936], [23.618, 37.947], [23.575, 37.958],
  [23.530, 37.940], [23.515, 37.960], [23.584, 37.884], [23.642, 37.890],
]

// Irregular raw pings along the same passage: bursts, a silent gap, and one corrupt jump.
const raw: [number, number][] = [
  [23.5520, 38.0009], [23.5515, 37.9994], [23.5511, 37.9981], [23.5504, 37.9958],
  [23.5471, 37.9830], [23.5468, 37.9818], [23.5458, 37.9752],
  [23.5513, 37.9567], [23.5525, 37.9563], [23.5540, 37.9559], [23.5612, 37.9541],
  [23.5832, 37.9494], [23.5851, 37.9490], [23.5934, 37.9473], [23.5995, 37.9452],
  [23.6034, 37.9422], [23.6033, 37.9409], [23.6033, 37.9374],
  [23.5993, 37.9200], [23.6001, 37.9142], [23.6017, 37.9004], [23.6027, 37.8911],
]
const jump: [number, number] = [23.668, 37.988]

const history = track.slice(0, 10)
const future = track.slice(9)
const now = track[9]
const drEnd: [number, number] = [23.662, 37.933]
const toPath = (pts: [number, number][]) => pts.map(([lon, lat], i) => `${i ? 'L' : 'M'}${px(lon)},${py(lat)}`).join(' ')

const places = [
  { name: 'Piraeus', lon: 23.642, lat: 37.942 },
  { name: 'Salamina', lon: 23.500, lat: 37.945 },
]
</script>

<template>
  <div class="map-pair">
    <figure class="map">
      <figcaption><b>Before</b> raw AIS pings</figcaption>
      <svg :viewBox="`0 0 ${W} ${H}`" role="img" aria-label="Raw AIS pings: dense parked clusters, irregular bursts, gaps and a corrupt GPS jump.">
        <circle v-for="([lon, lat], i) in parked" :key="'p' + i" :cx="px(lon)" :cy="py(lat)" r="3.4" class="parked" />
        <line :x1="px(23.5934)" :y1="py(37.9473)" :x2="px(jump[0])" :y2="py(jump[1])" class="jump-line" />
        <circle :cx="px(jump[0])" :cy="py(jump[1])" r="6" class="jump" />
        <text :x="px(jump[0]) - 10" :y="py(jump[1]) - 12" text-anchor="end" class="lbl warn">corrupt jump · 102 kn</text>
        <circle v-for="([lon, lat], i) in raw" :key="'r' + i" :cx="px(lon)" :cy="py(lat)" r="3.4" class="raw" />
        <text :x="px(23.5466)" :y="py(37.9660)" class="lbl" text-anchor="end" dx="-10">gap</text>
        <text v-for="p in places" :key="'a' + p.name" :x="px(p.lon)" :y="py(p.lat) + 26" class="place" text-anchor="middle">{{ p.name }}</text>
      </svg>
      <p class="map-note">irregular 10–329 s spacing · gaps · noise · most ships parked</p>
    </figure>

    <figure class="map map-after">
      <figcaption><b>After</b> clean track on a 3-minute grid</figcaption>
      <svg :viewBox="`0 0 ${W} ${H}`" role="img" aria-label="The same passage after cleaning and 3-minute resampling: 30-minute history, the real curved future path, and the straight-line dead-reckoning guess that overshoots the turn.">
        <line :x1="px(now[0])" :y1="py(now[1])" :x2="px(drEnd[0])" :y2="py(drEnd[1])" class="dr" />
        <circle :cx="px(drEnd[0])" :cy="py(drEnd[1])" r="5" class="dr-dot" />
        <text :x="px(drEnd[0]) + 6" :y="py(now[1]) - 14" text-anchor="end" class="lbl">straight-line guess</text>
        <line :x1="px(drEnd[0])" :y1="py(drEnd[1])" :x2="px(track[17][0])" :y2="py(track[17][1])" class="res" />
        <text :x="px(23.628)" :y="py(37.900)" class="lbl accent">model correction</text>
        <path :d="toPath(history)" class="hist" />
        <circle v-for="([lon, lat], i) in history" :key="'h' + i" :cx="px(lon)" :cy="py(lat)" r="3.6" class="hist-dot" />
        <path :d="toPath(future)" class="fut" />
        <circle v-for="([lon, lat], i) in future.slice(1)" :key="'f' + i" :cx="px(lon)" :cy="py(lat)" r="3.6" class="fut-dot" />
        <circle :cx="px(now[0])" :cy="py(now[1])" r="7" class="now" />
        <text :x="px(now[0]) - 12" :y="py(now[1]) + 24" text-anchor="end" class="lbl strong">now</text>
        <text :x="px(23.540)" :y="py(37.997)" text-anchor="end" class="lbl">past 30 min</text>
        <text :x="px(23.585)" :y="py(37.888)" text-anchor="end" class="lbl accent">real future</text>
      </svg>
      <p class="map-note">regular steps · long gaps never filled · ready for sequence models</p>
    </figure>
  </div>
</template>

<style scoped>
.map-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
.map {
  margin: 0;
  padding: 18px 20px 16px;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
}
.map-after { border-color: var(--accent-line); }
figcaption { font-size: 18px; color: var(--muted); margin-bottom: 6px; }
figcaption b { color: var(--text); margin-right: 6px; }
.map-after figcaption b { color: var(--accent); }
svg { width: 100%; height: auto; display: block; }
.map-note { margin-top: 6px; font-size: 15px; color: var(--faint); }

.parked { fill: var(--faint); opacity: 0.45; }
.raw { fill: var(--base); }
.jump-line { stroke: var(--warn); stroke-width: 1.8; stroke-dasharray: 5 4; }
.jump { fill: var(--warn); }
.place { fill: var(--faint); font-size: 14px; font-weight: 600; letter-spacing: 0.04em; }
.lbl { fill: var(--muted); font-size: 15px; font-weight: 600; }
.lbl.warn { fill: var(--warn); }
.lbl.accent { fill: var(--accent); }
.lbl.strong { fill: var(--text); }

.hist { fill: none; stroke: var(--base); stroke-width: 2.4; }
.hist-dot { fill: var(--base); }
.fut { fill: none; stroke: var(--accent); stroke-width: 2.8; }
.fut-dot { fill: var(--accent); }
.now { fill: var(--bg); stroke: var(--text); stroke-width: 3; }
.dr { stroke: var(--warn); stroke-width: 2.2; stroke-dasharray: 7 5; }
.dr-dot { fill: var(--warn); }
.res { stroke: var(--accent); stroke-width: 1.8; stroke-dasharray: 2 4; }
</style>
