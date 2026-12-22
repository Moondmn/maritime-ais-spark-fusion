<script setup lang="ts">
const props = defineProps<{
  number: string
  kicker?: string
  heading?: string
  title?: string
  subtitle?: string
  topics?: string[]
  deckTitle?: string
}>()
</script>

<template>
  <div class="slidev-layout section-layout">
    <div class="section-grid-bg" aria-hidden="true" />
    <div class="section-glow" aria-hidden="true" />
    <div class="section-inner">
      <div class="section-num-col">
        <span class="section-num">{{ props.number }}</span>
      </div>
      <div class="section-copy">
        <p class="eyebrow kicker-bar">{{ props.kicker ?? `Part ${props.number}` }}</p>
        <h1 v-if="props.heading || props.title" class="section-title">{{ props.heading ?? props.title }}</h1>
        <hr class="section-rule" />
        <p v-if="props.subtitle" class="section-sub">{{ props.subtitle }}</p>
        <div v-if="props.topics && props.topics.length" class="section-topics">
          <span v-for="t in props.topics" :key="t" class="topic-pill">{{ t }}</span>
        </div>
        <slot />
      </div>
    </div>
    <footer class="deck-foot section-foot">
      <span>{{ props.deckTitle ?? 'Piraeus AIS · Complete Technical Walkthrough' }}</span>
      <span class="section-foot-tag">Section {{ props.number }}</span>
    </footer>
  </div>
</template>
