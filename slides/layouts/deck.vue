<script setup lang="ts">
import { computed } from 'vue'
import { useNav } from '@slidev/client'

const props = defineProps<{
  section?: string
  group?: string
  dense?: boolean
  backup?: string
  total?: number
  deckTitle?: string
}>()

// Main talk = cover (1) … last content slide (default 14 for short deck).
const mainCount = computed(() => props.total ?? 14)
const { currentPage } = useNav()
const segments = computed(() => Array.from({ length: mainCount.value }, (_, i) => i + 1 <= currentPage.value))
const pct = computed(() => Math.min(100, Math.round((currentPage.value / Math.max(1, mainCount.value)) * 100)))
</script>

<template>
  <div class="slidev-layout deck-layout" :class="{ 'deck-dense': props.dense }">
    <div class="deck-content deck-body">
      <div v-if="props.section || props.group" class="eyebrow-row">
        <p v-if="props.section" class="eyebrow kicker-bar">{{ props.section }}</p>
        <span v-if="props.group" class="group-chip">{{ props.group }}</span>
      </div>
      <slot />
    </div>
    <footer class="deck-foot">
      <span>{{ props.deckTitle ?? 'Piraeus AIS · Big Data project' }}</span>
      <span v-if="props.backup">{{ props.backup }}</span>
      <span v-else-if="mainCount > 20" class="deck-progress-bar" :aria-label="`Slide ${currentPage} of ${mainCount}`">
        <span class="bar-track"><i :style="{ width: pct + '%' }" /></span>
        <span class="bar-num">{{ currentPage }} / {{ mainCount }}</span>
      </span>
      <span v-else class="deck-progress" :aria-label="`Slide ${currentPage} of ${mainCount}`">
        <i v-for="(on, i) in segments" :key="i" :class="{ on }" />
      </span>
    </footer>
  </div>
</template>
