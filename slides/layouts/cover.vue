<template>
  <div class="slidev-layout cover-layout">
    <div class="section-grid-bg" aria-hidden="true" />
    <div class="cover-copy">
      <slot />
    </div>
    <div class="cover-art">
      <slot name="art" />
    </div>
  </div>
</template>
