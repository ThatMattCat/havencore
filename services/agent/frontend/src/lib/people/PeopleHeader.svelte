<script>
	// The heading of a People page.
	let { title, subtitle = '', children } = $props();
</script>

<header class="top">
	<div class="words">
		<h1>{title}</h1>
		{#if subtitle}<p>{subtitle}</p>{/if}
	</div>
	{@render children?.()}
</header>

<style>
	.top { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 22px; margin-bottom: 18px; }
	.words { min-width: 0; }
	h1 { font-size: 27px; font-weight: 650; color: var(--heading); }
	p { margin-top: 2px; font-size: 13px; line-height: 1.5; color: var(--muted); }
	@media (max-width: 640px) {
		h1 { font-size: 22px; }
	}
</style>
