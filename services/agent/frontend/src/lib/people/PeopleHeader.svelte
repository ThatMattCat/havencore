<script>
	// The heading of a People page with the links between its lists.
	import { page } from '$app/state';

	let { title, subtitle = '', children } = $props();
	const views = [
		{ href: '/people', label: 'Known' },
		{ href: '/people/detections', label: 'Face events' },
		{ href: '/people/unknowns', label: 'Needs review' }
	];
</script>

<header class="top">
	<div class="words">
		<h1>{title}</h1>
		{#if subtitle}<p>{subtitle}</p>{/if}
	</div>
	{@render children?.()}
	<nav class="sub-nav" aria-label="People">
		{#each views as view (view.href)}
			{@const here = page.url.pathname === view.href}
			<a href={view.href} class:active={here} aria-current={here ? 'page' : undefined}>{view.label}</a>
		{/each}
	</nav>
</header>

<style>
	.top { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 22px; margin-bottom: 18px; }
	.words { min-width: 0; }
	h1 { font-size: 27px; font-weight: 650; color: var(--heading); }
	p { margin-top: 2px; font-size: 13px; line-height: 1.5; color: var(--muted); }
	.sub-nav { margin-left: auto; }
	.sub-nav a { display: inline-flex; align-items: center; justify-content: center; min-height: 36px; font-size: 13px; font-weight: 580; white-space: nowrap; overflow: hidden; }
	@media (hover: none) and (pointer: coarse) {
		.sub-nav a { min-height: 44px; }
	}
	@media (max-width: 640px) {
		h1 { font-size: 22px; }
		.sub-nav { width: 100%; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); margin-left: 0; }
		.sub-nav a { min-height: 44px; padding-inline: 4px; }
	}
</style>
