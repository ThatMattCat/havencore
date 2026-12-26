<script>
	// One line of filters above a People list: FilterChips, then whatever
	// else the page adds (a FormChip), then "Clear filters". On a wide page
	// the line wraps; on a phone it is one row that scrolls sideways, out to
	// the edges of the screen.
	import { X } from '$lib/icons';

	let {
		label = 'Filters',
		dirty = false, // a filter is set
		onclear, // () => clear them all
		children
	} = $props();
</script>

<div class="chipline" role="group" aria-label={label}>
	{@render children?.()}
	{#if dirty}
		<button class="btn quiet sm clear" onclick={() => onclear()}><X aria-hidden="true" />Clear filters</button>
	{/if}
</div>

<style>
	.chipline { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 14px; min-width: 0; }
	/* The chips of every part flow in this one line. */
	.chipline > :global(.chips) { display: contents; }
	/* A gap after a group, not before it: a wrapped row starts at the edge. */
	.chipline :global(:is(.chip-group, .chip-menu)) { margin-left: 0; }
	.chipline :global(.chip-group) { margin-right: 8px; }
	.clear { margin-left: auto; }
	@media (max-width: 640px) {
		.chipline { flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; margin-inline: calc(-1 * var(--gutter)); padding-inline: var(--gutter); scroll-padding-inline: var(--gutter); margin-bottom: 12px; }
		.chipline::-webkit-scrollbar { display: none; }
		.chipline > :global(*) { flex: none; }
		.chipline :global(.chip-group) { margin-right: 0; }
		.clear { margin-left: 0; }
	}
</style>
