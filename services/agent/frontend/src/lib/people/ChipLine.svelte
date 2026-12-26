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
		hold = false, // the list is on its way: keep the line's place, with no filter in it yet
		children
	} = $props();
</script>

{#if hold}
	<div class="hold" aria-hidden="true">{#each [92, 104, 84] as width}<span class="ui sk" style:width="{width}px"></span>{/each}</div>
{:else}
	<div class="chipline" role="group" aria-label={label}>
		{@render children?.()}
		{#if dirty}
			<button class="btn quiet sm clear" onclick={() => onclear()}><X aria-hidden="true" />Clear filters</button>
		{/if}
	</div>
{/if}

<style>
	.chipline { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 14px; min-width: 0; }
	/* The chips of every part flow in this one line. */
	.chipline > :global(.chips) { display: contents; }
	/* A gap after a group, not before it: a wrapped row starts at the edge. */
	.chipline :global(:is(.chip-group, .chip-menu)) { margin-left: 0; }
	.chipline :global(.chip-group) { margin-right: 8px; }
	.clear { margin-left: auto; }
	.hold { display: flex; gap: 6px; height: 32px; margin-bottom: 14px; overflow: hidden; }
	.hold .sk { height: 100%; border-radius: 16px; flex: none; }
	@media (hover: none) and (pointer: coarse) { .hold { height: 44px; } }
	@media (max-width: 640px) {
		.hold { height: 44px; margin-bottom: 12px; }
		.chipline { flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; margin-inline: calc(-1 * var(--gutter)); padding-inline: var(--gutter); scroll-padding-inline: var(--gutter); margin-bottom: 12px; }
		.chipline::-webkit-scrollbar { display: none; }
		.chipline > :global(*) { flex: none; }
		.chipline :global(.chip-group) { margin-right: 0; }
		.clear { margin-left: 0; }
	}
</style>
