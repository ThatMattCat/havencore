<script>
	// The events that belong to one visit: linked on one camera, a short time
	// apart. The open one is marked; a press moves along the chain.
	import { Link2 } from '$lib/icons';
	import { clockOf } from '$lib/cameras/format.js';
	import { laterWords, stepClocks } from '$lib/cameras/words.js';

	let {
		chain, // { steps: [{ id, gap }], complete } from the open event's store
		current, // the open event's id
		onfollow // (id) => open a linked event
	} = $props();

	let nav = $state();
	const clocks = $derived(stepClocks(chain.steps.map((step) => step.id)));

	// On a phone the chain scrolls sideways: keep the open event in sight.
	$effect(() => {
		void [current, chain.steps.length];
		nav?.querySelector('[aria-current]')?.scrollIntoView({ inline: 'center', block: 'nearest' });
	});
</script>

<nav class="chain" aria-label="Linked events" bind:this={nav}>
	<Link2 size={16} aria-hidden="true" />
	<span class="what">One visit{chain.complete ? `, ${chain.steps.length} events` : ''}</span>
	{#each chain.steps as step, i (step.id)}
		{#if i && step.gap !== null}<span class="gap num">{laterWords(step.gap)}</span>{/if}
		{#if step.id === current}
			<span class="hop num" aria-current="true">{clocks[i]}</span>
		{:else}
			<button class="hop num" aria-label="the event at {clockOf(step.id)}" title="Open the event at {clocks[i]}" onclick={() => onfollow(step.id)}>{clocks[i]}</button>
		{/if}
	{/each}
</nav>

<style>
	.chain { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin: 0 18px 12px; padding: 7px 8px 7px 12px; border-radius: 12px; background: var(--tint-blue); font-size: 13px; color: var(--secondary); }
	.chain > :global(svg) { color: var(--blue); flex: none; }
	.hop { display: inline-flex; align-items: center; gap: 6px; height: 28px; padding: 0 10px; border-radius: 8px; background: #151a2a; color: var(--text); font-size: 12.5px; font-weight: 550; border: 1px solid transparent; }
	button.hop:hover { border-color: var(--blue); color: #fff; }
	.hop[aria-current] { background: var(--blue); color: #08121f; }
	.gap { font-size: 12px; color: var(--muted); }
	/* A touch screen of any width: a step is 44 px, as on a phone. */
	@media (hover: none) and (pointer: coarse) {
		.hop { height: 44px; padding: 0 14px; }
	}
	@container event (max-width: 559px) {
		.chain { flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; margin-inline: 14px; padding: 8px 10px 8px 12px; }
		.chain::-webkit-scrollbar { display: none; }
		.what, .gap { flex: none; }
		.hop { height: 44px; padding: 0 14px; flex: none; }
	}
</style>
