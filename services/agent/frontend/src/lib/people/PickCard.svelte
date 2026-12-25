<script>
	// One card of a SelectList. Its checkbox sits at the top left, over the
	// card: shown on hover, on focus and while anything is selected, so the
	// card never changes size. On a touch screen a long press starts selecting.
	// The card takes the focus, so x and Shift x select it from the keyboard.
	import { getContext } from 'svelte';
	import Pick from '$lib/ui/Pick.svelte';
	import { SELECT } from './SelectList.svelte';

	let {
		id,
		label, // the checkbox's name: "Select Unknown, Front porch, 12:04"
		flaw = '', // why the last action left this card as it was, when the list does not say
		children
	} = $props();

	const HOLD_MS = 500;
	const list = getContext(SELECT);
	const can = $derived(!!list?.can(id));
	const picked = $derived(!!list?.has(id));
	const why = $derived(flaw || list?.flaw(id) || '');

	let timer;
	let held = false;
	function down(event) {
		held = false;
		if (event.pointerType !== 'touch' || !can) return;
		timer = setTimeout(() => {
			held = true;
			list.hold(id);
		}, HOLD_MS);
	}
	const up = () => clearTimeout(timer);
	// The click that ends a long press must not press what was under the finger.
	function click(event) {
		if (!held) return;
		held = false;
		event.preventDefault();
		event.stopPropagation();
	}
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
<article
	class="card" class:pickable={can} data-pick={id} data-picked={picked ? '' : null} tabindex="0"
	onpointerdown={down} onpointerup={up} onpointercancel={up} onpointermove={up} onclickcapture={click}
	oncontextmenu={(event) => { if (held) event.preventDefault(); }}
>
	{#if can && list.shown}
		<span class="tick"><Pick checked={picked} disabled={list.busy} {label} onchange={(_, shift) => list.pick(id, shift)} /></span>
	{/if}
	{@render children?.()}
	{#if why}<p class="flaw" role="status">{why}</p>{/if}
</article>

<style>
	.card { position: relative; display: flex; flex-wrap: wrap; gap: 14px; min-width: 0; padding: 12px; border-radius: var(--radius-card); border: 1px solid var(--edge); background: var(--canvas); }
	.card:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
	.card[data-picked] { background: var(--tint-violet); border-color: var(--selected-edge); }
	.tick { position: absolute; top: 3px; left: 3px; z-index: 2; border-radius: 10px; background: #0c0e16cc; opacity: 0; }
	.card:hover .tick, .card:focus-within .tick, .card[data-picked] .tick, :global(.selectlist.picking) .tick { opacity: 1; }
	.flaw { flex-basis: 100%; font-size: 12.5px; line-height: 1.45; color: var(--amber); }
	@media (hover: none), (max-width: 640px) {
		.tick { opacity: 1; }
	}
</style>
