<script module>
	/** The context a PickCard reads its list from. */
	export const SELECT = Symbol('people select list');
</script>

<script>
	// A list on a People page whose cards can be selected: the heading with
	// the checkbox for everything shown, the cards (PickCard, as children),
	// and the bar with the actions, docked at the foot. The page owns the
	// selection ($lib/bulk/selection.js) and the actions; this part shows them
	// and answers the keyboard: x selects the focused card, Shift x a range,
	// Ctrl A everything shown, Delete asks to delete, Esc clears.
	// On a phone the checkboxes stay away until "Select" or a long press.
	import { setContext } from 'svelte';
	import { MediaQuery } from 'svelte/reactivity';
	import BulkBar from '$lib/ui/BulkBar.svelte';
	import SelectionHead from '$lib/ui/SelectionHead.svelte';
	import * as picks from '$lib/bulk/selection.js';

	let {
		ids, // the ids that can be selected now, in the order shown
		picked, // the selection
		onpick, // (selection) => void
		noun = 'rows',
		label, // names the list for a screen reader
		actions = [], // for the bar: [{ label, icon, danger, disabled, run }], at most three
		busy = false,
		flaws = {}, // id -> why the last action left that card as it was
		more = null, // rows the filters match, when that is more than the rows shown
		onmore = null, // () => select every matching row
		ondelete = null, // (id | null) => the Delete key: the selection, or the focused card when nothing is selected
		onclear = null, // () => the selection was cleared here
		what, // snippet: what the list holds
		tools, // snippet: controls at the right of the heading
		children
	} = $props();

	const compact = new MediaQuery('(max-width: 640px), (hover: none)');
	let selecting = $state(false);
	let root = $state();

	const sum = $derived(picks.summary(picked, ids));
	const can = $derived(new Set(ids));
	// No checkboxes: nothing can be selected, or a phone that is not selecting.
	const plain = $derived(sum.count === 0 && (!ids.length || (compact.current && !selecting)));

	function pick(id, shift = false) {
		if (busy || !can.has(id)) return;
		onpick(shift ? picks.range(picked, id, ids) : picks.toggle(picked, id));
	}
	function clear() {
		selecting = false;
		onpick(picks.none());
		onclear?.();
	}

	setContext(SELECT, {
		/** Cards draw their checkbox. */
		get shown() { return !plain; },
		get busy() { return busy; },
		can: (id) => can.has(id),
		has: (id) => picked.ids.has(id),
		flaw: (id) => flaws[id] ?? '',
		pick,
		/** A long press on a touch screen: start selecting with this card. */
		hold(id) {
			if (busy || !can.has(id)) return;
			selecting = true;
			if (!picked.ids.has(id)) onpick(picks.toggle(picked, id));
		}
	});

	// Is the key meant for a field, a menu or a dialog, and not for the list?
	function elsewhere(event) {
		const at = event.target;
		if (!(at instanceof Element)) return true;
		// An open menu or form has the keys even while the focus is still on its chip.
		return !!at.closest('input:not([type=checkbox]), textarea, select, [contenteditable]:not([contenteditable=false])')
			|| !!document.querySelector('dialog[open], .ui .pop');
	}
	function focused() {
		const card = document.activeElement?.closest?.('[data-pick]');
		return card && root?.contains(card) ? card.dataset.pick : null;
	}
	// A menu takes the focus a frame after it opens. Esc before that, with the
	// focus still on its chip, closes the menu and leaves the selection alone.
	function guard(event) {
		if (event.key !== 'Escape') return;
		const chip = document.activeElement?.closest?.('.chip.menu[aria-expanded="true"]');
		if (!chip || !chip.closest('.ui')) return;
		event.preventDefault();
		event.stopImmediatePropagation();
		chip.click();
	}
	function keys(event) {
		if (event.defaultPrevented || event.altKey || busy || !ids.length || elsewhere(event)) return;
		if (event.ctrlKey || event.metaKey) {
			if (event.key.toLowerCase() !== 'a') return;
			event.preventDefault();
			selecting = true;
			return onpick(picks.all(picked, ids));
		}
		const id = focused();
		if (event.key === 'x' || event.key === 'X') {
			if (!id || !can.has(id)) return;
			event.preventDefault();
			selecting = true;
			pick(id, event.shiftKey);
		} else if (event.key === 'Delete' && ondelete && (sum.count || id)) {
			event.preventDefault();
			ondelete(sum.count ? null : id);
		} else if (event.key === 'Escape' && (selecting || sum.count)) {
			// The bar clears on Esc too, but not from a checkbox, where the focus is after a click.
			clear();
		}
	}
</script>

<svelte:window onkeydown={keys} onkeydowncapture={guard} />

{#snippet extra()}
	{@render tools?.()}
	{#if compact.current && ids.length}
		{@const on = selecting || sum.count > 0}
		<button class="btn sm" disabled={busy} onclick={() => (on ? clear() : (selecting = true))}>{on ? 'Done' : 'Select'}</button>
	{/if}
{/snippet}

<section class="selectlist" class:picking={sum.count > 0} aria-label={label} bind:this={root}>
	{#if plain}
		<div class="list-head plain"><span class="what">{@render what?.()}</span>{@render extra()}</div>
	{:else}
		<SelectionHead
			summary={sum} rows={ids.length} {noun} {more} matching={picked.matching} {busy}
			onall={() => onpick(picks.toggleAll(picked, ids))} {onmore} tools={extra}
		>
			{@render what?.()}
		</SelectionHead>
		{#if sum.hidden && !picked.matching}
			<div class="notice" role="status">
				{sum.hidden.toLocaleString('en')} of the {sum.count.toLocaleString('en')} selected {noun} {sum.hidden === 1 ? 'is' : 'are'} not shown here. {sum.hidden === 1 ? 'It stays' : 'They stay'} selected.
			</div>
		{/if}
	{/if}
	{@render children?.()}
	<BulkBar count={sum.count} label={`Actions for the selected ${noun}`} {actions} {busy} onclear={clear} />
</section>

<style>
	.selectlist { background: var(--panel); border: 1px solid var(--edge); border-radius: var(--radius); min-width: 0; }
	.list-head.plain { padding-left: 16px; }
	.selectlist :global(.list-head .what) { flex: 1 1 0; line-height: 1.35; }
	.selectlist :global(.list-head .btn) { flex: none; }
	.selectlist :global(.bulkbar) { border-radius: 0 0 calc(var(--radius) - 1px) calc(var(--radius) - 1px); }
	/* The bar's actions are at the bottom right, where the toasts are: toasts sit above it. */
	:global(body:has(.selectlist .bulkbar) .ui.toasts) { bottom: 66px; }
	@media (max-width: 820px) {
		:global(body:has(.selectlist .bulkbar) .ui.toasts) { bottom: 74px; }
		.selectlist :global(.bulkbar) { border-radius: var(--radius-card); }
		/* The bar floats over the foot of the list: leave it room. */
		.selectlist.picking { padding-bottom: 76px; }
	}
	@media (max-width: 640px) {
		.selectlist :global(.list-head) { min-height: 52px; }
	}
</style>
