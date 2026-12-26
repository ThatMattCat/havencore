<script>
	// A filter chip that opens a small form instead of a menu: dates, a
	// quality step, a page size. It looks and behaves like a menu chip of
	// FilterChips: under the chip on a wide page, a sheet from the bottom on a
	// phone; Esc closes it and returns to the chip.
	import { tick } from 'svelte';
	import { ChevronDown } from '$lib/icons';

	let {
		label,
		summary = '', // what is set, beside the label: "2", "24 Dec"
		icon: Icon = null,
		children
	} = $props();

	let open = $state(false);
	let end = $state(false); // open towards the left, near the right edge
	let root = $state();
	let chip = $state();

	async function toggle() {
		open = !open;
		if (!open) return;
		end = chip.getBoundingClientRect().left + 340 > window.innerWidth;
		await tick();
		root.querySelector('.pop :is(input, select, button)')?.focus();
	}
	function close(focus = true) {
		open = false;
		if (focus) chip?.focus();
	}
	function keys(event) {
		if (event.key !== 'Escape') return;
		event.preventDefault();
		event.stopPropagation();
		close();
	}
	function outside(event) {
		if (open && !root?.contains(event.target)) close(false);
	}
	// Esc closes the form also while the focus is on its chip or nowhere.
	function escape(event) {
		if (event.key !== 'Escape' || !open || event.defaultPrevented) return;
		event.preventDefault();
		close();
	}
</script>

<svelte:window onpointerdown={outside} onkeydown={escape} />

<div class="chip-menu" bind:this={root}>
	<button class="chip menu" aria-haspopup="dialog" aria-expanded={open} aria-pressed={!!summary} bind:this={chip} onclick={toggle}>
		{#if Icon}<Icon aria-hidden="true" />{/if}
		{label}{#if summary}<b>{summary}</b>{/if}
		<ChevronDown aria-hidden="true" />
	</button>
	{#if open}
		<!-- svelte-ignore a11y_no_static_element_interactions -->
		<div class="menu-shade" aria-hidden="true" onpointerdown={() => close(false)}></div>
		<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
		<div class="pop form" class:end role="group" aria-label={label} onkeydown={keys}>
			<div class="pop-head">{label}</div>
			<div class="fields">{@render children?.()}</div>
			<div class="foot"><button class="btn sm" onclick={() => close()}>Done</button></div>
		</div>
	{/if}
</div>

<style>
	.pop.form { width: min(92vw, 320px); min-width: 0; }
	.pop.end { left: auto; right: 0; }
	.fields { display: grid; gap: 12px; padding: 4px 9px 6px; }
	.fields :global(label) { display: grid; gap: 5px; font-size: 12.5px; font-weight: 550; color: var(--secondary); min-width: 0; }
	.fields :global(.field) { width: 100%; }
	.fields :global(input[type=date].field) { background: var(--canvas); border: 1px solid var(--edge); border-radius: var(--radius-control); padding: 7px 11px; min-height: 36px; font-size: 13px; color: var(--heading); color-scheme: dark; }
	.foot { display: flex; justify-content: flex-end; padding: 6px 9px 4px; }
	@media (max-width: 640px) {
		.pop.end { left: 8px; right: 8px; }
		.pop.form { width: auto; }
		.fields :global(input[type=date].field) { min-height: 44px; font-size: 16px; }
		.foot :global(.btn) { flex: 1; }
	}
</style>
