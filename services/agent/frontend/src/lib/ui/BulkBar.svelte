<script>
	// The actions for a selection. It appears when at least one item is
	// selected, docked at the foot of its list (fixed above the bottom of the
	// screen on a phone). At most three actions, the destructive one last.
	// An action that cannot apply to part of the selection runs on the rest
	// and reports what it skipped.
	import { X } from '$lib/icons';

	let {
		count,
		label = 'Actions for the selection',
		actions = [], // [{ label, icon, danger, disabled, run }]
		busy = false,
		onclear,
		children
	} = $props();

	const ordered = $derived([...actions.filter((action) => !action.danger), ...actions.filter((action) => action.danger)].slice(0, 3));

	function keydown(event) {
		if (event.key !== 'Escape' || !count || document.querySelector('dialog[open]')) return;
		if (event.target.closest?.('input, textarea, select, [role=menu]')) return;
		onclear?.();
	}
</script>

<svelte:window onkeydown={keydown} />

{#if count}
	<div class="ui bulkbar" role="region" aria-label={label}>
		<span class="count" role="status">{count.toLocaleString('en')} selected</span>
		<button class="btn sm quiet icon" aria-label="Clear selection" disabled={busy} onclick={() => onclear?.()}><X aria-hidden="true" /></button>
		<span class="actions">
			{@render children?.()}
			{#each ordered as action}
				<button class="btn sm" class:danger={action.danger} disabled={busy || action.disabled} onclick={action.run}>
					{#if action.icon}<action.icon aria-hidden="true" />{/if}<span>{action.label}</span>
				</button>
			{/each}
		</span>
	</div>
{/if}
