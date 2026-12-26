<script>
	// The dashboard's one toast region. Mounted once, in the root layout.
	import { CircleAlert, CircleCheck, LoaderCircle, X } from '$lib/icons';
	import { dismiss, hold, release, toasts, undoLast } from './toasts.svelte.js';

	const icons = { ok: CircleCheck, bad: CircleAlert, busy: LoaderCircle };

	// A toast that stays (a failure until it is dismissed, a job until it ends)
	// lies over the corner of the page. While one shows, the page gains the
	// stack's height at its end (--toast-room, used by the shell and by panes
	// that scroll on their own), so a control under it can be scrolled clear.
	let height = $state(0);
	const staying = $derived(toasts.some((item) => item.kind !== 'ok'));
	$effect(() => {
		document.documentElement.style.setProperty('--toast-room', staying && height ? `${height + 12}px` : '0px');
	});

	async function undo(item) {
		const run = item.undo;
		dismiss(item.id);
		await run();
	}

	// Ctrl Z answers the newest Undo, unless a field or a dialog has the keys.
	function keydown(event) {
		if (!(event.ctrlKey || event.metaKey) || event.shiftKey || event.altKey || event.key.toLowerCase() !== 'z') return;
		if (event.target.closest?.('input, textarea, select, [contenteditable]') || document.querySelector('dialog[open]')) return;
		if (toasts.some((item) => item.undo)) {
			event.preventDefault();
			undoLast();
		}
	}
</script>

<svelte:window onkeydown={keydown} />

<div class="ui toasts" aria-live="polite" bind:clientHeight={height}>
	{#each toasts as item (item.id)}
		{@const Icon = icons[item.kind]}
		<!-- svelte-ignore a11y_no_static_element_interactions -->
		<div
			class="toast {item.kind}" role="status"
			onmouseenter={() => hold(item.id)} onmouseleave={() => release(item.id)}
			onfocusin={() => hold(item.id)} onfocusout={() => release(item.id)}
		>
			<Icon aria-hidden="true" />
			<span class="msg">{item.message}</span>
			<span class="buttons">
				{#if item.undo}<button class="btn quiet sm" onclick={() => undo(item)}>Undo</button>{/if}
				{#if item.action}<button class="btn quiet sm" onclick={item.action.run}>{item.action.label}</button>{/if}
				{#if item.stop}<button class="btn quiet sm" onclick={item.stop}>Stop</button>{/if}
				<button class="btn quiet sm icon" aria-label="Dismiss" onclick={() => dismiss(item.id)}><X aria-hidden="true" /></button>
			</span>
			{#if item.total}
				<div class="meter" role="progressbar" aria-label="Done" aria-valuemin="0" aria-valuemax={item.total} aria-valuenow={item.done ?? 0}>
					<i style:width={`${Math.min(100, ((item.done ?? 0) / item.total) * 100)}%`}></i>
				</div>
			{/if}
		</div>
	{/each}
</div>
