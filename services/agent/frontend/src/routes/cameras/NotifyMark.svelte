<script>
	// Beside an event's verdict: whether it notified, or would have, and why
	// not. Read from the agent, which decides notifications. Nothing is shown
	// for an event from before notifications were built, or while the agent
	// cannot be asked.
	import { Bell, BellOff } from '$lib/icons';
	import { markOf } from '$lib/cameras/notify.js';
	import { decisionOf } from '$lib/cameras/notify.svelte.js';

	let { event } = $props();

	let found = $state.raw(null);
	// Asked again when the event's level changes: a correction can change the decision.
	const key = $derived(`${event.id} ${event.verdict?.level ?? ''} ${event.verdict?.at ?? ''}`);
	$effect(() => {
		const id = key.split(' ')[0];
		let current = true;
		found = null;
		decisionOf(id).then((answer) => { if (current) found = answer; });
		return () => { current = false; };
	});
	const mode = $derived(found?.phone?.mode ?? found?.speaker?.mode);
	const mark = $derived(found ? markOf(found, mode) : null);
</script>

{#if mark}
	<p class="told" data-notified={mark.sent}>
		{#if mark.sent}<Bell size={16} aria-hidden="true" />{:else}<BellOff size={16} aria-hidden="true" />{/if}
		<span>{mark.text}. <a href="/cameras/settings#notifications">{mode === 'live' ? 'Notifications are on' : 'Notifications are off'}</a></span>
	</p>
{/if}

<style>
	.told { display: flex; align-items: flex-start; gap: 8px; margin: -4px 18px 12px; font-size: 12.5px; line-height: 1.5; color: var(--muted); }
	/* A link inside a sentence is told from the text by more than its colour. */
	.told a { color: var(--accent); text-decoration: underline; text-underline-offset: 2px; }
	.told :global(svg) { flex: none; margin-top: 1px; }
	.told[data-notified=true] { color: var(--secondary); }
	.told[data-notified=true] :global(svg) { color: var(--accent); }
</style>
