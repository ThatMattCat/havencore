<script>
	// One event in the list. A link, so that the open event is in the address.
	import VerdictBadge from '$lib/ui/VerdictBadge.svelte';
	import { media } from '$lib/cameras/api.js';
	import { levelOf, stateWord, when } from '$lib/cameras/format.js';
	import { tagWords } from '$lib/cameras/zones.js';
	import { worker } from '$lib/cameras/worker.svelte.js';

	let { event, href, open = false } = $props();
	const verdict = $derived(event.verdict);
	const tags = $derived(tagWords(event.zones));
</script>

<a class="event" data-event={event.id} {href} aria-current={open ? 'true' : undefined} data-sveltekit-noscroll>
	<img src={media.thumb(event.id)} alt="" loading="lazy" />
	<span class="title">{when(event.started_at, event)}</span>
	<span class="meta">{worker.nameOf(event.camera)}</span>
	<span class="meta">
		{(event.duration_ms / 1000).toFixed(0)} s · {stateWord(event.state)}
		{#if event.names?.length} · {event.names.join(', ')}{/if}
		{#if event.available === false} · share unavailable{/if}
	</span>
	<span class="meta">
		{Object.keys(event.clear_labels ?? event.labels ?? {}).join(', ') || 'no confirmed objects'}{tags ? ` · ${tags}` : ''}
	</span>
	{#if verdict}
		<span class="meta said" title={verdict.reason ?? verdict.error ?? ''}>
			<VerdictBadge level={levelOf(verdict)} />
			{#if verdict.pictures}<span title={verdict.seen ?? ''}>· pictures checked</span>{/if}
			{#if verdict.level && verdict.level !== 'none'}{verdict.reason}{/if}
			{#if event.feedback}· you said {event.feedback.right === false ? 'wrong' : event.feedback.right ? 'right' : 'noted'}{/if}
		</span>
	{/if}
</a>

<style>
	.event { display: grid; align-content: start; gap: 4px; text-align: left; border: 1px solid transparent; border-radius: 12px; padding: 8px; color: inherit; }
	.event:hover { background: var(--hover); }
	.event[aria-current] { border-color: var(--selected-edge); background: var(--selected); }
	img { width: 100%; aspect-ratio: 32 / 9; object-fit: cover; border-radius: 9px; background: #000; }
	.title { font-weight: 600; font-size: 14px; color: var(--heading); font-variant-numeric: tabular-nums; }
	.said :global(.verdict) { margin-right: 4px; }
</style>
