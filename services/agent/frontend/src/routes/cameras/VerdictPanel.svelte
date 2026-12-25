<script>
	// "Is this a concern": the level, the reason, what the pictures showed,
	// and the owner's answer to "Was this right?".
	import VerdictBadge from '$lib/ui/VerdictBadge.svelte';
	import { LEVELS, levelOf, when } from '$lib/cameras/format.js';
	import { answer, judge, opened } from '$lib/cameras/event.svelte.js';
	import { worker } from '$lib/cameras/worker.svelte.js';

	let { event } = $props();
	const verdict = $derived(event.verdict);
</script>

{#if verdict}
	<div class="verdict-box">
		<VerdictBadge level={levelOf(verdict)} />
		<span class="reason">{verdict.reason ?? `No verdict: ${verdict.error ?? 'not judged'}.`}</span>
		{#if verdict.stands === 'picture'}<span class="tag" title="The chat model looked at one wide frame and one close crop">Pictures checked</span>{/if}
		<span class="meta">
			{verdict.by?.startsWith('rule') ? 'Decided by a rule' : 'Judged by the chat model'} · {when(verdict.at, event)}
		</span>
		{#if verdict.picture}
			<span class="looked">
				{#if verdict.stands === 'picture'}
					In the pictures: {verdict.picture.seen}
					{#if verdict.text.level !== verdict.level} From the facts alone it was {LEVELS[verdict.text.level].toLowerCase()}: {verdict.text.reason}{/if}
				{:else}
					Pictures were not used: {verdict.picture.error}.
				{/if}
			</span>
		{/if}
		<button class="btn sm" disabled={opened.busy === 'judge'} onclick={() => judge(event.id)}>Judge again</button>
		<span class="asked">
			Was this right?
			<button class="btn sm" aria-pressed={event.feedback?.right === true} onclick={() => answer(event.id, true)}>Yes</button>
			<button class="btn sm" aria-pressed={event.feedback?.right === false} onclick={() => answer(event.id, false)}>No</button>
			<input class="field" type="text" maxlength="300" placeholder="Optional note" aria-label="Note on this verdict" bind:value={opened.said} />
			{#if event.feedback}<span class="meta">Saved {when(event.feedback.at, event)}</span>{/if}
		</span>
	</div>
{:else if worker.health?.verdict?.enabled && event.analysis}
	<p class="meta none">No verdict yet. <button class="btn sm" disabled={opened.busy === 'judge'} onclick={() => judge(event.id)}>Judge this event</button></p>
{/if}

<style>
	.verdict-box { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 10px; margin-bottom: 12px; padding: 12px; border-radius: var(--radius-card); background: var(--surface); border: 1px solid var(--edge); }
	.reason { font-size: 14px; color: var(--heading); }
	.looked { flex-basis: 100%; font-size: 13px; line-height: 1.5; color: var(--secondary); }
	.asked { flex-basis: 100%; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 13px; color: var(--secondary); }
	.asked input { flex: 1; min-width: 160px; max-width: 420px; }
	.none { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 12px; }
</style>
