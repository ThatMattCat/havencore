<script>
	// The details of a bulk action that left something undone: why, which
	// items, and what happens next. A result toast opens it with "Show
	// details". `result` comes from actions.js result(); `describe` names one
	// item by its id.
	import Modal from '$lib/components/Modal.svelte';

	let { result, describe, limit = 10, onclose } = $props();
</script>

<Modal label={result.headline} {onclose}>
	<section class="ui sheet wide">
		<h2>{result.headline}</h2>
		{#each result.failed as group}
			<div class="group">
				<h3>{group.reason} · {group.ids.length.toLocaleString('en')}</h3>
				<ul>
					{#each group.ids.slice(0, limit) as id}<li>{describe(id)}</li>{/each}
					{#if group.ids.length > limit}<li>and {(group.ids.length - limit).toLocaleString('en')} more</li>{/if}
				</ul>
			</div>
		{/each}
		{#each result.notes as note}<p>{note}</p>{/each}
		<div class="buttons"><button class="btn" onclick={() => onclose()}>Close</button></div>
	</section>
</Modal>

<style>
	.group { margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--edge); }
	h3 { font-size: 13.5px; font-weight: 600; color: var(--amber); }
	ul { list-style: none; margin-top: 6px; display: grid; gap: 4px; font-size: 13px; line-height: 1.45; color: var(--secondary); font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
</style>
