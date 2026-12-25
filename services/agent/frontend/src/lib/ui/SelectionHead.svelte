<script>
	// The heading of a selectable list: the checkbox for everything loaded, what
	// the list holds, and the notice that offers "all that match".
	// `summary` comes from $lib/bulk/selection.js summary().
	import Pick from './Pick.svelte';

	let {
		summary, // { count, shown, hidden, header }
		rows, // how many rows can be selected right now
		noun = 'rows',
		more = null, // rows the filters match, when that is more than the rows loaded
		matching = null, // selection.matching, while every matching row is selected
		busy = false,
		onall,
		onmore,
		children, // what the list holds: "<strong>1,302 events</strong> · 8 worth a look"
		tools // controls at the right of the heading
	} = $props();

	const n = (value) => value.toLocaleString('en');
</script>

<div class="list-head">
	<Pick
		checked={summary.header === 'all'} indeterminate={summary.header === 'some'} disabled={busy || !rows}
		label={`Select all ${n(rows)} loaded ${noun}`} onchange={onall}
	/>
	<span class="what">{@render children?.()}</span>
	{@render tools?.()}
</div>
{#if matching}
	<div class="notice" role="status">
		{matching.truncated
			? `The first ${n(summary.count)} of ${n(matching.total)} matching ${noun} are selected. Narrow the filters to reach the rest.`
			: `All ${n(summary.count)} ${noun} that match are selected.`}
	</div>
{:else if summary.header === 'all' && more !== null && more > rows}
	<div class="notice" role="status">
		All {n(rows)} loaded {noun} are selected.
		<button class="btn quiet sm" disabled={busy} onclick={onmore}>Select all {n(more)} that match</button>
	</div>
{/if}
