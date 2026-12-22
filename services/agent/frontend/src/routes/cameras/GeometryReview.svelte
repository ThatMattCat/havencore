<script>
	let { original, proposed, preview, replay } = $props();
	const types = {zones:'Zone', masks:'Exclusion', lines:'Line'};
	const title = point => point.join(', ');
	const describe = row => (row.points ?? row.polygon).map(title).join(' → ');
	const changes = $derived(Object.keys(types).flatMap(key => {
		const ids = new Set([...original[key],...proposed[key]].map(row => row.id));
		return Array.from(ids, id => ({
			name:types[key] + ' · ' + id,
			before:original[key].find(row => row.id === id),
			after:proposed[key].find(row => row.id === id)
		})).filter(row => !row.before || !row.after || describe(row.before) !== describe(row.after));
	}));
</script>

{#if changes.length}
	<h3>Shape changes</h3>
	{#each changes as change}
		<div>
			<strong>{change.name} · {change.before ? change.after ? 'changed' : 'removed' : 'added'}</strong>
			{#if change.before}<p>Current · {describe(change.before)}</p>{/if}
			{#if change.after}<p>Proposed · {describe(change.after)}</p>{/if}
		</div>
	{/each}
{/if}
{#if preview.mask_changed}
	<p class="warning">This will discard queued work and block old images, thumbnails and clips for this camera.
		{#if preview.may_uncover}An exclusion moved or was removed. Previously hidden pixels may become visible to analysis.{/if}
	</p>
{/if}
<h3>Walk replay</h3>
<p>Simulated person · {replay.axis === 'x' ? replay.reverse ? 'right to left' : 'left to right' : replay.reverse ? 'bottom to top' : 'top to bottom'}
	at {replay.axis === 'x' ? 'Y' : 'X'} = {replay.offset} · 4 s pause halfway</p>
<div class="outcomes">
	{#each ['before','after'] as side}
		{@const result = preview.replay[side]}
		<div>
			<strong>{side === 'before' ? 'Current' : 'Proposed'}</strong>
			{#if result}
				<p>{result.masked} of {result.samples} samples excluded · {result.outside} outside the calibrated area</p>
				{#if result.facts.length}
					<ol>
						{#each result.facts as fact}
							<li>{fact.at_ms/1000} s · {fact.kind} · {fact.zone ?? fact.line}
								{#if fact.direction} · {fact.direction.replaceAll('_',' ')}{/if}
								{#if fact.duration_ms != null} · {fact.duration_ms/1000} s {fact.kind === 'stop' ? 'stationary' : 'inside'}{/if}
							</li>
						{/each}
					</ol>
				{:else}<p>No confirmed events.</p>{/if}
			{:else}<p>Camera inactive.</p>{/if}
		</div>
	{/each}
</div>

<style>
	h3 { font-size: 1.03rem; font-weight: 620; }
	p, li { color: var(--secondary); }
	.warning { color: var(--amber); padding: .8rem; border: 1px solid; border-radius: 10px; }
	.outcomes { display: grid; gap: 1rem; grid-template-columns: repeat(auto-fit,minmax(min(100%,16rem),1fr)); }
	ol { padding-left: 1.4rem; margin-top: .5rem; }
</style>
