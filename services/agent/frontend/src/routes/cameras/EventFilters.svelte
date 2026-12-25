<script>
	// Which events the list shows: one camera, one verdict, and whether those
	// with nothing moving are in it. The page keeps the choices in the address.
	import { LEVEL_WORDS } from '$lib/ui/words.js';
	import { LEVEL_VALUES } from '$lib/cameras/address.js';
	import { worker } from '$lib/cameras/worker.svelte.js';

	let {
		filters, // { cam, level, quiet }
		rows, // { matching, empty, shown }
		onchange // (change) => void
	} = $props();
</script>

{#if worker.cameras.length > 1 || filters.cam}
	<select class="field" aria-label="Camera" value={filters.cam} onchange={(e) => onchange({ cam: e.currentTarget.value })}>
		<option value="">All cameras</option>
		{#each worker.cameras as cam (cam.id)}<option value={cam.id}>{cam.name}</option>{/each}
		{#if filters.cam && worker.loaded && !worker.cameras.some((cam) => cam.id === filters.cam)}<option value={filters.cam}>{filters.cam}</option>{/if}
	</select>
{/if}
<select class="field" aria-label="Verdict" value={filters.level} onchange={(e) => onchange({ level: e.currentTarget.value })}>
	<option value="">Any verdict</option>
	{#each LEVEL_VALUES as level (level)}<option value={level}>{LEVEL_WORDS[level]}</option>{/each}
</select>
<span class="grow"></span>
<label class="check">
	<input type="checkbox" checked={!filters.quiet} onchange={(e) => onchange({ quiet: !e.currentTarget.checked })} /> Hide events with nothing moving
</label>
{#if rows.empty}
	<span class="meta">{rows.empty} of {rows.matching.length} {filters.quiet ? 'have nothing moving' : 'hidden'}</span>
{/if}
