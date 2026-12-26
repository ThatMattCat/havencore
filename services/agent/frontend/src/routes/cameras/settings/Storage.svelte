<script>
	// Where recordings are kept: the network share and its fill, what waits
	// on this computer, and what was deleted and can still be brought back.
	import { HardDrive, Server } from '$lib/icons';
	import Meter from '$lib/ui/Meter.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import { clockOfIso, fill, storageOf } from '$lib/cameras/live.js';
	import { worker } from '$lib/cameras/worker.svelte.js';
	import RecentlyDeleted from './RecentlyDeleted.svelte';

	const archive = $derived(worker.health?.archive);
	const store = $derived(storageOf(archive));
	const moved = $derived(clockOfIso(archive?.last_archived_at));
</script>

<section class="panel" id="storage" aria-labelledby="storage-heading">
	<div class="panel-head">
		<h2 id="storage-heading"><HardDrive aria-hidden="true" />Storage</h2>
		<span class="grow"></span>
		{#if store.pill && worker.loaded}<StatusPill tone={store.pill.tone}>{store.pill.text}</StatusPill>{/if}
	</div>
	{#if worker.loaded}
		{#if store.away}
			<p class="meta away"><span class="warn">The share is unavailable.</span> New events stay on this computer until it is back. Events already on the share cannot be opened or deleted meanwhile. {store.away}</p>
		{/if}
		<ul class="rowlist">
			{#if store.share}
				<li class="rowline">
					<span class="sym"><Server aria-hidden="true" /></span>
					<span class="what"><strong>Recordings share</strong>
						<small>{store.share.text}</small>
						<span class="bar"><Meter label="Recordings share used" value={store.share.used} max={store.share.max} text={fill(store.share.used, store.share.max)} /></span>
						<small>
							{#if store.moving}{store.moving}{:else if moved}Last moved an event there: {moved}.{:else}No event was moved there since the worker started.{/if}
							{#if archive.available && archive.share_free_gb != null} {fill(archive.share_free_gb)} free on its disk.{/if}
						</small>
					</span>
				</li>
			{/if}
			<li class="rowline">
				<span class="sym"><HardDrive aria-hidden="true" /></span>
				<span class="what"><strong>{store.share ? 'Local buffer' : 'This computer'}</strong>
					<small>{store.local.text}</small>
					<span class="bar"><Meter label={store.share ? 'Local buffer used' : 'This computer used'} value={store.local.used} max={store.local.max} text={fill(store.local.used, store.local.max)} /></span>
					{#if !store.share}<small>Events are kept on this computer. No network share is set up.</small>{/if}
				</span>
			</li>
			<RecentlyDeleted />
		</ul>
		{#if archive?.last_error}<p class="meta problem">Last problem: {archive.last_error}</p>{/if}
	{:else if !worker.issue}
		<div role="status" aria-busy="true" aria-label="Loading storage" class="wait"><Skeleton width="50%" /><Skeleton width="70%" /><Skeleton width="45%" /><Skeleton width="60%" /></div>
	{/if}
</section>

<style>
	.away { max-width: 86ch; line-height: 1.5; margin-bottom: 4px; }
	.bar { display: block; width: min(420px, 100%); margin: 6px 0 4px; }
	.problem { margin-top: 10px; }
	/* As tall as the rows it stands for: the share, the local buffer and Recently deleted. */
	.wait { display: grid; align-content: space-evenly; gap: 12px; min-height: 241px; }
	@media (max-width: 640px) { .wait { min-height: 313px; } }
</style>
