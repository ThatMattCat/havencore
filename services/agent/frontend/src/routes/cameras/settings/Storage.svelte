<script>
	// Where recordings are kept: the network share and what waits on this computer.
	import { HardDrive } from '$lib/icons';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import { worker } from '$lib/cameras/worker.svelte.js';

	const archive = $derived(worker.health?.archive);
	const gb = (value) => `${value ?? 0} GB`;
</script>

<section class="panel" id="storage" aria-labelledby="storage-heading">
	<div class="panel-head">
		<h2 id="storage-heading"><HardDrive aria-hidden="true" />Storage</h2>
		<span class="grow"></span>
		{#if archive?.enabled}
			<StatusPill tone={archive.available ? 'ok' : 'warn'}>{archive.available ? 'Share connected' : 'Share unavailable'}</StatusPill>
		{/if}
	</div>
	{#if archive?.enabled}
		<dl>
			<div><dt>On the share</dt><dd>{archive.share_events} events · {gb(archive.share_gb)}{archive.share_max_gb ? ` of ${gb(archive.share_max_gb)}` : ''}</dd></div>
			<div><dt>Waiting on this computer</dt><dd>{archive.waiting} events · {gb(archive.local_gb)}{archive.local_max_gb ? ` of ${gb(archive.local_max_gb)}` : ''}</dd></div>
		</dl>
		{#if !archive.available}
			<p class="meta"><span class="warn">The share is unavailable.</span> New events stay on this computer until it is back. Events already on the share cannot be opened or deleted meanwhile.</p>
		{/if}
		{#if archive.last_error}<p class="meta">Last problem: {archive.last_error}</p>{/if}
	{:else if worker.loaded}
		<p class="meta">Events are kept on this computer. No network share is set up.</p>
	{:else if !worker.issue}
		<p class="meta" role="status">Loading…</p>
	{/if}
</section>

<style>
	dl { display: grid; gap: 0; }
	dl div { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 4px 16px; padding: 9px 0; border-bottom: 1px solid var(--edge); font-size: 13px; }
	dt { color: var(--text); }
	dd { color: var(--secondary); font-variant-numeric: tabular-nums; }
	.meta { margin-top: 10px; }
</style>
