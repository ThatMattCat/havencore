<script>
	import { onMount } from 'svelte';
	import { Cctv, Image, MapPin, RefreshCw, Search } from '$lib/icons';
	import { cameraOverview, cameraStill, clearCameraZone, setCameraPreview, setCameraZone } from '$lib/api';

	const labels = {
		available: 'Available', unavailable: 'Unavailable', disabled: 'Disabled in HA',
		off: 'Off in HA', missing: 'Missing from HA', unverified: 'Unverified'
	};
	let data = $state(null);
	let search = $state('');
	let loading = $state(false);
	let issue = $state('');
	let busy = $state('');
	let edit = $state('');
	let zone = $state('');
	let label = $state('');
	let saved = $state('');
	let view = $state('');
	let image = $state('');
	let failed = $state(false);
	let active, sample;
	const cameras = $derived(data?.cameras ?? []);
	const filtered = $derived(cameras.filter(c => [c.name, c.camera_entity, c.zone, c.zone_label]
		.some(s => s?.toLowerCase().includes(search.trim().toLowerCase()))));
	const ready = $derived(cameras.filter(c => c.status === 'available').length);

	function closeStill() {
		sample?.abort();
		if (image) URL.revokeObjectURL(image);
		view = image = '';
		failed = false;
	}

	function clear() {
		active?.abort();
		closeStill();
		data = null;
		loading = false;
		search = edit = zone = label = busy = issue = saved = '';
	}

	onMount(() => {
		if (!document.hidden) refresh();
		return clear;
	});

	async function refresh() {
		clear();
		active = new AbortController();
		const {signal} = active;
		loading = true;
		try {
			const result = await cameraOverview(signal);
			if (!signal.aborted) data = result;
		} catch {
			if (!signal.aborted) issue = 'Could not load cameras. Check dashboard access and refresh.';
		} finally {
			if (!signal.aborted) loading = false;
		}
	}

	async function show(cam) {
		closeStill();
		sample = new AbortController();
		const {signal} = sample;
		view = cam.camera_entity;
		try {
			const blob = await cameraStill(view, signal);
			if (!signal.aborted) image = URL.createObjectURL(blob);
		} catch {
			if (!signal.aborted) failed = true;
		}
	}

	function locationChanged(cam) {
		return zone.trim() !== (cam.zone ?? '') || (zone.trim() && label.trim() !== (cam.zone_label ?? ''));
	}

	function configure(cam) {
		edit = edit === cam.camera_entity ? '' : cam.camera_entity;
		zone = cam.zone ?? '';
		label = cam.zone_label ?? '';
		saved = '';
	}

	async function save(cam, location = false) {
		closeStill();
		const {signal} = active;
		const id = cam.camera_entity;
		busy = id;
		saved = '';
		try {
			if (location) {
				const value = zone.trim();
				const result = value
					? await setCameraZone(id, {zone: value, zone_label: label.trim() || null})
					: await clearCameraZone(id);
				if (signal.aborted) return;
				if (result.camera_entity !== id) throw new Error();
				cam.zone = result.zone ?? null;
				cam.zone_label = result.zone_label ?? null;
				data.zones = [...new Set(cameras.map(c => c.zone).filter(Boolean))].sort();
				edit = '';
				saved = id;
			} else {
				const enabled = !cam.preview_enabled;
				const result = await setCameraPreview(id, enabled, cam.source_revision, signal);
				if (signal.aborted) return;
				if (result.camera_entity !== id || result.preview_enabled !== enabled) throw new Error();
				cam.preview_enabled = enabled;
				cam.preview_changed = false;
			}
		} catch {
			if (!signal.aborted) {
				clear();
				issue = 'Could not verify the change. Refresh cameras to check what was saved.';
			}
		} finally {
			if (!signal.aborted) busy = '';
		}
	}
</script>

<svelte:window onpagehide={clear} />
<svelte:document onvisibilitychange={() => document.hidden && clear()} />

<section aria-label="Home Assistant cameras">
	<div class="tools">
		{#if data}
			<h2>{data.states_available ? ready + ' of ' + cameras.length + ' available' : 'Availability unknown'}</h2>
			<label class="search">
				<Search size={17} />
				<input type="search" aria-label="Find a camera" placeholder="Search" bind:value={search}
					oninput={() => { closeStill(); edit = ''; }} disabled={!!busy} />
			</label>
		{/if}
		<button onclick={refresh} disabled={loading || !!busy}><RefreshCw size={16} /> Refresh cameras</button>
	</div>
	{#if loading}
		<p role="status">Looking for cameras in Home Assistant…</p>
	{:else if issue}
		<p class="warning" role="alert">{issue}</p>
	{:else if !data}
		<p>Refresh cameras to see the current list.</p>
	{:else}
		{#if !data.states_available}
			<p class="warning" role="alert">Home Assistant states unavailable. Check the connection and refresh. Availability cannot be verified.</p>
		{:else if !data.registry_available}
			<p class="warning" role="status">Home Assistant registry unavailable. Cameras without a current state may be missing.</p>
		{/if}
		{#if !data.settings_available}
			<p class="warning" role="alert">Camera settings unavailable. Check the agent database and refresh.</p>
		{/if}
		{#if cameras.length}
			<p>Anyone with dashboard access can request a still once enabled. Stills may be unmasked. Recording, analysis and alerts stay unchanged.</p>
		{:else if data.states_available}
			<p>No cameras found. Check that Home Assistant exposes camera entities, then refresh.</p>
		{/if}
		<datalist id="known-zones">
			{#each data.zones as z}<option value={z}></option>{/each}
		</datalist>
		{#each filtered as cam (cam.camera_entity)}
			{@const id = cam.camera_entity}
			{@const available = cam.status === 'available'}
			<article aria-label={id}>
				<div class="row">
					<div class="identity">
						<span class="icon"><Cctv size={21} /></span>
						<div>
							<div class="title">
								<h3>{cam.name}</h3>
								<span class="status" class:available>{labels[cam.status]}</span>
							</div>
							<p class="entity">{id}</p>
							{#if cam.sensor_entity}<p class="entity">Person sensor · {cam.sensor_entity}</p>{/if}
						</div>
					</div>
					<div class="actions">
						<button class="location" aria-expanded={edit === id} onclick={() => configure(cam)}
							disabled={!data.settings_available || !!busy}>
							<MapPin size={16} /> {cam.zone_label || cam.zone || 'Set location'}
						</button>
						{#if cam.preview_enabled && available && !cam.preview_changed}
							<button class="primary" onclick={() => show(cam)} disabled={!!busy || (view === id && !image && !failed)}>
								<Image size={16} /> {view === id ? 'New still' : 'Show still'}
							</button>
						{/if}
						<button onclick={() => save(cam)} disabled={!!busy || !data.settings_available || (!cam.preview_enabled && !available)}>
							{cam.preview_enabled ? 'Disable stills' : 'Enable stills'}
						</button>
					</div>
				</div>
				{#if busy === id}<p role="status">Saving…</p>{:else if saved === id}<p role="status">Location {cam.zone ? 'saved' : 'cleared'}.</p>{/if}
				{#if cam.preview_changed && available}
					<p class="warning">Camera identity could not be verified. Check the source before disabling and re-enabling stills.</p>
				{/if}
				{#if edit === id}
					<form onsubmit={event => { event.preventDefault(); save(cam, true); }}>
						<p>Locations affect existing routines. Clear the zone and save to remove this assignment.</p>
						<div class="fields">
							<label>Zone ID<input list="known-zones" placeholder="porch" maxlength="64" bind:value={zone} disabled={!!busy} /></label>
							<label>Display label (optional)<input maxlength="128" bind:value={label} disabled={!!busy || !zone.trim()} /></label>
							<button class="primary" disabled={!!busy || !locationChanged(cam)}>Save location</button>
							<button type="button" onclick={() => edit = ''} disabled={!!busy}>Cancel</button>
						</div>
					</form>
				{/if}
				{#if view === id}
					<div class="preview">
						{#if failed}
							<p class="warning" role="alert">Still unavailable. Check this camera in Home Assistant and refresh cameras.</p>
						{:else if image}
							<img src={image} alt="Requested still from {cam.name}" onerror={() => failed = true} />
						{:else}
							<p role="status">Requesting one still…</p>
						{/if}
						<button onclick={closeStill}>Close still</button>
					</div>
				{/if}
			</article>
		{:else}
			{#if cameras.length}<p>No cameras match your search.</p>{/if}
		{/each}
	{/if}
</section>

<style>
	section, article, label, form, .preview { display: grid; gap: .8rem; min-width: 0; }
	section { font-size: .94rem; line-height: 1.5; }
	h2 { font-size: 1.12rem; margin-right: auto; }
	h3 { font-size: 1.02rem; font-weight: 610; }
	p { color: var(--secondary); }
	.warning { color: var(--amber); }
	article { padding: clamp(.85rem, 2vw, 1.25rem); background: var(--panel); border: 1px solid var(--edge); border-radius: var(--radius); }
	.tools, .row, .identity, .actions, .title, .fields { display: flex; flex-wrap: wrap; align-items: center; gap: .65rem; }
	.row { justify-content: space-between; gap: 1rem; }
	.identity { flex: 1 1 15rem; flex-wrap: nowrap; gap: .9rem; }
	.identity > *, .identity, .actions, .tools > * { min-width: 0; }
	.icon { display: grid; place-items: center; flex: none; width: 42px; height: 42px; border-radius: 13px; color: var(--accent); background: var(--selected); }
	.status { border-radius: 1rem; padding: .12rem .56rem; font-size: .82rem; background: var(--surface); color: var(--secondary); }
	.available { color: var(--mint); background: #57dcb012; }
	.entity { color: var(--muted); font-size: .85rem; margin-top: .14rem; }
	button, input, .search { border: 1px solid var(--strong-edge); background: var(--surface); min-height: 44px; border-radius: 10px; padding: .56rem .82rem; max-width: 100%; }
	button, .search { display: inline-flex; align-items: center; justify-content: center; gap: .48rem; font-weight: 560; }
	button:disabled { opacity: .55; }
	button:enabled:hover, .search:focus-within { border-color: var(--accent); }
	.primary { color: var(--canvas); background: var(--accent); }
	.location { color: var(--accent); background: transparent; border-color: transparent; }
	.search { color: var(--muted); padding-block: 0; }
	.search input { background: transparent; border: 0; min-height: 42px; padding: 0; color: var(--text); width: 14rem; }
	section :is(.fields, .search) input { font-size: 1rem; }
	.fields { align-items: end; }
	.fields label { gap: .35rem; flex: 1 1 13rem; }
	form, .preview { border-top: 1px solid var(--edge); padding-top: .9rem; }
	img { width: 100%; max-height: 65vh; object-fit: contain; border-radius: 10px; }
	.preview button { justify-self: center; }
	@media(max-width: 620px) {
		.search, .search input, .tools button, .actions, .fields button { width: 100%; }
		.actions > button { flex: 1 1 auto; }
		.icon { display: none; }
	}
</style>
