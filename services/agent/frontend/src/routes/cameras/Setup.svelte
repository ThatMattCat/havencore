<script>
	import { onMount, tick } from 'svelte';
	import { Cctv, Settings2, AudioLines, RefreshCw } from '$lib/icons';
	import Rules from './Rules.svelte';
	import Geometry from './Geometry.svelte';
	import GeometryReview from './GeometryReview.svelte';

	let { showCameras } = $props();
	let rules = $state(false);
	let unavailable = $state(false);
	let catalog = $state(null);
	let selected = $state('');
	let row = $derived(catalog?.cameras.find(c => c.id === selected));
	let draft = $state(null);
	let profile = $derived(catalog?.profiles.find(p => p.id === draft?.profile));
	let name = $state('');
	let mode = $state('edit');
	let restore = $state(null);
	let preview = $state(null);
	let replay = $state(null);
	let busy = $state('');
	let error = $state('');
	let note = $state('');
	let tests = $state({});
	let active;
	let reviewHeading = $state();
	let alert = $state();
	const mib = 1048576;
	const title = value => value.replaceAll('_',' ');
	const amounts = value => (value / mib).toLocaleString(undefined, {maximumFractionDigits:2}) + ' MiB';
	const show = (key, value) => {
		if (value == null) return '—';
		if (typeof value === 'boolean') return value ? 'On' : 'Off';
		if (Array.isArray(value)) return value.map(title).join(', ') || 'None';
		return key === 'max_bytes' ? amounts(value) : title(String(value));
	};
	const roles = ['sub','main'];
	const sources = {
		fixture:'Local video file', rtsp:'Private RTSP stream', legacy:'Mirrored face service bursts',
		ha:'Home Assistant sensors · No video', microphone:'Microphone input · No video'
	};
	const continues = 'Face capture, displays and existing routines continue. Those routines can still send alerts.';
	const worker = item => !item.effective ? 'unconfigured' : !item.effective.enabled ? 'paused'
		: item.health?.status ?? 'enabled · status unavailable';
	const labels = {
		enabled:'Shadow processing', profile:'Profile', inputs:'HA inputs', reverse_streams:'Swap stream roles',
		listen:'Sound analysis', sounds:'Sound classes', max_bytes:'Disk allowance',
		detect_fps:'Samples per second', pre_roll_s:'Pre-roll (s)', post_roll_s:'Post-roll (s)',
		ring_mib:'Buffer (MiB)', min_score:'Minimum object score', spatial:'Spatial analysis'
	};

	function clear() {
		active?.abort();
		rules = unavailable = false;
		catalog = draft = preview = restore = replay = null;
		name = selected = error = note = busy = '';
		tests = {};
	}

	function hide() {
		clear();
		note = 'Setup cleared. Refresh to check the current revision.';
	}
	onMount(() => {
		if (document.hidden) hide();
		else refresh();
		return clear;
	});

	function select(id) {
		selected = id;
		if (!id) rules = false;
		const camera = catalog.cameras.find(c => c.id === id);
		draft = camera && $state.snapshot(camera.draft);
		replay = {axis:'x',offset:.5,reverse:false};
		name = 'revision_' + (catalog.revision + 1);
		mode = 'edit';
		restore = catalog.history[1]?.revision ?? null;
		preview = null;
		tests = {};
		error = note = '';
	}

	async function send(action, parts = {}) {
		if (busy || document.hidden) return;
		active = new AbortController();
		const {signal} = active;
		busy = action;
		unavailable = false;
		if (action === 'test') delete tests[parts.role];
		const write = action === 'publish' || action === 'pause';
		const current = selected;
		error = note = '';
		try {
			const response = await fetch('/api/camera-setup', {
				signal, cache:'no-store', credentials:'omit', redirect:'error',
				method: action === 'load' ? 'GET' : 'POST',
				headers: {'X-HavenCore-Dashboard':'camera-setup', 'Content-Type':'application/json'},
				body: action === 'load' ? undefined : JSON.stringify({
					schema_version:1, expected:catalog.revision, camera:current, action, ...parts
				})
			});
			if ([401,403].includes(response.status)) throw new Error('denied');
			const result = await response.json();
			if (signal.aborted) return;
			if (response.status === 422 || response.status === 413) {
				preview = null;
				error = response.status === 413 ? 'Draft too large. Simplify the shapes and preview again.' : 'Check your settings. ' + result.detail;
				await tick();
				alert?.focus();
				return;
			}
			if (!response.ok || result.schema_version !== 1) {
				throw new Error(String(response.status));
			}
			if (action === 'load') {
				catalog = result;
				select(result.cameras.some(c => c.id === current) ? current : result.cameras[0]?.id);
			} else if (action === 'test') {
				if (result.role !== parts.role || ![result.width, result.height].every(n => Number.isInteger(n) && n > 0)) throw new Error();
				const input = parts.draft.reverse_streams ? (parts.role === 'main' ? 'sub' : 'main') : parts.role;
				tests[parts.role] = parts.role + ' role · ' + sources[row.adapter] + ' (' + input + ' input) · ' +
					result.width + ' × ' + result.height;
			} else if (action === 'preview') {
				preview = result;
				await tick();
				reviewHeading?.focus();
			} else {
				preview = catalog = draft = null;
				busy = '';
				await refresh();
				if (!catalog) return;
				if (catalog.revision !== result.revision || row?.id !== current ||
					(action === 'pause' && row.effective?.enabled !== false)) {
					error = 'Could not verify the change. Refresh before trying again.';
				} else {
					note = action === 'pause' ? 'Paused shadow processing for ' + current + ' at revision ' + result.revision + '. ' + continues
						: 'Saved ' + current + ' at revision ' + result.revision + '.';
				}
			}
		} catch (failure) {
			if (signal.aborted) return;
			clear();
			if (action === 'load' && failure.message === '503') {
				unavailable = true;
				return;
			}
			error = failure.message === '409' ? 'Settings changed. Refresh and review the latest revision.'
				: failure.message === 'denied' ? 'Camera setup access denied. Check dashboard access and refresh.'
				: write ? 'Could not verify the change. Refresh before trying again.'
				: 'Setup unavailable. Check the local camera service and its setup credential.';
		} finally {
			if (!signal.aborted) busy = '';
		}
	}

	function refresh() { return send('load'); }
	function changes() {
		return mode === 'restore' ? {name, restore} : draft.geometry ? {name, draft, replay} : {name, draft};
	}
	function map(id, label) {
		draft.ha_inputs = draft.ha_inputs.filter(i => i.id !== id && (!roles.includes(label) || i.label !== label));
		if (label) draft.ha_inputs.push({id,label});
	}
	function origin(key, values) {
		return values.origins?.[key] ? ' · ' + values.origins[key] : '';
	}
</script>

<svelte:window onpagehide={hide} />
<svelte:document onvisibilitychange={() => document.hidden && hide()} />

<section class="setup" aria-label="Camera setup">
	<div class="bar">
		<div>
			<h2>Camera setup</h2>
			<p>Setup controls shadow processing only. Physical camera settings and pilot controls are separate.</p>
		</div>
		<button disabled={!!busy} onclick={refresh}><RefreshCw size={16} /> Refresh</button>
	</div>
	{#if busy}<p role="status">Working…</p>{/if}
	{#if note}<p class="notice" role="status">{note}</p>{/if}
	{#if error}<p class="error" role="alert" tabindex="-1" bind:this={alert}>{error}</p>{/if}
	{#if unavailable || (catalog && !row)}
		<div class="bar">
			<div>
				<strong>{unavailable ? 'Shadow setup unavailable' : 'No eligible local sources'}</strong>
				<p>Home Assistant cameras work without a shadow worker. Open All cameras for stills and locations.</p>
				<p>For analysis, check the optional camera service, setup access and approved sources.</p>
			</div>
			<button onclick={showCameras}>Show all cameras</button>
		</div>
	{/if}
	{#if catalog}
		<div class="bar">
			<label>Camera
				<select disabled={!!busy || !row} value={selected} onchange={e => select(e.currentTarget.value)}>
					{#each catalog.cameras as item}
						<option value={item.id}>{item.id} · {worker(item)}</option>
					{/each}
				</select>
			</label>
			<button disabled={!!busy || !row} aria-pressed={rules} onclick={() => rules = !rules}>
				{rules ? 'Back to setup' : 'Rules and recipients'}
			</button>
		</div>
		{#if row}
			<div class="bar">
				<div>
					<strong>Shadow worker · {worker(row)} · Revision {catalog.revision}</strong>
					<p>{sources[row.adapter] ?? 'Source unavailable'} · {catalog.backend} · Disk {catalog.storage}</p>
					<p>{row.effective?.enabled ? 'Pause stops this worker and clears its buffers. ' : ''}{continues}</p>
				</div>
				{#if row.effective?.enabled}
					<button class="pause" disabled={!!busy} onclick={() => send('pause')}>Pause shadow processing</button>
				{/if}
			</div>
		{/if}
		{#if row && rules}
			{#key row}<Rules camera={row.id} geometry={row.draft.geometry} />{/key}
		{:else if row && draft && profile}
			<details>
				<summary>Home Assistant discovery · {catalog.devices?.length ?? 'offline'} </summary>
				<p>Grouped by device. Only approved bindings appear in the editor. Camera entities report availability only.</p>
				{#each catalog.devices ?? [] as group, i}
					<h3>Device {i+1}</h3>
					{#each group as entity}
						<p>{entity.entity} · {entity.status}{entity.input ? ' · ' + entity.camera + ' / ' + entity.input : ''}</p>
					{/each}
				{:else}
					<p>{catalog.devices ? 'No camera devices found.' : 'Discovery unavailable. Local sources are still listed.'}</p>
				{/each}
			</details>
			<form onsubmit={e => {e.preventDefault(); send('preview', changes());}}
				oninput={() => preview = null} onchange={() => preview = null}>
				<fieldset disabled={!!busy}>
					<div class="grid">
						<label>Operation
							<select bind:value={mode}>
								<option value="edit">{row.effective?.enabled ? 'Edit setup' : row.effective ? 'Resume with reviewed settings' : 'Add local source'}</option>
								{#if row.effective && catalog.history.length > 1}<option value="restore">Compare and restore</option>{/if}
							</select>
						</label>
						<label>New revision name
							<input required pattern={"[a-z][a-z0-9_]{0,47}"} maxlength="48" bind:value={name} />
							<small>Start with a lowercase letter. Use letters, numbers and underscores.</small>
						</label>
					</div>
					{#if mode === 'restore'}
						<label>Previous revision
							<select bind:value={restore}>
								{#each catalog.history.slice(1) as prior}
									<option value={prior.revision}>{prior.revision} · {prior.name}</option>
								{/each}
							</select>
						</label>
						<p>Restore setup fields for {selected} only. Zones, exclusions, lines and other cameras stay as they are.</p>
					{:else}
						<section>
							<h3><Cctv size={19} /> Sources</h3>
							<p>{sources[row.adapter] ?? 'Source unavailable'} · {row.masks} {row.masks === 1 ? 'exclusion' : 'exclusions'}</p>
							{#if row.adapter === 'fixture' || row.adapter === 'rtsp'}
								{@const rtsp = row.adapter === 'rtsp'}
								{#if row.main}
									<label class="check"><input type="checkbox" bind:checked={draft.reverse_streams} onchange={() => tests = {}} />Swap sub and main {rtsp ? 'streams' : 'files'}</label>
									<p>Use two views of the same scene. Check alignment and blind spots separately.</p>
								{/if}
								<p>{rtsp ? 'A test briefly opens the selected RTSP stream, even while paused.' : 'Tests read the first local sample even when paused.'} One sample cannot confirm continuous coverage or alignment.</p>
								<div class="actions">
									{#each row.main ? roles : ['sub'] as role}
										<button type="button" onclick={() => send('test', {role, draft})}>Test {role} {rtsp ? 'stream' : 'file'}</button>
										{#if tests[role]}<p role="status">{tests[role]}</p>{/if}
									{/each}
								</div>
							{:else if row.adapter === 'legacy'}
								<p>Passive burst copy. No continuous video or main stream.</p>
							{/if}
							{#if row.inputs.length}
								<h4>Home Assistant inputs</h4>
								<p>Main and sub report availability only. These labels never select the video source.</p>
							{/if}
							<div class="grid">
								{#each row.inputs as input}
									{@const state = row.health?.ha.inputs.find(i => i.id === input.id)}
									<label>{input.id} · {state?.status ?? 'unverified'}
										<select value={draft.ha_inputs.find(i => i.id === input.id)?.label ?? ''} onchange={e => map(input.id, e.currentTarget.value)}>
											<option value="">Off</option>
											{#each roles.includes(input.label) ? roles : [input.label] as role}
												<option value={role}>{title(role)}</option>
											{/each}
										</select>
									</label>
								{/each}
							</div>
						</section>

						{#if draft.geometry}
							{#key row}
								<Geometry geometry={draft.geometry} host={row.host_masks} projected={row.projected}
									bind:replay onedit={next => { draft.geometry = next; preview = null; }} />
							{/key}
						{/if}

						<section>
							<h3><Settings2 size={19} /> Profile</h3>
							<div class="grid">
								<label>Starting profile
									<select bind:value={draft.profile}>
										{#each catalog.profiles as preset}<option value={preset.id}>{title(preset.id)}</option>{/each}
									</select>
								</label>
								{#if row.video}
									<label>Save as reusable profile (optional)
										<input pattern={"[a-z][a-z0-9_]{0,47}"} maxlength="48" placeholder="e.g. evening_entry" value={draft.save_profile ?? ''} oninput={e => draft.save_profile = e.currentTarget.value || null} />
										<small>Copies capture and score settings only.</small>
									</label>
								{/if}
							</div>
							{#if row.video}
								<p>Empty fields inherit the profile or default. Set pre-roll to zero without a main stream.</p>
								<div class="grid">
									{#each [['detect_fps',1,row.max_fps],['pre_roll_s',0,row.main ? 60 : 0],['post_roll_s',0,60],['ring_mib',1,256],['min_score',0,1]] as [key,min,max]}
										{@const score = key === 'min_score'}
										{@const inherited = score ? profile.min_score ?? 0.5 : profile.capture[key]}
										<label>{labels[key]} · {min}–{max}
											<input type="number" {min} {max} step={score ? 'any' : 1} placeholder={'Inherit ' + inherited}
												value={score ? draft.min_score : draft.capture[key]}
												oninput={e => {
													const value = e.currentTarget.value;
													if (score) draft.min_score = value === '' ? null : Number(value);
													else if (value === '') delete draft.capture[key];
													else draft.capture[key] = Number(value);
												}} />
											<small>{row.effective ? 'Current ' + row.effective[key] + origin(key,row.effective) : 'New camera'} · Inherit {inherited}</small>
										</label>
									{/each}
								</div>
							{:else}<p>Sensor only. Video settings are inactive.</p>{/if}
						</section>

						<section>
							<h3><AudioLines size={19} /> Sound analysis</h3>
							{#if row.microphone && row.sounds.length}
								<p>Local classification only. Microphone {row.health?.audio.status ?? 'inactive'} {row.health?.audio.flag ?? ''}</p>
								<label class="check"><input type="checkbox" bind:checked={draft.listen} />Enable microphone analysis</label>
								<div class="actions">
									{#each row.sounds as sound}
										<label class="check"><input type="checkbox" value={sound} bind:group={draft.sounds} />{title(sound)}</label>
									{/each}
								</div>
							{:else}<p>No approved microphone and sound classes for this camera.</p>{/if}
						</section>

						<section>
							<h3>Storage limits</h3>
							<p>Recording stays off. Host limit {amounts(catalog.limits.media_bytes)} · Free space reserve {amounts(catalog.limits.reserve_bytes)}.</p>
							<div class="grid">
								<label>Camera allowance (MiB)
									<input required type="number" min={1/mib} max={Math.min(1048576,catalog.limits.media_bytes/mib)} step="any" value={draft.max_bytes/mib}
										oninput={e => draft.max_bytes = Math.round(e.currentTarget.valueAsNumber*mib)} />
								</label>
								{#each Object.keys(draft.retention) as kind}
									<label>{title(kind)} · seconds
										<input required type="number" min="1" max="31536000" bind:value={draft.retention[kind]} />
									</label>
								{/each}
							</div>
							<p>Each retention period can be 1 to 31,536,000 seconds.</p>
						</section>
					{/if}
					<button class="primary" type="submit">{mode === 'restore' ? 'Compare revision' : 'Preview changes'}</button>
				</fieldset>
			</form>
			{#if preview}
				<section class="review">
					<h3 tabindex="-1" bind:this={reviewHeading}>Review {selected} · {name}</h3>
					<p>Revision {catalog.revision} → {mode === 'restore' ? 'restore from ' + restore : 'proposed settings'}. {preview.keep_readers ? 'Readers keep running.' : preview.after.enabled ? 'This camera’s shadow worker will start a new session.' : 'Only this shadow worker will pause. Existing face capture and routines can still send alerts.'}</p>
					{#if row.adapter === 'rtsp' && preview.after.enabled && !preview.keep_readers}
						<p>Publishing opens the private RTSP preview. Positive pre-roll also opens the main stream for buffering in memory.</p>
					{/if}
					{#if preview.replay && mode === 'edit'}
						<GeometryReview original={row.draft.geometry} proposed={draft.geometry} {preview} {replay} />
					{/if}
					<div class="compare"><strong>Setting</strong><strong>Current</strong><strong>Proposed</strong></div>
					{#each Object.keys(preview.after).filter(k => k !== 'origins') as key}
						{@const before = show(key,preview.before[key]) + origin(key,preview.before)}
						{@const after = show(key,preview.after[key]) + origin(key,preview.after)}
						<div class="compare" class:changed={before !== after}>
							<span>{labels[key] ?? title(key)}{before !== after ? ' · changed' : ''}</span><span>{before}</span><span>{after}</span>
						</div>
					{/each}
					<h3>Sample activity</h3>
					<p>Fixed detector scores, sensor events and sound onsets that pass these choices. No media is captured.</p>
					<p>Current · {preview.previous_examples.join(', ') || 'None'}</p>
					<p>Proposed · {preview.examples.join(', ') || 'None'}</p>
					<p>Host totals · {preview.fps}/{catalog.limits.max_total_fps} samples/s · {preview.ring_mib}/{catalog.limits.max_total_ring_mib} MiB buffer</p>
					{#if preview.usage}<p>{amounts(preview.usage.held_bytes)} held · {preview.usage.shortened_files} shorter deadlines · {amounts(preview.usage.newly_due_bytes)} due sooner</p>{/if}
					{#if preview.blocked}<p class="error">{preview.blocked}</p>
					{:else}
						<button class="primary" disabled={!!busy} onclick={() => send('publish',{...changes(),review:preview.review})}>
							{mode === 'restore' ? 'Confirm restore' : !row.effective?.enabled ? 'Confirm and start' : 'Confirm and save'}
						</button>
					{/if}
				</section>
			{/if}
		{/if}
	{/if}
</section>

<style>
	.setup { display: grid; gap: 1rem; font-size: .94rem; line-height: 1.5; overflow-wrap: anywhere; }
	h2 { font-size: 1.16rem; }
	h3 { font-weight: 620; font-size: 1.03rem; display: flex; align-items: center; gap: .55rem; }
	section, details, fieldset, form, label, .grid > *, .bar > * { min-width: 0; }
	section section, details, .bar { padding: clamp(.88rem,2vw,1.35rem); border-radius: var(--radius); background: var(--panel); border: 1px solid var(--edge); }
	.bar, .actions { display: flex; gap: .8rem; flex-wrap: wrap; align-items: center; }
	.bar { justify-content: space-between; }
	.bar label { flex: 1 1 16rem; max-width: 24rem; }
	.actions { gap: .5rem; }
	section section, fieldset, label { display: grid; gap: .85rem; }
	fieldset { border: 0; gap: 1rem; }
	.grid { display: grid; gap: 1rem; grid-template-columns: repeat(auto-fit,minmax(min(100%,14rem),1fr)); align-items: start; }
	.grid:empty { display: none; }
	p, small { color: var(--secondary); }
	small { font-size: .86rem; }
	summary { cursor: pointer; padding: .65rem 0; color: var(--accent); font-weight: 600; }
	details h3 { margin-top: .75rem; }
	label { gap: .38rem; font-weight: 520; }
	button, input, select, .check { background: var(--surface); border: 1px solid var(--strong-edge); border-radius: 10px; padding: .65rem .85rem; min-height: 44px; }
	select, input { width: 100%; }
	button, .check { display: inline-flex; align-items: center; justify-content: center; gap: .55rem; font-weight: 600; }
	input[type=checkbox] { width: 1.15rem; height: 1.15rem; min-height: 0; flex: none; }
	.check { cursor: pointer; justify-self: start; }
	button:enabled:hover, .check:hover { border-color: var(--accent); }
	button:disabled { opacity: .62; }
	.primary { background: var(--accent); color: var(--canvas); }
	.pause { color: var(--amber); }
	.error, .notice { padding: .85rem; border-radius: 10px; color: var(--danger); background: var(--surface); }
	.notice { color: var(--mint); }
	.review { border-color: var(--accent); }
	.compare { display: grid; grid-template-columns: 1.2fr 1fr 1fr; gap: .55rem; padding: .55rem 0; border-bottom: 1px solid var(--edge); color: var(--secondary); }
	.changed { color: var(--accent); font-weight: 560; }
	@media (prefers-color-scheme: light) {
		.setup { color-scheme: light; background: #f3f5fa; padding: .85rem; border-radius: var(--radius);
			--surface: #f7f8fc; --heading: #161c2d; --panel: white; --edge: #cbd2e0; --accent: #5035a5; --canvas: white;
			--strong-edge: #848b9b; --secondary: #424965; --muted: #555d78; --mint: #126548; --danger: #982638; --amber: #793d09; color: var(--heading); }
	}
</style>
