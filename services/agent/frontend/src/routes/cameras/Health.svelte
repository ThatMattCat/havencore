<script>
	import { onMount } from 'svelte';
	import { Activity, Cctv, Cpu, RefreshCw, ScanFace } from '$lib/icons';
	import { request, day, time, label } from '../activity/visits';

	const states = {
		running: 'Receiving frames', waiting: 'Waiting for video', stalled: 'Stream stalled',
		idle: 'Between bursts', sensor_only: 'Sensors only', ended: 'Stream ended',
		paused: 'Camera worker paused', stopped: 'Service stopped', missing: 'No report available', stale: 'Report expired'
	};
	const causes = {
		worker_lost: 'Coral worker disconnected', worker_unavailable: 'Coral worker unavailable',
		initialization_failed: 'Detector failed to start', initialization_timeout: 'Detector startup timed out',
		model_error: 'Detector model error', runtime_mismatch: 'Incompatible detector runtime',
		invalid_reply: 'Invalid detector response', timeout: 'Detector timed out',
		cancelled: 'Scan cancelled', cpu_unavailable: 'CPU detector unavailable'
	};
	const reasons = {
		not_detected: 'No face detected', ambiguous: 'Conflicting evidence', partial: 'Face cut off',
		too_small: 'Face too small', pose: 'Face turned away', lighting: 'Poor exposure',
		blur: 'Blurred image', low_contrast: 'Low contrast', low_quality: 'Below quality threshold',
		below_review: 'Below review threshold', other: 'Other check failed'
	};
	const backends = {cpu:'CPU', coral_usb:'USB Coral', sensor_only:'Video detection unavailable', closed:'Detector stopped'};
	const unavailable = 'Unavailable';
	const stamp = value => value ? day(value) + ' · ' + time(value) : unavailable;
	const measure = (value, unit = '') => Number.isSafeInteger(value) && value >= 0 ? value.toLocaleString() + unit : unavailable;
	let cameras = $state([]);
	let camera = $state('');
	let report = $state(null);
	let busy = $state(false);
	let message = $state('');
	let expired = $state(false);
	let active;
	let timer;

	function reset() {
		active?.abort();
		clearTimeout(timer);
		report = null;
		busy = expired = false;
		message = '';
	}

	function pause() {
		reset();
		camera = '';
		cameras = [];
		message = 'Health hidden. Refresh to check again.';
	}

	async function load(selected) {
		reset();
		active = new AbortController();
		const {signal} = active;
		busy = true;
		try {
			if (!selected) {
				const catalog = await request('/access', signal);
				if (signal.aborted) return;
				cameras = catalog.visit_cameras;
				selected = cameras.includes(camera) ? camera : cameras[0];
			}
			camera = selected || '';
			if (!camera) {
				message = 'No cameras available for health checks.';
				return;
			}
			const data = await request('/health?camera=' + encodeURIComponent(camera), signal);
			if (signal.aborted) return;
			if (data.camera !== camera || !Object.hasOwn(states, data.status)) throw new Error();
			const at = Date.parse(data.observed_at), end = Date.parse(data.expires_at);
			const now = Date.now();
			if (data.status === 'missing' || data.status === 'stale') message = states[data.status];
			else if (!(at <= now && now < end && end - at <= 5000)) message = states.stale;
			else {
				report = data;
				timer = setTimeout(() => expired = true, end - now);
			}
		} catch (error) {
			if (signal.aborted) return;
			if ([401,403].includes(error.status)) {
				cameras = [];
				camera = '';
				message = 'Camera health access denied. Check dashboard access and refresh.';
			} else message = 'Camera health unavailable. Check the service connection and refresh.';
		} finally {
			if (!signal.aborted) busy = false;
		}
	}

	onMount(() => {
		if (document.hidden) pause();
		else load();
		return reset;
	});
</script>

<svelte:document onvisibilitychange={() => { if (document.hidden) pause(); }} />
<svelte:window onpagehide={pause} />

{#snippet metric(name, value)}
	<div><dt>{name}</dt><dd>{value}</dd></div>
{/snippet}

<div class="bar">
	{#if cameras.length}
		<label>Camera
			<select value={camera} onchange={event => load(event.currentTarget.value)}>
				{#each cameras as id}<option value={id}>{id}</option>{/each}
			</select>
		</label>
	{/if}
	<button disabled={busy} onclick={() => load()}><RefreshCw size={16}/> Refresh health</button>
</div>
{#if camera.length > 24}<p class="camera-id">{camera}</p>{/if}
<div role="status">
	{#if busy}<p>Checking camera health…</p>
	{:else if message}<p class="warning">{message}</p>
	{:else if report}
		<h2><Activity size={21}/>{expired ? 'Last report · ' : ''}{states[report.status]}</h2>
		<p>{stamp(report.observed_at)} · {expired ? 'Report expired. Refresh for current readings.' : 'Current report'}</p>
	{/if}
</div>
{#if report && !['paused','stopped'].includes(report.status)}
	{@const s = report.stream}
	{@const faces = report.recognition}
	{@const fallback = report.backend === 'cpu' && s?.preferred === 'coral_usb'}
	{#if report.status === 'stalled'}<p class="warning">Check the video source. Activity may be missing during this gap.</p>{/if}
	{#if report.status === 'idle'}<p>The camera sends short bursts. Gaps between bursts are expected.</p>{/if}
	{#if report.status !== 'sensor_only'}
		<p class:warning={fallback || report.backend === 'sensor_only'}>
			{fallback ? 'CPU fallback · Reduced rate' : backends[report.backend] ?? unavailable}
			{#if causes[report.reason]} · {causes[report.reason]}{/if}
		</p>
		<p>Last scan · {stamp(report.last_scan)}<br/>Last sample · {stamp(report.last_sample)}</p>
		{#if s?.gaps > 0}<p class="warning">Scan gaps since restart · {measure(s.gaps)}. Activity may be missing.</p>{/if}
	{/if}
	{#if report.sensor_offline > 0}<p class="warning">Sensors offline · {measure(report.sensor_offline)}</p>{/if}
	{#if report.started_at}<p>Worker started {stamp(report.started_at)}. Counts reset when it restarts.</p>{/if}
	<div class="grid">
		{#if report.status !== 'sensor_only'}
			<section>
				<h3><Cctv size={19}/> Stream quality</h3>
				<dl>
					{#if s}
						{@render metric('Input lag', measure(s.lag_ms, ' ms'))}
						{@render metric('Sampling limit', measure(s.target_fps, ' fps'))}
						{@render metric('Samples', measure(s.samples))}
						{@render metric('Repeated frames', measure(s.repeated))}
						{@render metric('Scan gaps', measure(s.gaps))}
					{:else}
						{@render metric('Stream metrics', unavailable)}
					{/if}
				</dl>
			</section>
			<section>
				<h3><Cpu size={19}/> Detector and load</h3>
				<dl>
					{#if s}
						{@render metric('Scans', measure(s.scans))}
						{@render metric('Mean scan time', measure(s.mean_scan_ms, ' ms'))}
						{@render metric('Queued frames', measure(s.pending))}
						{@render metric('Overwritten', measure(s.overwritten))}
						{@render metric('Rate limited', measure(s.rate_limited))}
						{@render metric('Timed out', measure(s.timeouts))}
					{:else}
						{@render metric('Load metrics', unavailable)}
					{/if}
				</dl>
			</section>
			<section>
				<h3><ScanFace size={19}/> Recognition</h3>
				{#if faces}
					<p>Results from mirrored face recognition bursts</p>
					<dl>
						{@render metric('Identified', measure(faces.identified))}
						{@render metric('Unmatched', measure(faces.unknown))}
						{@render metric('No usable face or ambiguous', measure(faces.no_face))}
						{@render metric('No frames', measure(faces.no_frames))}
						{@render metric('Failed', measure(faces.failed))}
					</dl>
					<h4>Rejection reasons</h4>
					{#if Object.keys(faces.rejections ?? {}).length}
						<dl>
							{#each Object.entries(faces.rejections) as [reason,count]}
								{@render metric(reasons[reason] ?? 'Other', measure(count))}
							{/each}
						</dl>
					{:else}<p>No reasons reported.</p>{/if}
				{:else}<p>Recognition metrics unavailable.</p>{/if}
			</section>
		{/if}
		<section>
			<h3><Activity size={19}/> Inputs and services</h3>
			{#if report.sensor_inputs != null || report.sensor_dropped != null || report.audio || report.storage || report.broker}
				<dl>
					{@render metric('Sensors offline', report.sensor_inputs == null ? unavailable : measure(report.sensor_offline) + ' / ' + measure(report.sensor_inputs))}
					{@render metric('Sensor reports dropped', measure(report.sensor_dropped))}
					{@render metric('Microphone', report.audio ? label(report.audio.status) + (report.audio.flag ? ' · ' + label(report.audio.flag) : '') : unavailable)}
					{@render metric('Audio reports dropped', measure(report.audio?.dropped))}
					{@render metric('Storage', report.storage === 'ok' ? 'OK' : report.storage ? label(report.storage) : unavailable)}
					{@render metric('Message broker', report.broker ? label(report.broker) : unavailable)}
				</dl>
			{:else}<p>Input and service metrics unavailable.</p>{/if}
		</section>
	</div>
{/if}

<style>
	.bar, label, button, h2, h3, dl div { display:flex; align-items:center; gap:.6rem; }
	.bar, label, dl div { flex-wrap:wrap; }
	label { min-width:0; max-width:100%; }
	button, select { min-height:44px; background:var(--surface); border:1px solid var(--strong-edge); border-radius:10px; padding:.5rem .8rem; max-width:100%; }
	button { color:var(--accent); font-weight:600; }
	button:hover { background:var(--hover); }
	button:disabled { color:var(--secondary); }
	.bar { margin-bottom:1.25rem; }
	.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,22rem),1fr)); gap:var(--gap); margin-top:1.2rem; }
	section { padding:clamp(.95rem,2vw,1.35rem); border:1px solid var(--edge); border-radius:var(--radius); background:var(--panel); }
	h2 { font-size:1.25rem; }
	h3 { color:var(--accent); font-size:1.05rem; }
	h4 { margin-top:1rem; font-size:.95rem; }
	p, dt, label { color:var(--secondary); font-size:.92rem; line-height:1.5; }
	p { margin-top:.4rem; }
	dl { margin-top:.5rem; }
	dl div { justify-content:space-between; padding:.43rem 0; gap:.2rem .8rem; }
	dl div + div { border-top:1px solid var(--edge); }
	dd { font-size:.95rem; font-weight:600; font-variant-numeric:tabular-nums; overflow-wrap:anywhere; }
	.camera-id { overflow-wrap:anywhere; margin-bottom:.8rem; }
	.warning { color:var(--amber); }
</style>
