<script>
	import { onMount } from 'svelte';

	const API = '/api/camera-events';
	const PEOPLE = '/api/face/people';
	const NEW = 'new';
	const COLORS = { person: '#ff5d5d', vehicle: '#59aeff', animal: '#63d76b' };
	const STATES = {
		recording: 'Recording',
		recorded: 'Analysing Clear',
		analysed: 'Clear analysed',
		empty: 'Nothing moving, video not kept',
		fluent_only: 'Fluent only',
		analysis_failed: 'Analysis failed'
	};

	let health = $state(null);
	let events = $state([]);
	let issue = $state('');
	let selected = $state(null);
	let detail = $state(null);
	let liveTick = $state(Date.now());
	let showLive = $state(true);
	let showClear = $state(true);
	let showFluent = $state(false);
	let showPaths = $state(true);
	let showStatic = $state(false);
	let busy = $state(false);
	let hideEmpty = $state(true);
	let people = $state([]);
	let naming = $state(null); // { track, file }
	let choice = $state('');
	let newName = $state('');
	let nameBusy = $state(false);
	let note = $state(null); // { ok, text }
	let watching = null; // { id, seen, at } while a re-analysis is awaited
	let video = $state();
	let canvas = $state();
	let frame;

	async function get(path) {
		const res = await fetch(`${API}/${path}`);
		if (!res.ok) throw new Error(String(res.status));
		return res.json();
	}

	async function refresh() {
		try {
			const [state, list] = await Promise.all([get('health'), get('events?limit=100')]);
			health = state;
			events = Array.isArray(list) ? list : [];
			issue = '';
			const row = events.find((e) => e.id === selected);
			if (row && detail && row.state !== detail.state) open(selected);
			if (watching) {
				if (health.analysing === watching.id) watching.seen = true;
				else if (watching.seen || (!health.queued && Date.now() - watching.at > 15000)) {
					const id = watching.id;
					watching = null;
					if (selected === id) {
						await open(id);
						note = { ok: true, text: 'Re-analysis finished.' };
					}
				}
			}
		} catch {
			issue = 'Camera worker unavailable.';
		}
	}

	async function open(id) {
		if (id !== selected) naming = note = null;
		selected = id;
		try {
			detail = await get(`events/${id}`);
		} catch {
			detail = null;
		}
	}

	async function record() {
		busy = true;
		await fetch(`${API}/record?seconds=15`, { method: 'POST' }).catch(() => {});
		setTimeout(() => { busy = false; refresh(); }, 1500);
	}

	async function remove(id) {
		if (!confirm('Delete this event and its video?')) return;
		await fetch(`${API}/events/${id}`, { method: 'DELETE' }).catch(() => {});
		if (selected === id) selected = detail = null;
		refresh();
	}

	async function send(url, body) {
		const res = await fetch(url, {
			method: 'POST',
			...(body ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {})
		});
		const data = await res.json().catch(() => null);
		if (!res.ok) {
			const detail = data?.detail;
			throw new Error(
				typeof detail === 'string' ? detail
					: Array.isArray(detail) ? detail.map((d) => d.msg).join('; ')
					: `Request failed (${res.status})`
			);
		}
		return data;
	}

	async function reanalyse(id) {
		try {
			await send(`${API}/events/${id}/analyse`);
			watching = { id, seen: false, at: Date.now() };
			note = { ok: true, text: 'Re-analysis queued. This takes a minute or two.' };
		} catch (error) {
			note = { ok: false, text: `Could not queue re-analysis: ${error.message}` };
		}
	}

	async function startNaming(track, file) {
		naming = { track, file };
		choice = '';
		newName = '';
		note = null;
		try {
			const res = await fetch(PEOPLE);
			if (!res.ok) throw new Error(String(res.status));
			people = await res.json();
		} catch {
			people = [];
			note = { ok: false, text: 'Could not load the enrolled people. The face service may be unavailable.' };
		}
	}

	async function assign() {
		if (!naming || !detail) return;
		const event = detail.id;
		const face = `${API}/events/${event}/faces/${naming.file}/enrol`;
		let created = null;
		nameBusy = true;
		note = null;
		try {
			let person = choice;
			if (choice === NEW) {
				// Check the picture first so a rejected face creates nobody.
				await send(`${face}?check=true`);
				created = await send(PEOPLE, { name: newName.trim() });
				person = created.id;
			}
			const reply = await send(`${face}?person=${encodeURIComponent(person)}`);
			naming = null;
			watching = { id: event, seen: false, at: Date.now() };
			note = { ok: true, text: `Added this face to ${reply.name}'s gallery. Re-analysing the event so the name appears.` };
		} catch (error) {
			note = {
				ok: false,
				text: `Not added: ${error.message}${created ? ` (${created.name} was created with no pictures yet.)` : ''}`
			};
		} finally {
			nameBusy = false;
		}
	}

	// A finished Clear analysis with nothing moving, no face and no name.
	const isEmpty = (e) => e.state === 'empty' || (e.state === 'analysed' && !e.tracks && !e.faces && !e.names?.length);

	function when(iso) {
		return new Date(iso).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', second: '2-digit' });
	}

	const FACE_RESULTS = {
		unknown_person: 'not an enrolled person',
		ambiguous_subject: 'faces disagree, no name given',
		conflicting_views: 'faces match different people, no name given',
		single_weak_view: 'only one weak match, no name given',
		ambiguous_identity: 'two people equally likely',
		conflicting_views: 'faces match different people',
		not_detected: 'face lost on recheck',
		service_unavailable: 'face service unavailable'
	};

	function faceNote(track) {
		if (track.label !== 'person' || track.face_frames === undefined) return '';
		if (!track.face_frames) return ' · too small for a face';
		if (!track.faces?.length) return ` · no usable face in ${track.face_frames} frames`;
		const result = track.name ? '' : ` · ${FACE_RESULTS[track.face_result] ?? track.face_result?.replaceAll('_', ' ') ?? ''}`;
		return ` · best ${track.faces.length} of ${track.face_usable} usable faces from ${track.face_frames} frames${result}`;
	}

	function boxAt(points, t) {
		// Interpolate between the two analysed samples around the playhead.
		let before = null, after = null;
		for (const p of points) {
			if (p.t <= t) before = p;
			else { after = p; break; }
		}
		if (before && after && after.t - before.t <= 1000) {
			const k = (t - before.t) / (after.t - before.t);
			return before.box.map((v, i) => v + (after.box[i] - v) * k);
		}
		if (before && t - before.t <= 400) return before.box;
		return null;
	}

	function draw() {
		frame = requestAnimationFrame(draw);
		if (!canvas || !video || !detail) return;
		const w = video.clientWidth, h = video.clientHeight;
		if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
		const ctx = canvas.getContext('2d');
		ctx.clearRect(0, 0, w, h);
		const t = video.currentTime * 1000 + (detail.video?.offset_ms ?? 0);
		ctx.font = '600 13px system-ui';
		ctx.lineWidth = 2;
		const rect = (box, color, text, dashed) => {
			const [x, y, u, v] = box;
			ctx.strokeStyle = color;
			ctx.setLineDash(dashed ? [6, 4] : []);
			ctx.strokeRect(x * w, y * h, (u - x) * w, (v - y) * h);
			if (text) {
				const tw = ctx.measureText(text).width + 8;
				ctx.fillStyle = color;
				ctx.fillRect(x * w, Math.max(0, y * h - 18), tw, 18);
				ctx.fillStyle = '#10121c';
				ctx.fillText(text, x * w + 4, Math.max(13, y * h - 5));
			}
		};
		if (showClear) {
			for (const track of detail.analysis?.tracks ?? []) {
				if (track.static && !showStatic) continue;
				const color = COLORS[track.label] ?? '#fff';
				if (showPaths) {
					ctx.strokeStyle = color;
					ctx.setLineDash([]);
					ctx.globalAlpha = 0.7;
					ctx.beginPath();
					let started = false;
					for (const p of track.points) {
						if (p.t > t) break;
						const x = ((p.box[0] + p.box[2]) / 2) * w, y = p.box[3] * h;
						started ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
						started = true;
					}
					ctx.stroke();
					ctx.globalAlpha = 1;
				}
				const box = boxAt(track.points, t);
				if (box) rect(box, color, track.name ?? track.type ?? track.label);
			}
		}
		if (showFluent) {
			let best = null;
			for (const s of detail.fluent?.samples ?? []) {
				if (!best || Math.abs(s.t - t) < Math.abs(best.t - t)) best = s;
			}
			if (best && Math.abs(best.t - t) <= 300) {
				for (const b of best.boxes) rect(b.box, '#ffd24d', `fluent ${b.label}`, true);
			}
		}
	}

	onMount(() => {
		refresh();
		const poll = setInterval(refresh, 4000);
		const live = setInterval(() => { if (showLive && !document.hidden) liveTick = Date.now(); }, 1000);
		frame = requestAnimationFrame(draw);
		return () => { clearInterval(poll); clearInterval(live); cancelAnimationFrame(frame); };
	});

	const tracks = $derived((detail?.analysis?.tracks ?? []).filter((t) => showStatic || !t.static));
	const hidden = $derived(events.filter(isEmpty).length);
	const shown = $derived(hideEmpty ? events.filter((e) => !isEmpty(e) || e.id === selected) : events);
</script>

{#if issue}<p class="issue">{issue}</p>{/if}

<section class="card">
	<div class="row">
		<h2>Live — {health?.camera ?? 'camera'}</h2>
		<span class="pill" class:ok={health?.healthy}>{health?.healthy ? 'Feeds healthy' : 'Not connected'}</span>
		{#if health?.event}<span class="pill rec">Recording {health.event}</span>{/if}
		{#if health?.analysing}<span class="pill">Analysing {health.analysing}</span>{/if}
		<span class="grow"></span>
		<label><input type="checkbox" bind:checked={showLive} /> Live view</label>
		<button class="btn sm" disabled={busy} onclick={record}>Record 15 s now</button>
	</div>
	{#if showLive}
		<img class="live" src={`${API}/live.jpg?t=${liveTick}`} alt="Latest Fluent frame with detections" />
	{/if}
	{#if health}
		<p class="meta">
			Fluent {health.sub?.size?.join('×') ?? '—'} · Clear {health.main?.size?.join('×') ?? '—'} ·
			{health.main?.ring?.seconds ?? 0} s of Clear in memory ({health.main?.ring?.mib ?? 0} MiB) ·
			{health.counts?.events ?? 0} events since start · {health.counts?.restarts ?? 0} reconnects
			{#if health.archive?.enabled}
				<br />Share {health.archive.available ? 'connected' : 'unavailable, new events stay on the local disk'} ·
				{health.archive.share_events} events ({health.archive.share_gb} GB) on the share ·
				{health.archive.waiting} waiting locally ({health.archive.local_gb ?? 0} GB)
			{/if}
		</p>
	{/if}
</section>

{#if detail}
	<section class="card">
		<div class="row">
			<h2>{when(detail.started_at)}</h2>
			<span class="pill">{STATES[detail.state] ?? detail.state}</span>
			<span class="meta">{(detail.duration_ms / 1000).toFixed(0)} s</span>
			<span class="grow"></span>
			{#if detail.clear && detail.state !== 'empty'}<button class="btn sm" onclick={() => reanalyse(detail.id)}>Re-analyse</button>{/if}
			<button class="btn sm" onclick={() => remove(detail.id)}>Delete</button>
			<button class="btn sm" onclick={() => (selected = detail = null)}>Close</button>
		</div>
		{#if detail.has_video}
			<div class="stage">
				<!-- svelte-ignore a11y_media_has_caption -->
				<video bind:this={video} src={`${API}/events/${detail.id}/video.mp4`} controls playsinline preload="metadata"></video>
				<canvas bind:this={canvas}></canvas>
			</div>
			<div class="row toggles">
				<label><input type="checkbox" bind:checked={showClear} /> Clear boxes</label>
				<label><input type="checkbox" bind:checked={showPaths} /> Paths</label>
				<label><input type="checkbox" bind:checked={showFluent} /> Fluent boxes</label>
				<label><input type="checkbox" bind:checked={showStatic} /> Parked / still objects</label>
				<a href={`${API}/events/${detail.id}/clear/0.mp4`} download>Original Clear file</a>
			</div>
		{:else}
			<img class="live" src={`${API}/events/${detail.id}/thumb.jpg`} alt="Fluent frame at the trigger" />
			<p class="meta">
				{detail.state === 'recorded' ? 'Clear video is saved and being analysed. This is the Fluent frame at the trigger.' : detail.state === 'empty' ? `Clear analysis found nothing moving, so the video was not kept${detail.freed_bytes ? ` (${(detail.freed_bytes / 2 ** 20).toFixed(0)} MiB freed)` : ''}. This is the Fluent frame at the trigger.` : detail.recording_error ?? detail.analysis_error ?? 'No Clear video for this event.'}
			</p>
		{/if}
		{#if tracks.length}
			<ul class="tracks">
				{#each tracks as track (track.id)}
					<li>
						{#each track.faces ?? (track.face ? [{ file: track.id }] : []) as face (face.file)}
							<span class="face">
								<img
									src={`${API}/events/${detail.id}/faces/${face.file}.jpg`}
									alt="Face picked from this track"
									title={face.score ? `Score ${face.score} · ${face.width} px wide · sharpness ${face.sharpness} · frontal ${face.frontal}${face.reason ? ` · ${face.reason.replaceAll('_', ' ')}` : ''}` : ''}
								/>
								<button class="btn sm" aria-pressed={naming?.file === face.file} onclick={() => startNaming(track.id, face.file)}>Who is this?</button>
							</span>
						{/each}
						<span class="dot" style:background={COLORS[track.label]}></span>
						<strong>{track.name ?? track.type ?? track.label}</strong>
						<span class="meta">
							{((track.points.at(-1).t - track.points[0].t) / 1000).toFixed(1)} s in view{track.static ? ' · still' : ''}{track.confidence ? ` · match ${track.confidence}` : ''}{faceNote(track)}
						</span>
						<button class="btn sm" onclick={() => { if (video) video.currentTime = Math.max(0, (track.points[0].t - (detail.video?.offset_ms ?? 0)) / 1000); }}>Jump</button>
						{#if naming?.track === track.id}
							<div class="who">
								<img src={`${API}/events/${detail.id}/faces/${naming.file}.jpg`} alt="Face being named" />
								<label>
									Who is this?
									<select bind:value={choice} disabled={nameBusy}>
										<option value="" disabled>Choose a person</option>
										{#each people as person (person.id)}
											<option value={person.id}>{person.name}</option>
										{/each}
										<option value={NEW}>New person…</option>
									</select>
								</label>
								{#if choice === NEW}
									<input type="text" placeholder="Name" maxlength="200" bind:value={newName} disabled={nameBusy} />
								{/if}
								<button class="btn sm" disabled={nameBusy || !choice || (choice === NEW && !newName.trim())} onclick={assign}>
									{nameBusy ? 'Adding…' : 'Add to gallery'}
								</button>
								<button class="btn sm" disabled={nameBusy} onclick={() => (naming = null)}>Cancel</button>
							</div>
						{/if}
					</li>
				{/each}
			</ul>
		{/if}
		{#if note}<p class="note" class:bad={!note.ok} role="status">{note.text}</p>{/if}
		{#if detail.analysis}
			<p class="meta">
				Clear analysis took {detail.analysis.seconds} s for {detail.analysis.frames} frames ({detail.analysis.samples} sampled,
				{detail.analysis.detector_calls} detector calls{detail.analysis.detector ? ` on ${detail.analysis.detector.device === 'gpu' ? 'the GPU' : 'the CPU'}` : ''}{detail.analysis.detector?.note ? `, ${detail.analysis.detector.note}` : ''}). Fluent logged {detail.fluent?.samples?.length ?? 0} samples with boxes.
			</p>
		{/if}
	</section>
{/if}

<section class="card">
	<div class="row">
		<h2>Events</h2>
		<span class="grow"></span>
		<label>
			<input type="checkbox" bind:checked={hideEmpty} /> Hide events with nothing moving
		</label>
		{#if hidden}
			<span class="meta">{hidden} of {events.length} {hideEmpty ? 'hidden' : 'have nothing moving'}</span>
		{/if}
	</div>
	{#if !events.length}
		<p class="meta">No events yet. Walk past the camera or use “Record 15 s now”.</p>
	{:else if !shown.length}
		<p class="meta">Every recent event had nothing moving in its Clear analysis. Untick the filter to see them.</p>
	{/if}
	<div class="grid">
		{#each shown as event (event.id)}
			<button class="event" aria-pressed={selected === event.id} onclick={() => open(event.id)}>
				<img src={`${API}/events/${event.id}/thumb.jpg`} alt="" loading="lazy" />
				<span class="title">{when(event.started_at)}</span>
				<span class="meta">
					{(event.duration_ms / 1000).toFixed(0)} s · {STATES[event.state] ?? event.state}
					{#if event.names.length} · {event.names.join(', ')}{/if}
					{#if event.available === false} · share unavailable{/if}
				</span>
				<span class="meta">
					{Object.keys(event.clear_labels ?? event.labels ?? {}).join(', ') || 'no confirmed objects'}
				</span>
			</button>
		{/each}
	</div>
</section>

<style>
	.card { background: var(--surface); border-radius: 14px; padding: 16px; margin-bottom: 16px; }
	h2 { font-size: 1rem; font-weight: 600; color: var(--heading); }
	.row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 10px; }
	.grow { flex: 1; }
	.meta { color: var(--muted); font-size: .8125rem; line-height: 1.5; }
	.issue { color: #ff8f8f; margin-bottom: 12px; }
	.pill { font-size: .75rem; padding: 3px 9px; border-radius: 999px; background: var(--selected); color: var(--secondary); }
	.pill.ok { color: #7be08a; }
	.pill.rec { color: #ff7d7d; }
	.live { width: 100%; border-radius: 10px; display: block; margin-bottom: 8px; }
	.stage { position: relative; line-height: 0; }
	.stage video { width: 100%; border-radius: 10px; background: #000; }
	.stage canvas { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
	.toggles { margin-top: 10px; font-size: .8125rem; color: var(--secondary); }
	.toggles a { color: var(--accent); }
	label { display: inline-flex; gap: 6px; align-items: center; font-size: .8125rem; color: var(--secondary); }
	.tracks { list-style: none; padding: 0; margin: 8px 0; display: grid; gap: 6px; }
	.tracks li { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
	.tracks img { width: 56px; height: 56px; object-fit: cover; border-radius: 8px; }
	.face { display: inline-grid; gap: 4px; justify-items: center; }
	.who { flex-basis: 100%; display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px; border-radius: 10px; background: var(--selected); }
	.tracks .who img { width: 96px; height: 96px; }
	.who select, .who input { font: inherit; font-size: .8125rem; padding: 4px 8px; border-radius: 8px; border: 1px solid var(--muted); background: var(--surface); color: var(--heading); }
	.note { font-size: .8125rem; margin: 8px 0; color: #7be08a; }
	.note.bad { color: #ff8f8f; }
	.dot { width: 10px; height: 10px; border-radius: 50%; }
	.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 12px; margin-top: 10px; }
	.event { display: grid; gap: 4px; text-align: left; background: transparent; border: 1px solid transparent; border-radius: 12px; padding: 8px; color: inherit; cursor: pointer; }
	.event[aria-pressed='true'] { border-color: var(--accent); background: var(--selected); }
	.event img { width: 100%; aspect-ratio: 32 / 9; object-fit: cover; border-radius: 8px; background: #000; }
	.title { font-weight: 600; font-size: .875rem; color: var(--heading); }
</style>
