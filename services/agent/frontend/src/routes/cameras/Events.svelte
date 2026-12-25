<script>
	import { onMount } from 'svelte';
	import { drawZones, tagWords } from './zones.js';

	const API = '/api/camera-events';
	const PEOPLE = '/api/face/people';
	const NEW = 'new';
	const COLORS = { person: '#ff5d5d', vehicle: '#59aeff', animal: '#63d76b' };
	const STATES = {
		recording: 'Recording',
		recorded: 'Analysing Clear',
		analysed: 'Clear analysed',
		empty: 'Nothing moving, video not kept',
		fluent_only: 'No Clear video',
		analysis_failed: 'Analysis failed'
	};
	// "Is this a concern": the worker's verdict per event. It is only shown.
	const LEVELS = { concern: 'Concern', notable: 'Notable', none: 'No concern' };
	const levelOf = (verdict) => (verdict ? verdict.level ?? 'unknown' : '');
	const levelWord = (verdict) => LEVELS[verdict?.level] ?? 'No verdict';

	let health = $state(null);
	let events = $state([]);
	let loaded = $state(false); // the worker has answered at least once
	let issue = $state('');
	let selected = $state(null);
	let detail = $state(null);
	let missing = $state(null); // why the chosen event cannot be shown
	let liveNote = $state(null); // { ok, text } under the live picture
	let liveTick = $state(Date.now());
	let showLive = $state(true);
	let showClear = $state(true);
	let showFluent = $state(false);
	let showPaths = $state(true);
	let showStatic = $state(false);
	let showZones = $state(true);
	let showIgnored = $state(false);
	let zones = $state(null); // the shapes drawn on the open event's camera
	let busy = $state(false);
	let hideEmpty = $state(true);
	let camera = $state(''); // the camera in the live card
	let only = $state(''); // the camera whose events are listed, or all
	let offered = $state(null); // Home Assistant cameras, while the picker is open
	let pickBusy = $state('');
	let pickNote = $state(null); // { ok, text }
	let people = $state([]);
	let naming = $state(null); // { track, file }
	let choice = $state('');
	let newName = $state('');
	let nameBusy = $state(false);
	let note = $state(null); // { ok, text }
	let watching = null; // { id, seen, at } while a re-analysis is awaited
	let level = $state(''); // list only events with this verdict
	let said = $state(''); // the optional note with "was this right?"
	let saidStored = ''; // the saved note that field was last filled from
	let opening = 0; // counts open() calls, so that a late answer is dropped
	let refreshing = false;
	let notes = $state(null); // household notes, while their editor is open
	let notesBusy = $state(false);
	let notesNote = $state(null); // { ok, text }
	let video = $state();
	let canvas = $state();
	let frame;

	async function get(path) {
		const res = await fetch(`${API}/${path}`);
		if (!res.ok) throw Object.assign(new Error(String(res.status)), { status: res.status });
		return res.json();
	}

	// One refresh at a time: a slow worker must not stack requests.
	async function refresh() {
		if (refreshing) return;
		refreshing = true;
		try {
			const [state, list] = await Promise.all([get('health'), get('events?limit=100')]);
			health = state;
			events = Array.isArray(list) ? list : [];
			loaded = true;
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
		} finally {
			refreshing = false;
		}
	}

	// Why an event did not open, from the worker's answer.
	const whyNot = (error) =>
		error?.status === 404 ? 'no longer exists. It was deleted, or removed to make room'
			: error?.status === 503 ? 'is stored on the share, which is unavailable. It can be opened when the share is back'
			: 'could not be read from the camera worker';

	// Show one event. `link` is set when following a link from the open event:
	// if the other event cannot be read, the open one stays and says why.
	async function open(id, link = false) {
		const turn = ++opening;
		const changed = id !== selected;
		let next = null, shapes = null, problem = null;
		try {
			next = await get(`events/${id}`);
			shapes = await get(`cameras/${next.camera}/zones`).catch(() => null);
		} catch (error) {
			problem = error;
		}
		// The owner chose another event while this one was being read.
		if (turn !== opening) return;
		if (problem && link && detail) {
			note = { ok: false, text: `The event at ${clockOf(id)} ${whyNot(problem)}.` };
			return;
		}
		if (changed) naming = note = null;
		selected = id;
		detail = next;
		zones = shapes;
		missing = problem ? { id, text: `This event ${whyNot(problem)}.` } : null;
		// A note being typed survives a refresh of the same event.
		const stored = next?.feedback?.note ?? '';
		if (changed || said === saidStored) said = stored;
		saidStored = stored;
	}

	function close() {
		opening += 1;
		selected = detail = missing = null;
	}

	// Ask for this event's verdict again from its stored report. No video is read.
	async function judge(id) {
		try {
			const { result } = await send(`${API}/events/${id}/verdict?force=true`);
			await open(id);
			note = result === 'no_verdict'
				? { ok: false, text: 'The model gave no verdict this time.' }
				: { ok: true, text: 'Judged again.' };
		} catch (error) {
			note = { ok: false, text: `Could not judge: ${error.message}` };
		}
	}

	// The owner's "was this right?". It is stored on the event and changes nothing else.
	async function answer(right) {
		try {
			await send(`${API}/events/${detail.id}/feedback`, { right, note: said.trim() }, 'PUT');
			await open(detail.id);
			refresh();
		} catch (error) {
			note = { ok: false, text: `Could not save: ${error.message}` };
		}
	}

	async function openNotes() {
		notesNote = null;
		try {
			notes = await get('notes');
		} catch {
			notesNote = { ok: false, text: 'Could not load the notes.' };
		}
	}

	async function saveNotes() {
		notesBusy = true;
		try {
			notes = await send(`${API}/notes`, { revision: notes.revision, global: notes.global, cameras: notes.cameras }, 'PUT');
			notesNote = { ok: true, text: 'Saved. Events are judged with the new notes when they are judged again.' };
		} catch (error) {
			notesNote = { ok: false, text: `Could not save: ${error.message}` };
		}
		notesBusy = false;
	}

	// Judge every stored event whose facts or notes changed. Runs in the worker.
	async function judgeAll() {
		try {
			await send(`${API}/verdict`);
			notesNote = { ok: true, text: 'Judging stored events in the background.' };
			refresh();
		} catch (error) {
			notesNote = { ok: false, text: `Could not start: ${error.message}` };
		}
	}

	// Re-apply the camera's current shapes to this event. No video is read.
	async function retag(id) {
		try {
			await send(`${API}/events/${id}/retag`);
			await open(id);
			note = { ok: true, text: 'Tagged with the current shapes.' };
		} catch (error) {
			note = { ok: false, text: `Could not re-tag: ${error.message}` };
		}
	}

	async function record() {
		busy = true;
		liveNote = null;
		try {
			await send(`${API}/record?seconds=15&camera=${encodeURIComponent(cam?.id ?? '')}`);
		} catch (error) {
			liveNote = { ok: false, text: `Not recording: ${error.message}` };
		}
		setTimeout(() => { busy = false; refresh(); }, 1500);
	}

	// The worker refuses while an event is being moved or re-tagged (409) and
	// while its share is away (503). The event then stays open and says why.
	async function remove(id) {
		if (!confirm('Delete this event and its video?')) return;
		try {
			await send(`${API}/events/${id}`, null, 'DELETE');
		} catch (error) {
			note = { ok: false, text: `Not deleted: ${error.message}` };
			return;
		}
		if (selected === id) close();
		refresh();
	}

	async function send(url, body, method = 'POST') {
		const res = await fetch(url, {
			method,
			...(body ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {})
		}).catch(() => {
			throw new Error('the dashboard could not reach the camera worker');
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

	// `keep` leaves the note of the action that asked for the list again.
	async function openPicker(keep = false) {
		if (!keep) pickNote = null;
		try {
			offered = await get('cameras/available');
		} catch {
			offered = [];
			pickNote = { ok: false, text: 'Could not read the camera list from Home Assistant.' };
		}
	}

	async function addCamera(device) {
		pickBusy = device.device;
		pickNote = null;
		try {
			const added = await send(`${API}/cameras?device=${encodeURIComponent(device.device)}`);
			pickNote = { ok: true, text: `Added ${added.name}. Its person, vehicle and animal sensors now open events.` };
			camera = added.id;
			await Promise.all([refresh(), openPicker(true)]);
		} catch (error) {
			pickNote = { ok: false, text: `${device.name} was not added: ${error.message}` };
		} finally {
			pickBusy = '';
		}
	}

	async function removeCamera(row) {
		if (!confirm(`Stop watching ${row.name}? Its saved events stay.`)) return;
		pickBusy = row.id;
		pickNote = null;
		try {
			await send(`${API}/cameras/${row.id}`, null, 'DELETE');
		} catch (error) {
			pickNote = { ok: false, text: `${row.name} was not removed: ${error.message}` };
			pickBusy = '';
			return;
		}
		pickBusy = '';
		await refresh();
		if (offered) await openPicker(true);
	}

	const KINDS = ['person', 'vehicle', 'animal', 'motion'];

	// What opened an event, in words.
	function opener(event) {
		const trigger = event.trigger;
		if (!trigger || trigger.source === 'fluent') return 'the Fluent detector';
		if (trigger.source === 'manual') return '“Record now”';
		const kinds = [...new Set(trigger.sensors.filter((s) => s.on <= event.pre_roll_ms && KINDS.includes(s.kind)).map((s) => s.kind))];
		return `the camera's ${kinds.filter((k) => k !== 'motion').join(' and ') || 'own'} sensor`;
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
		single_weak_view: 'only one weak match, no name given',
		ambiguous_identity: 'two people equally likely',
		conflicting_views: 'faces match different people',
		not_detected: 'face lost on recheck',
		service_unavailable: 'face service unavailable'
	};

	// One row per subject: a person whose track broke into pieces is one row.
	// Events analysed before tracks were grouped get one subject per track.
	function subjectsOf(analysis) {
		const all = analysis?.tracks ?? [];
		if (!analysis?.subjects) return all.map((t) => ({ ...t, rows: [t], faces: t.faces ?? (t.face ? [{ file: t.id }] : []) }));
		const byId = new Map(all.map((t) => [t.id, t]));
		const faces = new Map(all.flatMap((t) => (t.faces ?? []).map((f) => [f.file, f])));
		return analysis.subjects.map((s) => ({
			...s,
			rows: s.tracks.map((id) => byId.get(id)).filter(Boolean),
			faces: (s.faces ?? []).map((file) => faces.get(file) ?? { file })
		}));
	}

	// An animal subject's one species over all its tracks. A track's own label can be wrong.
	const titleOf = (subject) =>
		subject.name ?? (subject.label === 'animal' && subject.species ? subject.species.name ?? 'animal' : subject.type) ?? subject.label;
	const SPECIES_BY = { detector: 'the detector', model: 'the chat model from one picture', 'detector+model': 'the detector and the chat model' };

	function speciesNote(subject) {
		const found = subject.label === 'animal' ? subject.species : null;
		if (!found) return '';
		if (found.name) return ` · species ${found.sure} confidence, by ${SPECIES_BY[found.source] ?? found.source}${found.detector && found.detector !== found.name ? ` (the detector said ${found.detector})` : ''}`;
		return ` · species not settled${found.detector ? `, the detector said ${found.detector}` : ''}${found.model?.answer === 'none' ? ', the chat model saw no animal' : ''}`;
	}

	// "20261224-154259-backyard_left_cam" as a time of day.
	const clockOf = (id) => `${id.slice(9, 11)}:${id.slice(11, 13)}:${id.slice(13, 15)}`;

	const seconds = (subject) => subject.rows.reduce((sum, t) => sum + (t.points.length ? t.points.at(-1).t - t.points[0].t : 0), 0) / 1000;

	// Move the video to a moment of the analysis. A subject without usable
	// track points has no moment to jump to.
	function seek(t) {
		if (video && Number.isFinite(t)) video.currentTime = Math.max(0, (t - (detail.video?.offset_ms ?? 0)) / 1000);
	}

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
		if (showZones && zones) drawZones(ctx, zones, w, h);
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
			for (const subject of subjects) {
				const color = COLORS[subject.label] ?? '#fff';
				const foot = (p) => [((p.box[0] + p.box[2]) / 2) * w, p.box[3] * h];
				let last = null;
				for (const track of subject.rows) {
					if (!track.points.length) continue;
					if (showPaths && track.points[0].t <= t) {
						ctx.strokeStyle = color;
						ctx.globalAlpha = 0.7;
						if (last) {
							// Not seen between two joined pieces: a dashed bridge.
							ctx.setLineDash([3, 7]);
							ctx.beginPath();
							ctx.moveTo(...foot(last));
							ctx.lineTo(...foot(track.points[0]));
							ctx.stroke();
						}
						ctx.setLineDash([]);
						ctx.beginPath();
						let started = false;
						for (const p of track.points) {
							if (p.t > t) break;
							started ? ctx.lineTo(...foot(p)) : ctx.moveTo(...foot(p));
							started = true;
						}
						ctx.stroke();
						ctx.globalAlpha = 1;
					}
					last = track.points.at(-1);
					const box = boxAt(track.points, t);
					if (box) rect(box, color, titleOf(subject));
				}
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
		// Nothing is asked of the worker while the tab is hidden.
		const poll = setInterval(() => { if (!document.hidden) refresh(); }, 4000);
		const shown = () => { if (!document.hidden) refresh(); };
		document.addEventListener('visibilitychange', shown);
		const live = setInterval(() => { if (showLive && !document.hidden) liveTick = Date.now(); }, 1000);
		frame = requestAnimationFrame(draw);
		return () => {
			clearInterval(poll);
			clearInterval(live);
			cancelAnimationFrame(frame);
			document.removeEventListener('visibilitychange', shown);
		};
	});

	const everyone = $derived(subjectsOf(detail?.analysis));
	const subjects = $derived(everyone.filter((s) => (showStatic || !s.static) && (showIgnored || !s.ignored)));
	const ignored = $derived(everyone.filter((s) => s.ignored).length);
	const hasZones = $derived(!!zones && zones.areas.length + zones.lines.length > 0);
	// Shapes changed since this event was tagged, or were all removed.
	const stale = $derived(!!zones && !!detail?.analysis && (hasZones ? detail.analysis.zones?.revision !== zones.revision : !!detail.analysis.zones));
	const cams = $derived(health?.cameras ?? []);
	const cam = $derived(cams.find((c) => c.id === camera) ?? cams[0] ?? null);
	const ha = $derived(health?.home_assistant);
	const nameOf = (id) => cams.find((c) => c.id === id)?.name ?? id;
	const listed = $derived(events.filter((e) => (!only || e.camera === only) && (!level || (levelOf(e.verdict) || 'unknown') === level)));
	const hidden = $derived(listed.filter(isEmpty).length);
	const shown = $derived(hideEmpty ? listed.filter((e) => !isEmpty(e) || e.id === selected) : listed);
	const judging = $derived(health?.verdict?.job);
</script>

{#if issue}<p class="issue">{issue}</p>{/if}

<section class="card">
	<div class="row">
		<h2>Live</h2>
		{#each cams as row (row.id)}
			<button class="btn sm" aria-pressed={cam?.id === row.id} onclick={() => (camera = row.id)}>
				{row.name}{row.event ? ' · recording' : ''}
			</button>
		{/each}
		{#if cam}
			<span class="pill" class:ok={cam.healthy}>{cam.healthy ? 'Clear connected' : 'Not connected'}</span>
			{#if cam.event}<span class="pill rec">Recording {cam.event}</span>{/if}
		{/if}
		{#if health?.analysing}<span class="pill">Analysing {health.analysing}{health.queued ? ` · ${health.queued} waiting` : ''}</span>{/if}
		<span class="grow"></span>
		<label><input type="checkbox" bind:checked={showLive} /> Live view</label>
		<button class="btn sm" disabled={busy || !cam} onclick={record}>Record 15 s now</button>
	</div>
	{#if showLive && cam}
		<img class="live" src={`${API}/live.jpg?camera=${cam.id}&t=${liveTick}`} alt={`Latest Fluent picture from ${cam.name}`} />
	{/if}
	{#if cam}
		<p class="meta">
			{#if cam.trigger === 'fluent'}
				<span class="warn">The Fluent detector is opening events{ha?.connected ? ' because this camera has no person, vehicle or animal sensor' : ', because Home Assistant has been unreachable for over ' + Math.round((ha?.fallback_after_s ?? 300) / 60) + ' minutes'}.</span>
			{:else}
				Events open on this camera's own sensors:
				{#each KINDS.filter((k) => cam.sensors[k]) as kind (kind)}
					<span class="sensor" class:on={cam.sensors[kind].state === 'on'} title={cam.sensors[kind].entity}>{kind}{kind === 'motion' ? ' (extends only)' : ''}</span>
				{/each}
				{#if cam.rules.length}· {cam.rules.filter((r) => r.state === 'on').length} of {cam.rules.length} line and area rules on (extend only){/if}
				{#if ha && !ha.connected}<span class="warn"> · Home Assistant is unreachable ({ha.down_s} s). No events open until it returns or the Fluent detector takes over.</span>{/if}
			{/if}
			<br />Fluent {cam.sub?.size?.join('×') ?? '—'} · Clear {cam.main?.size?.join('×') ?? '—'} ·
			{cam.main?.ring?.seconds ?? 0} s of Clear in memory ({cam.main?.ring?.mib ?? 0} MiB) ·
			{cam.counts?.events ?? 0} events since start · {cam.counts?.restarts ?? 0} reconnects ·
			events close after {(health.quiet_ms ?? 15000) / 1000} s of quiet
			{#if health.archive?.enabled}
				<br />Share {health.archive.available ? 'connected' : 'unavailable, new events stay on the local disk'} ·
				{health.archive.share_events} events ({health.archive.share_gb} GB) on the share ·
				{health.archive.waiting} waiting locally ({health.archive.local_gb ?? 0} GB)
			{/if}
		</p>
	{:else if health}
		<p class="meta">No camera yet. Save the camera login with <code>scripts/cam</code> on the host, then add a camera below.</p>
	{:else if !issue}
		<p class="meta">Loading…</p>
	{/if}
	{#if liveNote}<p class="note" class:bad={!liveNote.ok} role="status">{liveNote.text}</p>{/if}
</section>

<section class="card">
	<div class="row">
		<h2>Cameras</h2>
		{#if health}<span class="meta">{cams.length} watched</span>{/if}
		<span class="grow"></span>
		{#if offered}
			<button class="btn sm" onclick={() => { offered = pickNote = null; }}>Done</button>
		{:else}
			<button class="btn sm" onclick={() => openPicker()}>Add or remove a camera</button>
		{/if}
	</div>
	{#if offered}
		<p class="meta">Cameras in Home Assistant. An added camera brings its own person, vehicle, animal and motion sensors. All cameras use the login saved by <code>scripts/cam</code>.</p>
		<ul class="tracks">
			{#each offered as device (device.device)}
				<li>
					<strong>{device.name}</strong>
					<span class="meta">
						{device.model ?? 'Camera'} ·
						{#if device.usable}sensors: {KINDS.filter((k) => device.sensors[k]).join(', ')}{device.extra.length ? ` and ${device.extra.length} line or area rules` : ''}{:else}{device.reason}{/if}
					</span>
					<span class="grow"></span>
					{#if device.added}
						<span class="pill ok">Watching</span>
						<button class="btn sm" disabled={!!pickBusy} onclick={() => removeCamera({ id: device.added, name: device.name })}>Remove</button>
					{:else if device.usable}
						<button class="btn sm" disabled={!!pickBusy} onclick={() => addCamera(device)}>{pickBusy === device.device ? 'Checking its streams…' : 'Add'}</button>
					{/if}
				</li>
			{/each}
		</ul>
		{#if !offered.length && !pickNote}<p class="meta">Home Assistant lists no cameras.</p>{/if}
		{#if pickNote}<p class="note" class:bad={!pickNote.ok} role="status">{pickNote.text}</p>{/if}
	{/if}
</section>

{#if missing && !detail}
	<section class="card" data-open-event={missing.id}>
		<div class="row">
			<h2>{nameOf(missing.id.split('-').slice(2).join('-'))} · {clockOf(missing.id)}</h2>
			<span class="grow"></span>
			<button class="btn sm" onclick={close}>Close</button>
		</div>
		<p class="note bad" role="status">{missing.text}</p>
	</section>
{/if}
{#if detail}
	<section class="card" data-open-event={detail.id}>
		<div class="row">
			<h2>{nameOf(detail.camera)} · {when(detail.started_at)}</h2>
			<span class="pill">{STATES[detail.state] ?? detail.state}</span>
			<span class="meta">{(detail.duration_ms / 1000).toFixed(0)} s · opened by {opener(detail)}</span>
			<span class="grow"></span>
			{#if detail.clear && detail.state !== 'empty'}<button class="btn sm" onclick={() => reanalyse(detail.id)}>Re-analyse</button>{/if}
			<button class="btn sm" onclick={() => remove(detail.id)}>Delete</button>
			<button class="btn sm" onclick={close}>Close</button>
		</div>
		{#if detail.verdict}
			<div class="verdict">
				<span class="badge {levelOf(detail.verdict)}">{levelWord(detail.verdict)}</span>
				<span class="reason">{detail.verdict.reason ?? `No verdict: ${detail.verdict.error ?? 'not judged'}.`}</span>
				{#if detail.verdict.stands === 'picture'}<span class="pill" title="The chat model looked at one wide frame and one close crop">Pictures checked</span>{/if}
				<span class="meta">
					{detail.verdict.by?.startsWith('rule') ? 'Decided by a rule' : 'Judged by the chat model'} · {when(detail.verdict.at)}
				</span>
				{#if detail.verdict.picture}
					<span class="looked">
						{#if detail.verdict.stands === 'picture'}
							In the pictures: {detail.verdict.picture.seen}
							{#if detail.verdict.text.level !== detail.verdict.level} From the facts alone it was {LEVELS[detail.verdict.text.level].toLowerCase()}: {detail.verdict.text.reason}{/if}
						{:else}
							Pictures were not used: {detail.verdict.picture.error}.
						{/if}
					</span>
				{/if}
				<button class="btn sm" onclick={() => judge(detail.id)}>Judge again</button>
				<span class="asked">
					Was this right?
					<button class="btn sm" aria-pressed={detail.feedback?.right === true} onclick={() => answer(true)}>Yes</button>
					<button class="btn sm" aria-pressed={detail.feedback?.right === false} onclick={() => answer(false)}>No</button>
					<input type="text" maxlength="300" placeholder="Optional note" aria-label="Note on this verdict" bind:value={said} />
					{#if detail.feedback}<span class="meta">Saved {when(detail.feedback.at)}</span>{/if}
				</span>
			</div>
		{:else if health?.verdict?.enabled && detail.analysis}
			<p class="meta">No verdict yet. <button class="btn sm" onclick={() => judge(detail.id)}>Judge this event</button></p>
		{/if}
		{#if detail.has_video}
			<div class="stage">
				<!-- svelte-ignore a11y_media_has_caption -->
				<video bind:this={video} src={`${API}/events/${detail.id}/video.mp4`} controls playsinline preload="metadata"></video>
				<canvas bind:this={canvas}></canvas>
			</div>
			<div class="row toggles">
				<label><input type="checkbox" bind:checked={showClear} /> Clear boxes</label>
				<label><input type="checkbox" bind:checked={showPaths} /> Paths (dotted where a person was not seen)</label>
				{#if detail.fluent?.samples?.length}<label><input type="checkbox" bind:checked={showFluent} /> Fluent boxes</label>{/if}
				<label><input type="checkbox" bind:checked={showStatic} /> Parked / still objects</label>
				{#if hasZones}<label><input type="checkbox" bind:checked={showZones} /> Zones</label>{/if}
				{#if ignored}<label><input type="checkbox" bind:checked={showIgnored} /> In an ignore area ({ignored})</label>{/if}
				<a href={`${API}/events/${detail.id}/clear/0.mp4`} download>Original Clear file</a>
			</div>
		{:else}
			<img class="live" src={`${API}/events/${detail.id}/thumb.jpg`} alt="Fluent frame at the trigger" />
			<p class="meta">
				{detail.state === 'recorded' ? 'Clear video is saved and being analysed. This is the Fluent frame at the trigger.' : detail.state === 'empty' ? `Clear analysis found nothing moving, so the video was not kept${detail.freed_bytes ? ` (${(detail.freed_bytes / 2 ** 20).toFixed(0)} MiB freed)` : ''}. This is the Fluent frame at the trigger.` : detail.recording_error ?? detail.analysis_error ?? 'No Clear video for this event.'}
			</p>
		{/if}
		{#if subjects.length}
			<ul class="tracks">
				{#each subjects as track (track.id)}
					<li>
						{#each track.faces as face (face.file)}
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
						<strong>{titleOf(track)}</strong>
						<span class="meta">
							{seconds(track).toFixed(1)} s in view{track.rows.length > 1 ? ` in ${track.rows.length} joined pieces` : ''}{track.static ? ' · still' : ''}{track.confidence ? ` · match ${track.confidence}` : ''}{faceNote(track)}{speciesNote(track)}
						</span>
						<button class="btn sm" onclick={() => seek(track.rows[0]?.points[0]?.t)}>Jump</button>
						{#if track.zones?.summary}
							<span class="where">{track.zones.summary[0].toUpperCase() + track.zones.summary.slice(1)}.</span>
						{/if}
						{#if track.carried}
							<span class="where carried">Probably {track.carried.name}, carried over from the event at {clockOf(track.carried.event)}. Not recognised in this event.</span>
						{/if}
						{#each [['continues_from', 'Continues from'], ['continues_in', 'Continues in']] as [key, words] (key)}
							{#if track[key]}
								<span class="where">
									{words} <button class="btn sm" title={track[key].why} onclick={() => open(track[key].event, true)}>the event at {clockOf(track[key].event)}</button>
									{(track[key].gap_ms / 1000).toFixed(0)} s {key === 'continues_from' ? 'earlier' : 'later'} · link {track[key].strength}
								</span>
							{/if}
						{/each}
						{#if track.joins?.length}
							<ol class="joins">
								{#each track.joins as join (join.from + join.to)}
									<li>
										<button class="btn sm" title="Play from just before this gap" onclick={() => seek(track.rows.find((r) => r.id === join.from)?.points.at(-1)?.t - 2000)}>Gap</button>
										Joined ({join.strength >= 0.75 ? 'strong' : join.strength >= 0.6 ? 'fair' : 'weak'}, {join.strength}): {join.why}
									</li>
								{/each}
							</ol>
						{/if}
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
		{#if stale}
			<p class="meta">
				{hasZones ? `This camera's zones changed after this event was tagged${detail.analysis.zones ? ` (revision ${detail.analysis.zones.revision}, now ${zones.revision})` : ''}.` : "This event's tags are from zones that have since been removed."}
				<button class="btn sm" onclick={() => retag(detail.id)}>Re-tag this event</button>
			</p>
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
		{#if cams.length > 1}
			<select bind:value={only} aria-label="Camera">
				<option value="">All cameras</option>
				{#each cams as row (row.id)}<option value={row.id}>{row.name}</option>{/each}
			</select>
		{/if}
		<select bind:value={level} aria-label="Verdict">
			<option value="">Any verdict</option>
			{#each Object.entries(LEVELS) as [id, word] (id)}<option value={id}>{word}</option>{/each}
			<option value="unknown">No verdict</option>
		</select>
		<span class="grow"></span>
		<button class="btn sm" aria-pressed={!!notes} onclick={() => (notes ? (notes = null) : openNotes())}>Household notes</button>
		<label>
			<input type="checkbox" bind:checked={hideEmpty} /> Hide events with nothing moving
		</label>
		{#if hidden}
			<span class="meta">{hidden} of {listed.length} {hideEmpty ? 'hidden' : 'have nothing moving'}</span>
		{/if}
	</div>
	{#if notes}
		<div class="notes">
			<p class="meta">
				What is normal here, in your own words. The verdict on an event takes these notes into account. Leave them empty if you have nothing to add.
				{#if !notes.enabled}<span class="warn">Verdicts are turned off.</span>{/if}
			</p>
			<label class="wide">For every camera
				<textarea rows="3" maxlength={notes.max} bind:value={notes.global} disabled={notesBusy}></textarea>
			</label>
			{#each notes.camera_ids as id (id)}
				<label class="wide">Only for {nameOf(id)}
					<textarea rows="2" maxlength={notes.max} value={notes.cameras[id] ?? ''} oninput={(e) => (notes.cameras[id] = e.currentTarget.value)} disabled={notesBusy}></textarea>
				</label>
			{/each}
			<div class="row">
				<button class="btn sm" disabled={notesBusy} onclick={saveNotes}>Save notes</button>
				<button class="btn sm" disabled={notesBusy || judging?.running} onclick={judgeAll}>Judge stored events again</button>
				{#if judging?.running}<span class="meta">Judging {judging.done} of {judging.total}…</span>
				{:else if judging?.finished_at}<span class="meta">Last run: {judging.done} of {judging.total} in {judging.seconds} s{judging.stopped ? `. ${judging.stopped}` : ''}</span>{/if}
				<span class="meta">Revision {notes.revision}</span>
			</div>
			{#if notesNote}<p class="note" class:bad={!notesNote.ok} role="status">{notesNote.text}</p>{/if}
		</div>
	{:else if notesNote}
		<p class="note" class:bad={!notesNote.ok} role="status">{notesNote.text}</p>
	{/if}
	{#if !loaded}
		{#if !issue}<p class="meta">Loading…</p>{/if}
	{:else if !events.length}
		<p class="meta">No events yet. Walk past the camera or use “Record 15 s now”.</p>
	{:else if !listed.length}
		<p class="meta">No event matches this filter.</p>
	{:else if !shown.length}
		<p class="meta">Every recent event had nothing moving in its Clear analysis. Untick the filter to see them.</p>
	{/if}
	<div class="grid">
		{#each shown as event (event.id)}
			<button class="event" data-event={event.id} aria-pressed={selected === event.id} onclick={() => open(event.id)}>
				<img src={`${API}/events/${event.id}/thumb.jpg`} alt="" loading="lazy" />
				<span class="title">{when(event.started_at)}</span>
				<span class="meta">{nameOf(event.camera)}</span>
				<span class="meta">
					{(event.duration_ms / 1000).toFixed(0)} s · {STATES[event.state] ?? event.state}
					{#if event.names.length} · {event.names.join(', ')}{/if}
					{#if event.available === false} · share unavailable{/if}
				</span>
				<span class="meta">
					{Object.keys(event.clear_labels ?? event.labels ?? {}).join(', ') || 'no confirmed objects'}{tagWords(event.zones) ? ` · ${tagWords(event.zones)}` : ''}
				</span>
				{#if event.verdict}
					<span class="meta" title={event.verdict.reason ?? event.verdict.error ?? ''}>
						<span class="badge {levelOf(event.verdict)}">{levelWord(event.verdict)}</span>
						{#if event.verdict.pictures}<span title={event.verdict.seen ?? ''}>· pictures checked</span>{/if}
						{#if event.verdict.level && event.verdict.level !== 'none'}{event.verdict.reason}{/if}
						{#if event.feedback}· you said {event.feedback.right === false ? 'wrong' : event.feedback.right ? 'right' : 'noted'}{/if}
					</span>
				{/if}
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
	.warn { color: #ffb86b; }
	.sensor { display: inline-block; margin: 0 2px; padding: 1px 8px; border-radius: 999px; background: var(--selected); color: var(--secondary); }
	.sensor.on { background: #7be08a; color: #10121c; font-weight: 600; }
	.card select { font: inherit; font-size: .8125rem; padding: 4px 8px; border-radius: 8px; border: 1px solid var(--muted); background: var(--surface); color: var(--heading); }
	/* The least a button needs to look like one. The shared button replaces this. */
	.btn { display: inline-flex; align-items: center; justify-content: center; padding: 0 10px; border: 1px solid var(--strong-edge); border-radius: 9px; background: var(--hover); color: var(--text); font-size: .78125rem; font-weight: 550; }
	.btn:hover:enabled { border-color: var(--muted); color: var(--heading); }
	.btn:disabled { opacity: .45; }
	.btn[aria-pressed='true'] { color: var(--accent); background: var(--selected); border-color: var(--accent); }
	code { font-size: .8125rem; }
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
	.joins { flex-basis: 100%; list-style: none; margin: 0; padding: 0 0 0 20px; display: grid; gap: 4px; color: var(--muted); font-size: .8125rem; }
	.where { flex-basis: 100%; padding-left: 20px; font-size: .8125rem; color: var(--secondary); }
	.where.carried { color: #ffb86b; }
	.looked { flex-basis: 100%; font-size: .8125rem; color: var(--secondary); }
	.joins li { gap: 8px; flex-wrap: nowrap; align-items: baseline; }
	.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 12px; margin-top: 10px; }
	.event { display: grid; gap: 4px; text-align: left; background: transparent; border: 1px solid transparent; border-radius: 12px; padding: 8px; color: inherit; cursor: pointer; }
	.event[aria-pressed='true'] { border-color: var(--accent); background: var(--selected); }
	.event img { width: 100%; aspect-ratio: 32 / 9; object-fit: cover; border-radius: 8px; background: #000; }
	.title { font-weight: 600; font-size: .875rem; color: var(--heading); }
	.badge { display: inline-block; font-size: .75rem; font-weight: 600; padding: 2px 9px; border-radius: 999px; background: var(--selected); color: var(--muted); }
	.badge.notable { background: #ffb86b; color: #10121c; }
	.badge.concern { background: #ff5d5d; color: #10121c; }
	.badge.unknown { background: transparent; outline: 1px dashed var(--muted); }
	.verdict { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 10px; padding: 10px; border-radius: 10px; background: var(--selected); }
	.verdict .reason { font-size: .875rem; color: var(--heading); }
	.asked { flex-basis: 100%; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: .8125rem; color: var(--secondary); }
	.asked input, .notes textarea { font: inherit; font-size: .8125rem; padding: 4px 8px; border-radius: 8px; border: 1px solid var(--muted); background: var(--surface); color: var(--heading); }
	.asked input { flex: 1; min-width: 160px; max-width: 420px; }
	.notes { display: grid; gap: 8px; margin: 4px 0 12px; padding: 10px; border-radius: 10px; background: var(--selected); }
	.notes .wide { display: grid; gap: 4px; align-items: stretch; }
	.notes textarea { width: 100%; resize: vertical; }
</style>
