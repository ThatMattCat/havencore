<script>
	import { onMount } from 'svelte';
	import { KINDS, KIND_COLORS, LINE_COLOR, centre, insideMark } from './zones.js';

	const API = '/api/camera-events';
	const LEAST = { area: 3, line: 2 };
	const MOST = { area: 40, line: 20 };

	let cams = $state([]);
	let camera = $state('');
	let stored = $state(null); // the shapes as the worker holds them
	let areas = $state([]);
	let lines = $state([]);
	let events = $state([]);
	let source = $state('live'); // 'live', or the event whose still is shown
	let tick = $state(Date.now());
	let selected = $state(''); // a shape's id
	let drawing = $state(null); // { type: 'area' | 'line', points }
	let drag = null; // { shape, index }
	let pressed = null; // the last corner pressed, to tell a double click
	let width = $state(0);
	let height = $state(0);
	let busy = $state(false);
	let note = $state(null); // { ok, text }
	let offer = $state(false); // saved: offer to re-tag
	let job = $state(null); // the worker's re-tag job
	let issue = $state('');
	let choosing = 0; // counts choose() calls, so that a late answer is dropped
	let gone = false; // the tab was left: stop following the re-tag job

	async function request(path, method = 'GET', body) {
		const res = await fetch(`${API}/${path}`, {
			method,
			...(body ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {})
		});
		const data = await res.json().catch(() => null);
		if (!res.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : `Request failed (${res.status})`);
		return data;
	}

	const copy = (value) => JSON.parse(JSON.stringify(value));

	function show(shapes) {
		stored = shapes;
		areas = copy(shapes.areas);
		lines = copy(shapes.lines);
		selected = '';
		drawing = null;
	}

	// The editor is closed until this camera's own shapes arrive, and an
	// answer for a camera that is no longer chosen is dropped. Otherwise a
	// slow answer could put one camera's shapes under another, and Save
	// would store them there.
	async function choose(id) {
		const turn = ++choosing;
		camera = id;
		source = 'live';
		note = null;
		offer = false;
		job = null;
		stored = null;
		areas = [];
		lines = [];
		issue = '';
		try {
			const shapes = await request(`cameras/${id}/zones`);
			if (turn !== choosing) return;
			show(shapes);
		} catch (error) {
			if (turn !== choosing) return;
			issue = `Could not read this camera's shapes: ${error.message}`;
		}
	}

	async function load() {
		try {
			const [health, list] = await Promise.all([request('health'), request('events?limit=500')]);
			cams = health.cameras;
			events = list;
			if (!camera && cams.length) await choose(cams[0].id);
		} catch {
			issue = 'Camera worker unavailable.';
		}
	}

	const round = (v) => Math.round(Math.min(1, Math.max(0, v)) * 10000) / 10000;
	const newId = () => Math.random().toString(36).slice(2, 10).padEnd(8, '0');
	const shapeOf = (id) => areas.find((a) => a.id === id) ?? lines.find((l) => l.id === id);
	const typeOf = (shape) => (areas.includes(shape) ? 'area' : 'line');

	function at(event) {
		const box = event.currentTarget.getBoundingClientRect();
		return [round((event.clientX - box.left) / box.width), round((event.clientY - box.top) / box.height)];
	}

	function start(type) {
		drawing = { type, points: [] };
		selected = '';
		note = null;
	}

	function finish() {
		if (!drawing || drawing.points.length < LEAST[drawing.type]) return;
		const id = newId();
		if (drawing.type === 'area') {
			areas.push({ id, name: `Area ${areas.length + 1}`, kind: 'property', points: drawing.points });
		} else {
			lines.push({ id, name: `Line ${lines.length + 1}`, inside: 'left', points: drawing.points });
		}
		drawing = null;
		selected = id;
	}

	function press(event) {
		if (!drawing) {
			selected = '';
			return;
		}
		const point = at(event);
		const first = drawing.points[0];
		// A click on the first point closes an area.
		if (
			drawing.type === 'area' && drawing.points.length >= 3 &&
			Math.hypot((point[0] - first[0]) * width, (point[1] - first[1]) * height) < 12
		) return finish();
		if (drawing.points.length < MOST[drawing.type]) drawing.points.push(point);
	}

	function grab(event, shape, index, insert = false) {
		event.stopPropagation();
		if (drawing) return;
		selected = shape.id;
		if (insert) {
			if (shape.points.length >= MOST[typeOf(shape)]) return;
			const a = shape.points[index], b = shape.points[(index + 1) % shape.points.length];
			shape.points.splice(index + 1, 0, [round((a[0] + b[0]) / 2), round((a[1] + b[1]) / 2)]);
			index += 1;
		}
		// The picture captures the pointer while dragging, so a double click
		// on a corner is told from two quick presses.
		const again = !insert && pressed?.shape === shape && pressed.index === index && Date.now() - pressed.at < 400;
		pressed = { shape, index, at: Date.now() };
		if (again) {
			pressed = null;
			if (shape.points.length > LEAST[typeOf(shape)]) shape.points.splice(index, 1);
			return;
		}
		drag = { shape, index };
		event.currentTarget.ownerSVGElement.setPointerCapture(event.pointerId);
	}

	function move(event) {
		if (drag) drag.shape.points[drag.index] = at(event);
	}

	function remove(shape) {
		areas = areas.filter((a) => a !== shape);
		lines = lines.filter((l) => l !== shape);
		if (selected === shape.id) selected = '';
	}

	function keys(event) {
		if (!drawing || event.target.closest?.('input, select, button')) return;
		if (event.key === 'Enter') finish();
		else if (event.key === 'Escape') drawing = null;
		else if (event.key === 'Backspace') drawing.points.pop();
		else return;
		event.preventDefault();
	}

	async function save() {
		busy = true;
		note = null;
		try {
			show(await request(`cameras/${camera}/zones`, 'PUT', { areas, lines, revision: stored.revision }));
			note = { ok: true, text: `Saved (revision ${stored.revision}). New events are tagged with these shapes.` };
			offer = stored.events > 0;
			job = null;
		} catch (error) {
			note = { ok: false, text: `Not saved: ${error.message}` };
		} finally {
			busy = false;
		}
	}

	async function retag() {
		offer = false;
		try {
			job = await request(`cameras/${camera}/retag`, 'POST');
			while (job.running && !gone) {
				await new Promise((done) => setTimeout(done, 500));
				job = await request('retag');
			}
		} catch (error) {
			note = { ok: false, text: job ? `Lost sight of the re-tag: ${error.message}. It may still be running.` : `Re-tag did not start: ${error.message}` };
			job = null;
		}
	}

	onMount(() => {
		load();
		const live = setInterval(() => { if (source === 'live' && !drag && !document.hidden) tick = Date.now(); }, 2000);
		return () => { gone = true; clearInterval(live); };
	});

	const px = (points) => points.map((p) => `${p[0] * width},${p[1] * height}`).join(' ');
	const dirty = $derived(!!stored && JSON.stringify([areas, lines]) !== JSON.stringify([stored.areas, stored.lines]));
	const stills = $derived(events.filter((e) => e.camera === camera).slice(0, 60));
	const picture = $derived(
		source === 'live' ? `${API}/live.jpg?camera=${camera}&boxes=false&t=${tick}` : `${API}/events/${source}/thumb.jpg`
	);
	const when = (iso) => new Date(iso).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', second: '2-digit' });
</script>

<svelte:window onkeydown={keys} />

{#if issue}<p class="issue">{issue}</p>{/if}

<section class="card">
	<div class="row">
		<h2>Zones</h2>
		{#each cams as row (row.id)}
			<button class="btn sm" aria-pressed={camera === row.id} disabled={dirty || !!drawing} onclick={() => choose(row.id)}>{row.name}</button>
		{/each}
		<span class="grow"></span>
		<label>
			Picture
			<select bind:value={source} aria-label="Picture to draw on">
				<option value="live">Live picture</option>
				{#each stills as event (event.id)}
					<option value={event.id}>{when(event.started_at)}{event.tracks ? ` · ${Object.keys(event.clear_labels ?? {}).join(', ')}` : ''}</option>
				{/each}
			</select>
		</label>
	</div>
	<p class="meta">
		Mark where things are in this camera's picture: the property, the street, the driveway, the door, and the line where the property begins.
		Each person, vehicle or animal in an event is then described by where the bottom of its box went. Nothing is hidden: video and analysis stay complete.
		A subject that stays inside an “ignore” area is only left out of the counts.
	</p>
	{#if camera && !stored && !issue}<p class="meta">Loading this camera's shapes…</p>{/if}
	{#if stored}
		<div class="row">
			<button class="btn sm" disabled={!!drawing} onclick={() => start('area')}>Add area</button>
			<button class="btn sm" disabled={!!drawing} onclick={() => start('line')}>Add line</button>
			{#if drawing}
				<span class="meta">
					{drawing.type === 'area' ? 'Click the corners of the area in order.' : 'Click along the line, from one end to the other.'}
					{drawing.points.length} point{drawing.points.length === 1 ? '' : 's'}.
				</span>
				<button class="btn sm" disabled={drawing.points.length < LEAST[drawing.type]} onclick={finish}>Finish {drawing.type}</button>
				<button class="btn sm" disabled={!drawing.points.length} onclick={() => drawing.points.pop()}>Undo point</button>
				<button class="btn sm" onclick={() => (drawing = null)}>Cancel drawing</button>
			{/if}
			<span class="grow"></span>
			<span class="meta">{dirty ? 'Unsaved changes' : `Revision ${stored.revision}`}</span>
			<button class="btn sm" disabled={!dirty || busy || !!drawing} onclick={save}>{busy ? 'Saving…' : 'Save'}</button>
			<button class="btn sm" disabled={!dirty || busy} onclick={() => show(stored)}>Cancel</button>
		</div>
		<div class="stage" class:drawing={!!drawing} bind:clientWidth={width} bind:clientHeight={height}>
			<img src={picture} alt="Camera view to draw on" draggable="false" />
			<svg
				role="application" aria-label="Shapes on the camera's picture"
				onpointerdown={press} onpointermove={move} onpointerup={() => (drag = null)} onpointercancel={() => (drag = null)}
			>
				{#each areas as area (area.id)}
					{@const color = KIND_COLORS[area.kind]}
					{@const mid = centre(area.points)}
					<polygon
						role="presentation" points={px(area.points)} fill={color} fill-opacity={selected === area.id ? 0.28 : 0.14}
						stroke={color} stroke-width={selected === area.id ? 3 : 2} stroke-dasharray={area.kind === 'ignore' ? '6 5' : null}
						onpointerdown={(e) => { if (!drawing) { e.stopPropagation(); selected = area.id; } }}
					/>
					<text x={mid[0] * width} y={mid[1] * height} fill={color} text-anchor="middle">{area.name}</text>
				{/each}
				{#each lines as line (line.id)}
					<polyline
						role="presentation" points={px(line.points)} fill="none" stroke={LINE_COLOR} stroke-width={selected === line.id ? 4 : 3}
						onpointerdown={(e) => { if (!drawing) { e.stopPropagation(); selected = line.id; } }}
					/>
					{#each line.points.slice(0, -1) as point, i (i)}
						{@const mark = insideMark(point, line.points[i + 1], line.inside, width, height, 18)}
						<line x1={mark[0]} y1={mark[1]} x2={mark[2]} y2={mark[3]} stroke={LINE_COLOR} stroke-width="2" />
						{#if i === 0}<text x={mark[2]} y={mark[3]} fill={LINE_COLOR} text-anchor="middle" dy={mark[3] > mark[1] ? 12 : -4}>inside</text>{/if}
					{/each}
					<text x={line.points[0][0] * width + 6} y={line.points[0][1] * height - 8} fill={LINE_COLOR}>{line.name}</text>
				{/each}
				{#if !drawing && shapeOf(selected)}
					{@const shape = shapeOf(selected)}
					{@const closed = typeOf(shape) === 'area'}
					{#each shape.points as point, i (i)}
						{#if closed || i + 1 < shape.points.length}
							{@const next = shape.points[(i + 1) % shape.points.length]}
							<circle
								role="presentation" class="mid" cx={((point[0] + next[0]) / 2) * width} cy={((point[1] + next[1]) / 2) * height} r="6"
								onpointerdown={(e) => grab(e, shape, i, true)}
							><title>Drag to add a point here</title></circle>
						{/if}
					{/each}
					{#each shape.points as point, i (i)}
						<circle
							role="presentation" class="handle" cx={point[0] * width} cy={point[1] * height} r="8"
							onpointerdown={(e) => grab(e, shape, i)}
						><title>Drag to move. Double-click to remove.</title></circle>
					{/each}
				{/if}
				{#if drawing}
					{#if drawing.type === 'area' && drawing.points.length > 2}
						<polygon points={px(drawing.points)} fill="#fff" fill-opacity="0.12" stroke="none" />
					{/if}
					<polyline points={px(drawing.points)} fill="none" stroke="#fff" stroke-width="2" stroke-dasharray="5 4" />
					{#each drawing.points as point, i (i)}
						<circle class="handle" cx={point[0] * width} cy={point[1] * height} r={i === 0 && drawing.type === 'area' ? 9 : 5} />
					{/each}
				{/if}
			</svg>
		</div>
		<p class="meta">
			Select a shape to change it: drag a corner to move it, drag a small dot between two corners to add one, double-click a corner to remove it.
			While drawing, Enter finishes, Backspace removes the last point and Escape cancels.
		</p>
		{#if areas.length || lines.length}
			<ul class="shapes">
				{#each areas as area (area.id)}
					<li class:selected={selected === area.id}>
						<span class="dot" style:background={KIND_COLORS[area.kind]}></span>
						<span class="meta">Area</span>
						<input type="text" maxlength="40" bind:value={area.name} aria-label="Area name" onfocus={() => (selected = area.id)} />
						<select bind:value={area.kind} aria-label="Kind of area" onfocus={() => (selected = area.id)}>
							{#each KINDS as kind (kind)}<option value={kind}>{kind}</option>{/each}
						</select>
						<span class="meta">{area.points.length} points</span>
						<span class="grow"></span>
						<button class="btn sm" aria-pressed={selected === area.id} onclick={() => (selected = area.id)}>Edit points</button>
						<button class="btn sm" onclick={() => remove(area)}>Delete</button>
					</li>
				{/each}
				{#each lines as line (line.id)}
					<li class:selected={selected === line.id}>
						<span class="dot" style:background={LINE_COLOR}></span>
						<span class="meta">Line</span>
						<input type="text" maxlength="40" bind:value={line.name} aria-label="Line name" onfocus={() => (selected = line.id)} />
						<button class="btn sm" title="The short tick on the line points to its inside (the property side)" onclick={() => { line.inside = line.inside === 'left' ? 'right' : 'left'; selected = line.id; }}>Flip inside</button>
						<span class="meta">{line.points.length} points · the tick points to the inside</span>
						<span class="grow"></span>
						<button class="btn sm" aria-pressed={selected === line.id} onclick={() => (selected = line.id)}>Edit points</button>
						<button class="btn sm" onclick={() => remove(line)}>Delete</button>
					</li>
				{/each}
			</ul>
		{:else if !drawing}
			<p class="meta">No shapes on this camera yet. Events are not tagged until you draw some.</p>
		{/if}
		{#if note}<p class="note" class:bad={!note.ok} role="status">{note.text}</p>{/if}
		{#if offer}
			<p class="note" role="status">
				This camera has {stored.events} stored event{stored.events === 1 ? '' : 's'}. Re-tagging applies the new shapes to them without touching any video.
				<button class="btn sm" onclick={retag}>Re-tag {stored.events} event{stored.events === 1 ? '' : 's'}</button>
				<button class="btn sm" onclick={() => (offer = false)}>Not now</button>
			</p>
		{:else if job}
			<p class="note" class:bad={!job.running && !!(job.unavailable || job.failed)} role="status">
				{#if job.running}
					Re-tagging {job.done} of {job.total} events…
				{:else}
					Re-tagged in {job.seconds} s: {job.tagged ?? 0} changed, {job.unchanged ?? 0} already right{job.skipped ? `, ${job.skipped} without an analysis` : ''}{job.busy ? `, ${job.busy} busy (they are tagged when their analysis finishes)` : ''}{job.unavailable ? `, ${job.unavailable} on the share could not be reached. Re-tag again when the share is back` : ''}{job.failed || job.missing ? `, ${(job.failed ?? 0) + (job.missing ?? 0)} failed` : ''}.
				{/if}
			</p>
		{:else if stored.events && (stored.areas.length || stored.lines.length) && !dirty}
			<p class="meta"><button class="btn sm" onclick={retag}>Re-tag this camera's {stored.events} events</button> applies the saved shapes to stored events without touching any video.</p>
		{/if}
	{/if}
</section>

<style>
	.card { background: var(--surface); border-radius: 14px; padding: 16px; margin-bottom: 16px; }
	h2 { font-size: 1rem; font-weight: 600; color: var(--heading); }
	.row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 10px; }
	.grow { flex: 1; }
	.meta { color: var(--muted); font-size: .8125rem; line-height: 1.5; margin-bottom: 8px; }
	.row .meta { margin-bottom: 0; }
	.issue { color: #ff8f8f; margin-bottom: 12px; }
	label { display: inline-flex; gap: 6px; align-items: center; font-size: .8125rem; color: var(--secondary); }
	select, input[type='text'] { font: inherit; font-size: .8125rem; padding: 4px 8px; border-radius: 8px; border: 1px solid var(--muted); background: var(--surface); color: var(--heading); }
	/* The least a button needs to look like one. The shared button replaces this. */
	.btn { display: inline-flex; align-items: center; justify-content: center; padding: 0 10px; border: 1px solid var(--strong-edge); border-radius: 9px; background: var(--hover); color: var(--text); font-size: .78125rem; font-weight: 550; }
	.btn:hover:enabled { border-color: var(--muted); color: var(--heading); }
	.btn:disabled { opacity: .45; }
	.btn[aria-pressed='true'] { color: var(--accent); background: var(--selected); border-color: var(--accent); }
	.stage { position: relative; line-height: 0; margin-bottom: 8px; user-select: none; }
	.stage img { width: 100%; display: block; border-radius: 10px; background: #000; min-height: 80px; }
	.stage svg { position: absolute; inset: 0; width: 100%; height: 100%; touch-action: none; }
	.stage.drawing svg { cursor: crosshair; }
	svg text { font: 600 12px system-ui; paint-order: stroke; stroke: #10121c; stroke-width: 3px; pointer-events: none; }
	polygon, polyline { cursor: pointer; }
	.handle { fill: #fff; stroke: #10121c; stroke-width: 2; cursor: grab; }
	.mid { fill: #10121c; stroke: #fff; stroke-width: 1.5; cursor: copy; opacity: .85; }
	.shapes { list-style: none; padding: 0; margin: 8px 0; display: grid; gap: 6px; }
	.shapes li { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 6px 8px; border-radius: 10px; }
	.shapes li.selected { background: var(--selected); }
	.shapes li .meta { margin-bottom: 0; }
	.dot { width: 10px; height: 10px; border-radius: 50%; }
	.note { font-size: .8125rem; margin: 8px 0; color: #7be08a; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
	.note.bad { color: #ff8f8f; }
</style>
