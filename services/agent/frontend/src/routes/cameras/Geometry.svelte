<script>
	import { tick } from 'svelte';

	let { geometry, host, projected, replay = $bindable(), onedit } = $props();
	const types = {zones:'Zone', masks:'Exclusion', lines:'Line'};
	const coords = shape => shape.points ?? shape.polygon;
	const clamp = n => Math.max(0,Math.min(1,Math.round(n * 1000) / 1000));
	const plot = points => points.map(([x,y]) => [x * 800,y * 450].join(',')).join(' ');
	const label = (line,i) => line ? (i ? 'B' : 'A') : String(i+1);
	let kind = $state('zones');
	let index = $state(0);
	let vertex = $state(0);
	let drawing = $state(false);
	let undo = $state.raw([]);
	let message = $state('');
	let addButton = $state();
	let nameField = $state();
	let editor = $state();
	let item = $derived(geometry[kind][index]);
	let line = $derived(kind === 'lines');
	let points = $derived(item ? coords(item) : []);
	let source = $derived(!projected || kind === 'masks');
	let horizontal = $derived(replay.axis === 'x');
	let offset = $derived(clamp(replay.offset ?? .5));
	let path = $derived(horizontal ? [[.03,offset],[.97,offset]] : [[offset,.03],[offset,.97]]);

	function select(key, i) {
		kind = key;
		index = i;
		vertex = 0;
		const shape = geometry[key][i];
		drawing = !!shape && coords(shape).length < (key === 'lines' ? 2 : 3);
		message = '';
	}

	function edit(change) {
		const before = $state.snapshot(geometry);
		undo = [...undo.slice(-29), {before,kind,index,vertex,drawing}];
		const next = structuredClone(before);
		change(next[kind][index],next[kind]);
		onedit(next);
	}

	function revert() {
		const last = undo.at(-1);
		undo = undo.slice(0,-1);
		onedit(last.before);
		select(last.kind,last.index);
		vertex = last.vertex;
		drawing = last.drawing;
		message = 'Last shape edit undone.';
	}

	async function create() {
		const rows = geometry[kind];
		let n = rows.length + 1;
		const base = types[kind].toLowerCase() + '_';
		while (rows.some(row => row.id === base+n)) n++;
		const shape = line ? {points:[[.5,.2],[.5,.8]]}
			: {polygon:[[.25,.2],[.75,.2],[.75,.8],[.25,.8]]};
		edit((_,list) => list.push({id:base+n,...shape}));
		select(kind,rows.length);
		await tick();
		nameField?.focus();
		nameField?.select();
	}

	function remove() {
		edit((_,list) => list.splice(index,1));
		select(kind,Math.max(0,index-1));
		message = types[kind] + ' removed from draft.';
		tick().then(() => addButton?.focus());
	}

	function insert(point) {
		if (points.length >= (line ? 2 : 32)) return;
		const i = drawing ? points.length : vertex+1;
		edit(row => coords(row).splice(i,0,point));
		vertex = i;
		if (line && i === 1) drawing = false;
		message = 'Added vertex ' + label(line,i) + ' at ' + point.join(', ');
	}

	function place(event) {
		// Keyboard activation selects the coordinate field for the same operation.
		if (event.detail === 0) {
			if (drawing) insert([.5,.5]);
			tick().then(() => editor.querySelectorAll('.x')[vertex]?.focus());
			return;
		}
		const rect = event.currentTarget.getBoundingClientRect();
		const point = [clamp((event.clientX-rect.left)/rect.width),clamp((event.clientY-rect.top)/rect.height)];
		if (drawing) insert(point);
		else {
			edit(row => coords(row)[vertex] = point);
			message = 'Moved vertex ' + label(line,vertex) + ' to ' + point.join(', ');
		}
	}

	function nudge(event,i) {
		const move = {ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[1,-1],ArrowDown:[1,1]}[event.key];
		if (!move) return;
		event.preventDefault();
		const [axis,sign] = move;
		const point = [...points[i]];
		point[axis] = clamp(point[axis] + sign * (event.shiftKey ? .001 : .01));
		edit(row => coords(row)[i] = point);
		vertex = i;
		message = 'Vertex ' + label(line,i) + ' at ' + point.join(', ');
	}
</script>

<section aria-label="Zones, exclusions and lines" bind:this={editor}>
	<h3>Zones, exclusions and lines</h3>
	<p>Zones record activity. Exclusions hide pixels before analysis. A line counts crossings between its endpoints. Changes apply only after confirmation.</p>
	<div class="toolbar">
		<label>Shape type
			<select value={kind} onchange={e => select(e.currentTarget.value,0)}>
				{#each Object.keys(types) as key}
					<option value={key}>{types[key]} · {geometry[key].length}/16</option>
				{/each}
			</select>
		</label>
		{#if item}
			<label>Selected shape
				<select value={index} onchange={e => select(kind,Number(e.currentTarget.value))}>
					{#each geometry[kind] as shape,i}<option value={i}>{i+1} · {shape.id || 'Unnamed'}</option>{/each}
				</select>
			</label>
		{/if}
		<button type="button" bind:this={addButton} onclick={create} disabled={geometry[kind].length >= 16}>New {types[kind].toLowerCase()}</button>
		<button type="button" onclick={revert} disabled={!undo.length}>Undo edit</button>
	</div>
	{#if item}
		<label>{types[kind]} name
			<input bind:this={nameField} required maxlength="48" pattern={"[a-z][a-z0-9_]{0,47}"} value={item.id}
				oninput={e => edit(row => row.id = e.currentTarget.value)} />
			<small>Start with a lowercase letter. Use lowercase letters, digits and underscores. Keep names unique within each type.</small>
		</label>
		{#if line}
			<p>Facing from A to B, the right side is positive. Reverse the endpoints to swap directions.</p>
		{:else}
			<p>Use 3–32 corners in order. Avoid crossing edges, repeats and straight corners. The last point connects to the first.</p>
		{/if}
	{/if}
	{#if projected}
		<p>Calibrated camera. {source ? 'Source image with exclusions and replay path only.' : 'Projected plane with zones and lines only. Switch to Exclusion for source coordinates.'}</p>
	{/if}
	<div class="workspace">
		<div class="drawing">
			<div class="caption"><strong>{source ? 'Source grid' : 'Projected grid'}</strong><span>0, 0 at top left</span></div>
			<button class="map" type="button" disabled={!item || drawing && points.length === 32 || !drawing && !points.length}
				aria-label={drawing ? 'Place next vertex' : 'Move selected vertex'} onclick={place}>
				<svg viewBox="0 0 800 450" aria-hidden="true">
					<defs>
						<pattern id="grid" width="80" height="45" patternUnits="userSpaceOnUse"><path d="M80 0H0V45" fill="none" stroke="#475370" stroke-width="2"/></pattern>
						<pattern id="privacy" width="15" height="15" patternUnits="userSpaceOnUse"><rect width="15" height="15" fill="#161928"/><path d="M0 15L15 0" stroke="#ffbd70" stroke-width="3"/></pattern>
						<marker id="tip" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path fill="#fff" d="M0 0L6 3L0 6Z"/></marker>
					</defs>
					<rect width="800" height="450" fill="url(#grid)"/>
					{#if !projected || !source}
						{#each geometry.zones as zone}
							<polygon points={plot(zone.polygon)} fill="#57dcb033" stroke="#57dcb0" stroke-width="4"/>
						{/each}
						{#each geometry.lines as l}
							<polyline points={plot(l.points)} fill="none" stroke="#bdaaff" stroke-width="6" marker-end="url(#tip)"/>
						{/each}
					{/if}
					{#if source}
						{#each [...host,...geometry.masks.map(m => m.polygon)] as mask}
							<polygon points={plot(mask)} fill="url(#privacy)" stroke="#ffbd70" stroke-width="4"/>
						{/each}
						<polyline points={plot(replay.reverse ? [...path].reverse() : path)} fill="none" stroke="#fff" stroke-dasharray="12 12" stroke-width="5" marker-end="url(#tip)"/>
					{/if}
					{#each points as [x,y],i}
						<g transform={'translate(' + x*800 + ' ' + y*450 + ')'}>
							<circle r={i === vertex ? 22 : 18} fill={i === vertex ? '#fff' : '#161928'} stroke="#fff" stroke-width="3"/>
							<text y="9" text-anchor="middle" fill={i === vertex ? '#161928' : '#fff'}>{label(line,i)}</text>
						</g>
					{/each}
				</svg>
			</button>
			<p>{projected && source ? 'Striped exclusions · dashed replay' : projected ? 'Shaded zones · solid lines' : 'Shaded zones · striped exclusions · solid lines · dashed replay'}</p>
			{#if item}
				<p>{drawing ? 'Tap to add points in order, or use Add vertex.' : 'Tap the grid to move vertex ' + label(line,vertex) + ' or edit its coordinates.'}</p>
				<div class="actions">
					{#if drawing}
						<button type="button" disabled={points.length < (line ? 2 : 3)} onclick={() => drawing = false}>Finish drawing</button>
					{:else}
						<button type="button" onclick={() => {
							edit(row => coords(row).splice(0));
							vertex = 0;
							drawing = true;
							message = 'Place the first vertex.';
						}}>Redraw shape</button>
					{/if}
					{#if !line || drawing}
						<button type="button" disabled={points.length >= 32} onclick={() => insert([.5,.5])}>{drawing ? 'Add vertex' : 'Insert after ' + (vertex+1)}</button>
					{:else}
						<button type="button" onclick={() => edit(row => row.points.reverse())}>Reverse endpoints</button>
					{/if}
					<button type="button" class="danger" onclick={remove}>Remove {types[kind].toLowerCase()}</button>
				</div>
			{/if}
			<p role="status">{message}</p>
		</div>
		<div class="vertices">
			{#if item}
				<h4>{item.id} · {points.length} vertices</h4>
				<p id="vertex-help">X goes right and Y goes down, from 0 to 1. Focus a vertex button and use arrow keys to move by 0.01. Hold Shift for 0.001.</p>
				<ol aria-label={(item.id || types[kind]) + ' vertices'}>
					{#each points as point,i}
						{@const number = label(line,i)}
						<li>
							<button type="button" aria-label={'Vertex '+number} aria-describedby="vertex-help" aria-pressed={vertex === i}
								onclick={() => vertex = i} onkeydown={e => nudge(e,i)}>{number}</button>
							{#each ['X','Y'] as axis,j}
								<label>{axis}
									<input class:x={j === 0} type="number" aria-label={'Vertex '+number+' '+axis} min="0" max="1" step="any"
										required value={point[j]} onfocus={() => vertex = i}
										oninput={e => edit(row => coords(row)[i][j] = e.currentTarget.value === '' ? null : e.currentTarget.valueAsNumber)} />
								</label>
							{/each}
							{#if !line}
								<button type="button" aria-label={'Delete vertex '+number} disabled={points.length <= 3 && !drawing}
									onclick={() => {
										edit(row => coords(row).splice(i,1));
										vertex = Math.max(0,i-1);
										message = 'Deleted vertex ' + number;
									}}>Delete</button>
							{/if}
						</li>
					{/each}
				</ol>
			{:else}
				<h4>No {types[kind].toLowerCase()} selected</h4>
				<p>Start with a new {types[kind].toLowerCase()} or choose another shape type.</p>
			{/if}
			{#if host.length}
				<details>
					<summary>{host.length} fixed host {host.length === 1 ? 'exclusion' : 'exclusions'}</summary>
					{#each host as shape,i}
						<p>Host {i+1} · {shape.map(pair => pair.join(', ')).join(' → ')}</p>
					{/each}
					<p>Host exclusions always apply in source coordinates.</p>
				</details>
			{/if}
		</div>
	</div>
	<h4>Replay a walk</h4>
	<p>Preview changes to compare one synthetic person crossing the source at five samples per second, stopping halfway for four seconds.</p>
	<div class="toolbar">
		<label>Walk along
			<select bind:value={replay.axis}><option value="x">Horizontal</option><option value="y">Vertical</option></select>
		</label>
		<label>Fixed {horizontal ? 'Y' : 'X'} · 0–1
			<input type="number" required min="0" max="1" step="any" bind:value={replay.offset}/>
		</label>
		<label class="check"><input type="checkbox" bind:checked={replay.reverse} />Reverse walk</label>
	</div>
</section>

<style>
	section, label, .drawing, .vertices, ol { display: grid; min-width: 0; gap: .8rem; align-content: start; }
	section { padding: clamp(.88rem,2vw,1.35rem); border-radius: var(--radius); background: var(--panel); border: 1px solid var(--edge); container-type: inline-size; }
	h3 { font-size: 1.03rem; font-weight: 620; }
	h4 { font-weight: 600; }
	p, small { color: var(--secondary); }
	.toolbar, .actions, .caption { display: flex; flex-wrap: wrap; gap: .6rem; align-items: end; }
	.caption { justify-content: space-between; font-size: .88rem; }
	label { gap: .3rem; flex: 1 1 10rem; font-weight: 520; }
	.check { display: flex; align-items: center; gap: .5rem; min-height: 44px; cursor: pointer; }
	.check input { width: 1.15rem; height: 1.15rem; }
	button, input:not([type=checkbox]), select {
		background: var(--surface); border: 1px solid var(--muted); border-radius: 10px;
		min-height: 44px; padding: .55rem .75rem; max-width: 100%;
	}
	input:not([type=checkbox]), select { width: 100%; }
	button, summary { font-weight: 600; }
	button:enabled:hover { border-color: var(--accent); }
	button:disabled:not(.map) { opacity: .6; }
	button[aria-pressed=true] { background: var(--accent); color: var(--canvas); border: 2px solid var(--accent); }
	.danger { color: var(--danger); }
	.workspace { display: grid; gap: 1.2rem; min-width: 0; align-items: start; }
	.map { width: 100%; aspect-ratio: 16/9; padding: 0; background: #161928; overflow: hidden; border: 0; cursor: crosshair; }
	.map:disabled { cursor: default; }
	svg { display: block; width: 100%; }
	text { font-weight: 700; font-size: 26px; }
	.vertices { container-type: inline-size; }
	li { display: grid; grid-template-columns: minmax(44px,auto) 1fr 1fr auto; align-items: end; gap: .5rem; }
	li button, li input:not([type=checkbox]) { padding: .45rem; }
	li label { font-size: .9rem; }
	li input[type=number] { font-size: 1rem; font-variant-numeric: tabular-nums; }
	li button { white-space: nowrap; }
	summary { color: var(--accent); cursor: pointer; padding: .7rem 0; }
	@container (min-width: 48rem) {
		.workspace { grid-template-columns: 1.3fr 1fr; }
		.drawing { position: sticky; top: .5rem; }
	}
	@container (max-width: 23rem) {
		li {
			grid-template-columns: repeat(auto-fit, minmax(min(100%, 7rem), 1fr));
			padding-bottom: .8rem; border-bottom: 1px solid var(--edge);
		}
		li button { grid-column: 1/-1; }
	}
</style>
