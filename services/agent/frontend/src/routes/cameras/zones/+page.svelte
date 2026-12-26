<script>
	// Zones: the areas and lines drawn on one camera's picture.
	// /cameras/zones?cam=<camera>&from=<event>
	// `from` is the event the owner came from: its picture is drawn on, with
	// the paths its subjects took, and a save applies the shapes to it again.
	// Nothing is written before Save. Points stay 0..1 of the picture.
	import { onMount, untrack } from 'svelte';
	import { beforeNavigate, goto } from '$app/navigation';
	import { page } from '$app/state';
	import Redo2 from '@lucide/svelte/icons/redo-2';
	import Undo2 from '@lucide/svelte/icons/undo-2';
	import { Link2, Plus, Route, Shapes, Trash2, TriangleAlert } from '$lib/icons';
	import Banner from '$lib/ui/Banner.svelte';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import { fail, show as say } from '$lib/ui/toasts.svelte.js';
	import { get, media, send } from '$lib/cameras/api.js';
	import { cameraOf, clockOf, when } from '$lib/cameras/format.js';
	import { pictureRatio } from '$lib/cameras/live.js';
	import { applyToStored, retag } from '$lib/cameras/retag.svelte.js';
	import { typing } from '$lib/cameras/shortcuts.js';
	import { subjectsOf } from '$lib/cameras/subjects.js';
	import { expectedCameras, worker } from '$lib/cameras/worker.svelte.js';
	import {
		KINDS, KIND_COLORS, KIND_WORDS, LEAST, LINE_COLOR, LINE_KINDS, LINE_KIND_WORDS, NAME_MAX, addShape, changes, describe, drawingOf, find, flipped,
		history, kindRows, lineDashes, lineKind, patchShape, pathsOf, problem, record, redo, removeShape, restoreShape, room, same, undo
	} from '$lib/cameras/zones.js';
	import Shortcuts from '../Shortcuts.svelte';
	import Stage from './Stage.svelte';

	const NARROW = 700; // one column, and the picture fills its height
	const BESIDE = 1180; // the list of shapes fits beside the picture
	const TIGHT = 900; // below this the tools have a row of their own, whatever the cameras are called
	const EXAMPLES = 60; // this camera's newest events, offered as pictures to draw on

	let camera = $state('');
	let stored = $state.raw(null); // the shapes as the worker holds them
	let steps = $state.raw(history({ areas: [], lines: [] })); // the drawing and what can be undone
	let source = $state('live'); // 'live', or the event whose picture is drawn on
	let report = $state.raw(null); // that event's report, for its paths
	let showPaths = $state(true);
	let tick = $state(Date.now());
	let selected = $state(''); // a shape's id
	let drawing = $state(null); // { type, points }
	let width = $state(0);
	let busy = $state(false);
	let issue = $state('');
	let asking = $state(null); // { kind: 'leave' | 'reload' | 'apply', to }
	let list = $state(null);
	let choosing = 0; // counts choose() calls, so that a late answer is dropped
	let reading = 0;
	let examples = $state.raw([]); // this camera's newest events, whatever the Events view is filtered to
	let listing = 0;
	let pass = false; // the owner agreed to leave
	let help = $state(false); // the "?" sheet

	const cams = $derived(worker.cameras);
	// The camera the address names, or the first one.
	const wanted = $derived((cams.find((c) => c.id === page.url.searchParams.get('cam')) ?? cams[0])?.id ?? '');
	const from = $derived(page.url.searchParams.get('from') ?? '');
	const cam = $derived(cams.find((c) => c.id === camera));
	const name = $derived(cam?.name ?? camera);
	const doc = $derived(steps.now);
	const dirty = $derived(!!stored && !same(doc, stored));
	const unsaved = $derived(dirty || !!drawing?.points.length);
	const trouble = $derived(problem(doc));
	const rows = $derived([...doc.areas.map((shape) => ({ type: 'area', shape })), ...doc.lines.map((shape) => ({ type: 'line', shape }))]);
	const narrow = $derived(width > 0 && width < NARROW);
	const arrived = $derived(!!from && source === from && cameraOf(from) === camera);
	const fromClock = $derived(from ? clockOf(from).slice(0, 5) : '');
	const stills = $derived(examples.filter((e) => e.camera === camera));
	// The picture drawn on stays in the choice when its event is older than the ones read.
	const apart = $derived([...new Set([from && cameraOf(from) === camera ? from : '', source === 'live' ? '' : source])].filter((id) => id && !stills.some((e) => e.id === id)));
	const paths = $derived(source !== 'live' && report?.id === source ? pathsOf(subjectsOf(report.analysis)) : []);
	const picture = $derived(source === 'live' ? media.live(camera, tick, false) : media.thumb(source));
	const chosen = $derived(drawing ? null : find(doc, selected));
	const applying = $derived(retag.camera === camera && !!camera);
	// The shapes are on their way: nothing failed, and there is or may be a camera.
	const waiting = $derived(!stored && !issue && (cams.length > 0 || !worker.loaded));

	// The kinds a line can be, when the worker knows any: an older one has
	// boundaries only, and then no kind is offered.
	const lineKinds = $derived(stored?.line_kinds ?? null);
	// Every kind of area and line with the worker's own sentences about it.
	const explained = $derived(kindRows(stored?.words, stored?.kinds ?? KINDS, lineKinds ?? LINE_KINDS.slice(0, 1)));

	function show(shapes) {
		// Every line with its kind, so a drawing that was not changed equals the stored one.
		stored = { ...shapes, ...drawingOf(shapes) };
		steps = history(drawingOf(shapes));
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
		source = from && cameraOf(from) === id ? from : 'live';
		stored = null;
		steps = history({ areas: [], lines: [] });
		selected = '';
		drawing = null;
		issue = '';
		try {
			const shapes = await get(`cameras/${id}/zones`);
			if (turn !== choosing) return;
			show(shapes);
		} catch (error) {
			if (turn !== choosing) return;
			issue = error.message;
		}
	}

	// The address decides which camera is edited.
	$effect(() => {
		const id = wanted;
		untrack(() => { if (id && id !== camera) choose(id); });
	});

	// The chosen event's report, for the paths. A late answer is dropped.
	$effect(() => {
		const id = source;
		untrack(async () => {
			const turn = ++reading;
			report = null;
			if (id === 'live') return;
			try {
				const answer = await get(`events/${id}`);
				if (turn === reading) report = answer;
			} catch {
				// The picture may still show; there are just no paths.
			}
		});
	});

	// The camera's newest events, for the Picture choice: asked of the worker
	// with the camera as the filter, and again when any event changed. The
	// list of the Events view is no use here, it is a page of another filter.
	$effect(() => {
		const id = camera;
		void worker.health?.index?.token; // moves when an event does
		untrack(async () => {
			const turn = ++listing;
			if (!id) return;
			try {
				const page = await get(`events/page?cam=${encodeURIComponent(id)}&limit=${EXAMPLES}`);
				if (turn === listing) examples = page.events ?? [];
			} catch {
				// The live picture and the event the owner came from can still be drawn on.
			}
		});
	});

	const pick = (id) => goto(`/cameras/zones?cam=${encodeURIComponent(id)}`, { replaceState: true, noScroll: true, keepFocus: true });

	// --- Changes, each of which can be undone --------------------------------
	const change = (next, tag = '') => { steps = record(steps, next, tag); };
	function back() {
		if (drawing) drawing = { ...drawing, points: drawing.points.slice(0, -1) };
		else steps = undo(steps);
	}
	const forward = () => { steps = redo(steps); };

	function start(type) {
		drawing = { type, points: [] };
		selected = '';
	}

	function finish() {
		if (!drawing) return;
		const made = addShape(doc, drawing.type, drawing.points);
		if (!made) return;
		change(made.doc);
		drawing = null;
		selected = made.id;
	}

	// A line whose kind or inside was changed is shown on the picture with what
	// that means, also where a press gives no focus (a phone's own list of choices).
	const pickLine = (id) => { if (!drawing) selected = id; };

	function remove(shape) {
		const { doc: next, removed } = removeShape(doc, shape.id);
		change(next);
		if (selected === shape.id) selected = '';
		say(`“${shape.name}” was deleted. Nothing is stored until you save.`, {
			action: { label: 'Put it back', run: () => { change(restoreShape(steps.now, removed)); selected = shape.id; } }
		});
	}

	// A shape chosen on the picture is brought into sight in the list.
	$effect(() => {
		const id = selected;
		if (id) list?.querySelector(`[data-shape="${CSS.escape(id)}"]`)?.scrollIntoView({ block: 'nearest' });
	});

	function keys(event) {
		if (event.key === '?' && !event.ctrlKey && !event.metaKey && !event.altKey && !event.defaultPrevented && !typing(event)) {
			event.preventDefault();
			help = true;
			return;
		}
		if (!(event.ctrlKey || event.metaKey) || event.altKey || !stored) return;
		const key = event.key.toLowerCase();
		const redoes = key === 'y' || (key === 'z' && event.shiftKey);
		if (key !== 'z' && !redoes) return;
		// In a field Ctrl Z belongs to the typing, and under a dialog to nothing.
		if (document.querySelector('dialog[open]') || (typing(event) && !event.target.closest?.('.shapes'))) return;
		event.preventDefault();
		if (redoes) forward();
		else back();
	}

	// --- Saving ---------------------------------------------------------------
	async function save() {
		busy = true;
		try {
			const sent = drawingOf(doc);
			show(await send(`cameras/${camera}/zones`, { ...sent, revision: stored.revision }, 'PUT'));
		} catch (error) {
			busy = false;
			if (error.status === 409) {
				return fail('Not saved: these shapes were changed somewhere else after this page read them. Your drawing is still here.', {
					action: { label: 'Load the stored shapes', run: () => (asking = { kind: 'reload' }) }
				});
			}
			return fail(`Not saved: ${error.message}`);
		}
		busy = false;
		let also = '';
		if (arrived) {
			try {
				await send(`events/${from}/retag`);
				also = ` They were applied to the ${fromClock} event.`;
			} catch (error) {
				fail(`The shapes were saved, but not applied to the ${fromClock} event: ${error.message}`);
			}
		}
		say(`Saved as revision ${stored.revision}. New events on ${name} are tagged with these shapes.${also}`);
		if (stored.events > 0 && !retag.camera) asking = { kind: 'apply' };
	}

	function apply() {
		asking = null;
		applyToStored(camera, name);
	}

	// --- Leaving with a drawing that is not stored ---------------------------
	beforeNavigate((nav) => {
		if (pass || !unsaved) return;
		nav.cancel(); // a closed tab or a reload: the browser asks
		if (nav.type !== 'leave' && nav.to) asking = { kind: 'leave', to: nav.to.url };
	});

	async function discard() {
		const { kind, to } = asking;
		asking = null;
		if (kind === 'reload') return choose(camera);
		pass = true;
		drawing = null;
		if (stored) show(stored);
		try {
			await goto(to);
		} finally {
			pass = false;
		}
	}

	const facts = $derived.by(() => {
		if (!stored || asking?.kind === 'apply') return [];
		const { added, changed, removed } = changes(stored, doc);
		return [
			added && { label: 'New shapes', value: added },
			changed && { label: 'Changed shapes', value: changed },
			removed && { label: 'Deleted shapes', value: removed, warn: true },
			drawing?.points.length && { label: `The ${drawing.type} being drawn`, value: `${drawing.points.length} ${drawing.points.length === 1 ? 'point' : 'points'}` }
		].filter(Boolean);
	});

	onMount(() => {
		const live = setInterval(() => { if (source === 'live' && !document.hidden) tick = Date.now(); }, 2000);
		return () => clearInterval(live);
	});

	const count = (n, word) => `${n.toLocaleString('en')} ${word}${n === 1 ? '' : 's'}`;
</script>

<svelte:window onkeydown={keys} />

<section class="panel zones" class:tight={width > 0 && width < TIGHT} class:beside={width >= BESIDE} class:stacked={width >= BESIDE || narrow} aria-labelledby="zones-heading" bind:clientWidth={width}>
	{#if arrived || (from && !camera)}
		<Banner
			tone="info" icon={Link2} title="Drawing on the picture from the {fromClock}{name ? ` ${name}` : ''} event."
			text="{paths.length ? 'The dotted lines are where its subjects walked.' : report ? 'It has no moving subject to show a path for.' : ''} Saving applies the zones to that event again."
			action="Back to the event" href="/cameras?event={from}"
		/>
	{/if}
	<div class="panel-head">
		<h2 id="zones-heading"><Shapes aria-hidden="true" />Zones</h2>
		{#if cams.length}
			<div class="seg" role="group" aria-label="Camera">
				{#each cams as row (row.id)}
					<button aria-pressed={camera === row.id} onclick={() => pick(row.id)}>{row.name}</button>
				{/each}
			</div>
		{:else if !worker.loaded && expectedCameras()}
			<!-- The cameras' place while the worker answers, so the tools do not move to the next row. -->
			<div class="seg" aria-hidden="true">
				{#each { length: expectedCameras() } as _}<button disabled><Skeleton width="58px" height="12px" /></button>{/each}
			</div>
		{/if}
		<span class="grow"></span>
		<!-- The tools are there, off, while the shapes are read: the head keeps its height. -->
		{#if stored || waiting}
			<div class="acts">
				<button class="btn sm" aria-label="Add area" disabled={!stored || !!drawing || !room(doc, 'area')} onclick={() => start('area')}><Plus aria-hidden="true" />Area</button>
				<button class="btn sm" aria-label="Add line" disabled={!stored || !!drawing || !room(doc, 'line')} onclick={() => start('line')}><Plus aria-hidden="true" />Line</button>
				<button class="btn sm icon" aria-label="Undo" title="Undo (Ctrl Z)" disabled={drawing ? !drawing.points.length : !steps.past.length} onclick={back}><Undo2 aria-hidden="true" /></button>
				<button class="btn sm icon" aria-label="Redo" title="Redo (Ctrl Shift Z)" disabled={!!drawing || !steps.next.length} onclick={forward}><Redo2 aria-hidden="true" /></button>
				<span class="saved" class:unsaved={dirty} role="status">{dirty ? 'Unsaved changes' : stored ? `Revision ${stored.revision}` : 'Loading…'}</span>
				<button class="btn sm primary" disabled={!dirty || busy || !!drawing || !!trouble} onclick={save}>{busy ? 'Saving…' : 'Save'}</button>
			</div>
		{/if}
	</div>

	{#if issue}
		<EmptyState icon={TriangleAlert} tone="bad" title="This camera's shapes could not be read" text={issue} action="Try again" onaction={() => choose(camera)} />
	{:else if !cams.length && worker.loaded}
		<EmptyState icon={Shapes} title="No camera is watched yet" text="Zones are drawn on a watched camera's picture." action="Add a camera in Settings" href="/cameras/settings" />
	{:else if !stored}
		<!-- Laid out like the editor: the picture at its shape, then the list. -->
		<div class="editor loading" role="status" aria-busy="true" aria-label="Loading this camera's shapes">
			<div class="sk-pic" style:aspect-ratio={narrow ? null : pictureRatio(cam)} style:height={narrow ? 'clamp(200px, 62vw, 340px)' : null}><Skeleton height="100%" radius="10px" /></div>
			<div class="sk-list"><Skeleton width="60%" /><Skeleton width="45%" /></div>
		</div>
	{:else}
		{#if drawing}
			<div class="draw-bar" role="status">
				<span>
					<strong>{drawing.type === 'area' ? 'Press the corners of the area, in order.' : 'Press along the line, from one end to the other.'}</strong>
					{count(drawing.points.length, 'point')}{drawing.points.length < LEAST[drawing.type] ? `, at least ${LEAST[drawing.type]}` : ''}.
				</span>
				<span class="draw-acts">
					<button class="btn sm primary" disabled={drawing.points.length < LEAST[drawing.type]} onclick={finish}>Finish {drawing.type}</button>
					<button class="btn sm" disabled={!drawing.points.length} onclick={back}>Remove last point</button>
					<button class="btn sm quiet" onclick={() => (drawing = null)}>Cancel drawing</button>
				</span>
			</div>
		{/if}
		{#if trouble}<p class="meta warn" role="status">{trouble}</p>{/if}
		<div class="editor">
			<div class="pic">
				<Stage
					{doc} bind:selected bind:drawing src={picture} ratio={pictureRatio(cam)} label={name} {narrow}
					paths={showPaths ? paths : []} onedit={change} onfinish={finish}
				>
					{#snippet tools()}
						{#if source !== 'live'}
							<button class="toggle" aria-pressed={showPaths && paths.length > 0} disabled={!paths.length} onclick={() => (showPaths = !showPaths)}><Route aria-hidden="true" />Paths</button>
						{/if}
						<label class="source">
							Picture
							<select class="field" bind:value={source} aria-label="Picture to draw on">
								<option value="live">Live picture</option>
								{#each apart as id (id)}<option value={id}>The {clockOf(id).slice(0, 5)} event{id === from ? ' · the event you came from' : ''}</option>{/each}
								{#each stills as event (event.id)}
									<option value={event.id}>{when(event.started_at, event)}{event.id === from ? ' · the event you came from' : ''}</option>
								{/each}
							</select>
						</label>
					{/snippet}
				</Stage>
				<details class="help">
					<summary>How to draw and change shapes</summary>
					<p>
						<strong>Draw:</strong> choose Area or Line, then press each corner on the picture. Enter finishes, Backspace removes the last point, Esc cancels.
						Without a mouse, the arrow keys move a cross over the picture and Space puts a point there.
					</p>
					<p>
						<strong>Change:</strong> choose a shape on the picture or in the list. Drag a corner, or Tab to it and use the arrow keys (Shift for larger steps, Alt for finer ones).
						Drag the small dot between two corners to add one, or press Insert on a corner. Double-press a corner, or press Delete on it, to remove it.
					</p>
					<p>
						<strong>See more:</strong> Ctrl and the wheel, a pinch, or the + and − keys zoom. Drag the picture to move it. Ctrl Z undoes, Ctrl Shift Z does again.
						Press ? for every key.
					</p>
				</details>
			</div>
			<div class="side">
				{#if rows.length}
					<ul class="shapes" aria-label="Shapes on {name}" bind:this={list}>
						{#each rows as { type, shape } (shape.id)}
							{@const on = selected === shape.id}
							<li class="shape" class:line={type === 'line'} data-shape={shape.id} data-picked={on ? '' : null} onfocusin={() => { if (!drawing) selected = shape.id; }}>
								<button class="swatch" aria-pressed={on} aria-label="Show {shape.name || 'this shape'} on the picture" disabled={!!drawing} onclick={() => (selected = shape.id)}>
									{#if type === 'area'}<i style:background={KIND_COLORS[shape.kind]} class:dashed={shape.kind === 'ignore'}></i>{:else}{@render stroke(shape)}{/if}
								</button>
								<input
									class="field name" type="text" maxlength={NAME_MAX} value={shape.name} aria-label="{type === 'area' ? 'Area' : 'Line'} name"
									aria-invalid={!shape.name.trim()} oninput={(event) => change(patchShape(doc, shape.id, { name: event.currentTarget.value }), `name:${shape.id}`)}
								/>
								{#if type === 'area'}
									<select class="field" value={shape.kind} aria-label="Kind of {shape.name}" onchange={(event) => change(patchShape(doc, shape.id, { kind: event.currentTarget.value }))}>
										{#each stored.kinds ?? KINDS as kind (kind)}<option value={kind}>{KIND_WORDS[kind]?.label ?? kind}</option>{/each}
									</select>
								{:else}
									<span class="line-acts">
										{#if lineKinds}
											<select class="field" value={lineKind(shape)} aria-label="Kind of {shape.name}" onchange={(event) => { change(patchShape(doc, shape.id, { kind: event.currentTarget.value })); pickLine(shape.id); }}>
												{#each lineKinds as kind (kind)}<option value={kind}>{LINE_KIND_WORDS[kind]?.label ?? kind}</option>{/each}
											</select>
										{/if}
										<button class="btn sm" title="The tick on the picture points to {LINE_KIND_WORDS[lineKind(shape)].to}. This turns it to the other side of the line." onclick={() => { change(patchShape(doc, shape.id, { inside: flipped(shape.inside) })); pickLine(shape.id); }}>Flip inside</button>
									</span>
								{/if}
								<button class="btn sm quiet icon" aria-label="Delete {shape.name || 'this shape'}" onclick={() => remove(shape)}><Trash2 aria-hidden="true" /></button>
								<small>{describe(type, shape)}</small>
							</li>
						{/each}
					</ul>
					<!-- Under the list, not in the chosen row: a row that grew when chosen would move the others away from the pointer. -->
					{#if chosen}
						{@const words = LINE_KIND_WORDS[lineKind(chosen.shape)]}
						<p class="means" role="status">
							{#if chosen.type === 'area'}<i style:background={KIND_COLORS[chosen.shape.kind]}></i>{:else}{@render stroke(chosen.shape)}{/if}
							{#if chosen.type === 'area'}
								<span><strong>{chosen.shape.name}</strong> is a “{KIND_WORDS[chosen.shape.kind]?.label ?? chosen.shape.kind}” area. {KIND_WORDS[chosen.shape.kind]?.means}</span>
							{:else}
								<span><strong>{chosen.shape.name}</strong> is a “{words.label}” line. {words.means} <strong class="side">{words.inside}</strong> If the tick points the other way, press Flip inside.</span>
							{/if}
						</p>
					{/if}
				{:else if !drawing}
					<EmptyState
						icon={Shapes} title="No zones on {name} yet"
						text="Until there are some, events on this camera cannot say where a subject was, and an unidentified person is always notable."
						action="Draw an area" primary onaction={() => start('area')}
					/>
				{/if}
				<details class="help kinds">
					<summary>What each kind means</summary>
					<dl>
						{#each explained as row (row.type + row.kind)}
							<dt>
								{#if row.type === 'area'}<i style:background={KIND_COLORS[row.kind]} class:dashed={row.kind === 'ignore'}></i>{:else}{@render stroke(row)}{/if}
								{row.label}{#if row.type === 'line'}{' '}<small>line</small>{/if}
							</dt>
							<dd data-kind={row.kind}>
								{row.means}
								{#if row.told.length}
									<span class="told">The verdict is told: {#each row.told as sentence, i (sentence)}{i ? ' or ' : ''}<q>{sentence}</q>{/each}.</span>
								{/if}
							</dd>
						{/each}
					</dl>
					<p>An event describes each person, vehicle and animal by where the bottom of its box went. Where areas overlap, the smallest one counts. A line is crossed when that point passes over it: the tick on the picture points to the line’s inside.</p>
				</details>
				{#if stored.events > 0 && stored.revision > 0}
					<p class="stored">
						<span>{name} has {count(stored.events, 'stored event')}. {dirty ? 'Save before applying the shapes to them.' : 'They keep their tags until the saved shapes are applied to them.'}</span>
						<button class="btn sm" disabled={dirty || !!drawing || !!retag.camera} onclick={() => (asking = { kind: 'apply' })}>{applying ? 'Applying…' : 'Apply to stored events'}</button>
					</p>
				{/if}
			</div>
		</div>
	{/if}
</section>

<!-- A line's kind as its stroke: whole, long dashes or dots. -->
{#snippet stroke(line)}
	<svg class="stroke" viewBox="0 0 22 10" aria-hidden="true">
		<line x1="2" y1="5" x2="20" y2="5" stroke={LINE_COLOR} stroke-width="3" stroke-dasharray={lineKind(line) === 'doorway' ? '6 3' : lineKind(line) === 'passage' ? '0.1 5' : null} stroke-linecap={lineKind(line) === 'passage' ? 'round' : 'butt'} />
	</svg>
{/snippet}

{#if help}<Shortcuts view="zones" onclose={() => (help = false)} />{/if}

{#if asking?.kind === 'apply'}
	<ConfirmDialog
		danger={false} icon={Shapes} title="Apply the zones to {count(stored.events, 'stored event')}?"
		text="{name}'s stored events are tagged with the shapes as they were when each was analysed. Applying the saved shapes changes where each event says its subjects were. No video is read or changed."
		confirm="Apply to {count(stored.events, 'event')}" cancel="Not now" onconfirm={apply} oncancel={() => (asking = null)}
	/>
{:else if asking}
	<ConfirmDialog
		icon={Trash2} title={asking.kind === 'reload' ? 'Load the stored shapes?' : 'Leave without saving?'}
		text={asking.kind === 'reload'
			? `What you changed on ${name} since this page read its shapes is discarded.`
			: `The changes to ${name}'s zones are only on this page. Leaving discards them.`}
		{facts} confirm="Discard changes" cancel="Keep editing" onconfirm={discard} oncancel={() => (asking = null)}
	/>
{/if}

<style>
	.acts { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
	.saved { font-size: 12.5px; color: var(--muted); margin-inline: 6px 2px; white-space: nowrap; }
	.saved.unsaved { color: var(--amber); }
	/* Whether the tools fit beside the cameras would depend on the cameras' names, and change as they load. */
	.tight .acts { width: 100%; }
	.tight .acts .primary { margin-left: auto; }
	.tight .saved { flex: 1; text-align: right; }
	.sk-pic { display: grid; margin-bottom: 52px; }
	.sk-list { display: grid; align-content: start; gap: 10px; }
	.draw-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 14px; padding: 8px 10px 8px 14px; margin-bottom: 10px; border-radius: 12px; background: #201d33; border: 1px solid #3a3260; font-size: 13px; color: var(--secondary); }
	.draw-bar strong { color: var(--heading); font-weight: 600; }
	.draw-acts { display: flex; flex-wrap: wrap; gap: 6px; }
	.editor { display: grid; gap: 14px; min-width: 0; }
	.beside .editor { grid-template-columns: minmax(0, 1fr) 360px; align-items: start; gap: 18px; }
	.pic, .side { min-width: 0; }
	.source { display: inline-flex; align-items: center; gap: 7px; margin-left: auto; font-size: 12.5px; color: var(--secondary); min-width: 0; }
	.source select { min-height: 30px; padding-block: 3px; max-width: 220px; }
	.help { margin-top: 10px; font-size: 12.5px; line-height: 1.5; color: var(--muted); }
	.help summary { cursor: pointer; color: var(--accent); font-weight: 550; width: fit-content; padding-block: 4px; }
	.help p { margin-top: 6px; max-width: 75ch; }
	.help strong { color: var(--secondary); font-weight: 600; }
	.kinds dl { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 6px 12px; margin-top: 8px; }
	.kinds dt { display: flex; align-items: center; gap: 7px; color: var(--text); font-weight: 560; white-space: nowrap; }
	.kinds dt i, .swatch i { width: 10px; height: 10px; border-radius: 3px; flex: none; }
	.kinds dt { align-self: start; }
	/* Beside the picture and on a phone the list is narrow: each kind's name stands over what it means. */
	.stacked .kinds dl { grid-template-columns: minmax(0, 1fr); gap: 2px; }
	.stacked .kinds dt { white-space: normal; }
	.stacked .kinds dd { margin-bottom: 10px; }
	.kinds dt small { font-size: 11px; font-weight: 500; color: var(--muted); }
	.kinds dt i.dashed { background: transparent !important; border: 1.5px dashed #9aa0b4; }
	.told { display: block; margin-top: 2px; color: var(--secondary); }
	.told q { quotes: "“" "”"; color: var(--text); }
	.stroke { width: 22px; height: 10px; flex: none; }
	.means .stroke { margin-top: 5px; }
	.means .side { color: var(--text); }
	.line-acts { display: inline-flex; align-items: center; gap: 6px; min-width: 0; }
	.shapes { list-style: none; display: grid; gap: 2px; }
	.beside .shapes { max-height: min(62vh, 620px); overflow-y: auto; }
	/* Under the picture a shape is one line: name, kind, what it is, delete. Beside it and on a phone the small line goes below. */
	.shape { display: grid; grid-template-columns: auto minmax(120px, 280px) auto minmax(0, 1fr) auto; align-items: center; gap: 4px 8px; padding: 6px 6px 6px 4px; border-radius: 10px; border: 1px solid transparent; }
	.shape small { order: 1; }
	.shape > .btn.icon { order: 2; }
	.stacked .shape { grid-template-columns: auto minmax(0, 1fr) auto auto; gap: 4px 6px; }
	.stacked .shape small { grid-column: 2 / -1; order: 3; }
	/* A line has a kind and a flip: beside the picture and on a phone they take a row of their own. */
	.stacked .shape.line { grid-template-columns: auto minmax(0, 1fr) auto; }
	.stacked .shape.line > .btn.icon { order: 0; }
	.stacked .shape.line .line-acts { grid-column: 2 / -1; order: 1; }
	.stacked .shape.line small { order: 2; }
	.shape:hover { background: var(--hover); }
	.shape[data-picked] { background: var(--selected); border-color: var(--selected-edge); }
	.shape .name { min-width: 0; width: 100%; font-weight: 560; }
	.shape select { max-width: 124px; }
	.shape .line-acts select { max-width: 190px; min-width: 0; }
	.stacked .shape .line-acts select { flex: 1 1 auto; max-width: none; }
	.shape small { font-size: 12px; line-height: 1.45; color: var(--muted); min-width: 0; }
	.means { display: flex; gap: 9px; margin-top: 8px; padding: 9px 11px; border-radius: 10px; background: var(--well); font-size: 12.5px; line-height: 1.5; color: var(--secondary); }
	.means i { width: 10px; height: 10px; border-radius: 3px; flex: none; margin-top: 4px; }
	.means strong { color: var(--heading); font-weight: 600; }
	.swatch { width: 30px; height: 30px; display: grid; place-items: center; border-radius: 8px; flex: none; }
	.swatch:hover:enabled { background: var(--well); }
	.swatch i.dashed { background: transparent !important; border: 1.5px dashed #9aa0b4; }
	.stored { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 12px; margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--edge); font-size: 12.5px; line-height: 1.45; color: var(--muted); }
	.stored span { flex: 1 1 200px; }
	/* 44 px to the touch, on a phone and on a tablet. */
	@media (max-width: 640px), (hover: none) and (pointer: coarse) {
		.seg button { min-height: 44px; }
		.source select { min-height: 44px; }
		.swatch { width: 44px; height: 44px; }
		.help summary { line-height: 44px; padding-block: 0; }
		.shape .name { min-height: 44px; }
	}
	@media (max-width: 640px) {
		.acts { width: 100%; }
		.acts .primary { margin-left: auto; }
		.saved { flex: 1; text-align: right; }
		.source { margin-left: 0; width: 100%; }
		.source select { flex: 1; max-width: none; }
		.draw-acts { width: 100%; }
	}
</style>
