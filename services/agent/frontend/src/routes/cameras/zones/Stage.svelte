<script>
	// The picture of one camera with its shapes drawn over it. The picture can
	// be larger than its viewport (zoom, or "Fill" on a narrow screen) and is
	// then moved by dragging. A point of the picture is on screen at
	// pan + point * the picture's size, as in the player (lib/cameras/player.js).
	// Every change is handed to the page as a whole new drawing.
	import { tick, untrack } from 'svelte';
	import Minus from '@lucide/svelte/icons/minus';
	import Plus from '@lucide/svelte/icons/plus';
	import { COLORS } from '$lib/cameras/overlay.js';
	import { clamp, clampPan, frame, panTo, recentre, toPicture, zoomAbout, zoomWords } from '$lib/cameras/player.js';
	import { typing } from '$lib/cameras/shortcuts.js';
	import {
		KIND_COLORS, LEAST, LINE_COLOR, LINE_KIND_WORDS, MOST, centre, find, insertPoint, insideMark, lineDashes, lineKind, movePoint, nudge, removePoint,
		reveal, round, sizeOf
	} from '$lib/cameras/zones.js';

	let {
		doc, // { areas, lines }
		selected = $bindable(''), // a shape's id
		drawing = $bindable(null), // { type: 'area' | 'line', points } while a shape is being drawn
		src,
		ratio, // the picture's width over its height
		label, // the camera's name
		narrow = false,
		paths = [], // where an event's subjects walked (zones.js pathsOf)
		onedit, // (doc, tag) => void
		onfinish, // () => void: the shape being drawn is complete
		tools // more controls for the row under the picture
	} = $props();

	const ZOOM_MAX = 6;
	const KNOB = 12; // a corner is 24 px across,
	const REACH = 22; // and 44 px to the touch

	let svg = $state(null);
	let width = $state(0);
	let screen = $state(800);
	let mode = $state(untrack(() => (narrow ? 'fill' : 'whole')));
	let zoom = $state(1);
	let pan = $state({ px: 0, py: 0 });
	let cursor = $state(null); // the keyboard's point while drawing
	let grabbed = $state(false);

	// How tall the viewport may be: most of the screen on a desk, a part of the width on a phone.
	const tall = $derived(narrow ? clamp(width * 0.62, 200, 340) : clamp(width / ratio, 160, Math.max(160, screen - 300)));
	const view = $derived(frame({ vw: width, tall, ratio, mode, zoom }));
	// "Whole" and "Fill" differ only where the picture is flatter than the room it has.
	const twoModes = $derived(width > 0 && width / ratio < tall - 1);

	let before = { vw: 0, vh: 0, sw: 0, sh: 0 };
	let anchor = null; // the point of the viewport that stays put through the next change of size
	$effect(() => {
		const next = view;
		untrack(() => {
			pan = anchor ? zoomAbout(before, pan, next, anchor[0], anchor[1])
				: before.sw ? recentre(before, pan, next)
				: clampPan(next, (next.vw - next.sw) / 2, (next.vh - next.sh) / 2);
			anchor = null;
			before = next;
		});
	});

	function zoomTo(value, cx = view.vw / 2, cy = view.vh / 2) {
		const next = clamp(value, 1, ZOOM_MAX);
		if (next === zoom) return;
		anchor = [cx, cy];
		zoom = next;
	}
	const step = (by) => zoomTo(Math.round((zoom + by) * 2) / 2);
	function setMode(next) {
		mode = next;
		zoom = 1;
	}

	const X = (x) => pan.px + x * view.sw;
	const Y = (y) => pan.py + y * view.sh;
	const px = (points) => points.map((p) => `${X(p[0])},${Y(p[1])}`).join(' ');
	const pct = (v) => `${Math.round(v * 100)}%`;
	// Large areas first, so that a small one inside a large one can be pressed.
	const areas = $derived([...doc.areas].sort((a, b) => sizeOf(b.points) - sizeOf(a.points)));
	const chosen = $derived(drawing ? null : find(doc, selected));

	// A shape chosen in the list is brought into sight when a corner of it is outside the viewport.
	$effect(() => {
		const id = selected;
		untrack(() => {
			const shape = id && view.sw ? find(doc, id)?.shape : null;
			if (!shape) return;
			const xs = shape.points.map((p) => p[0]), ys = shape.points.map((p) => p[1]);
			const seen = xs.every((x) => X(x) >= 0 && X(x) <= view.vw) && ys.every((y) => Y(y) >= 0 && Y(y) <= view.vh);
			if (!seen) pan = panTo(view, (Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2);
		});
	});

	// --- Pointer: a corner, the picture, or two fingers ---------------------
	const pointers = new Map();
	let gesture = null;
	let gestures = 0;
	let pressed = null; // the last corner pressed, to tell a double press

	function local(event) {
		const box = svg.getBoundingClientRect();
		return [event.clientX - box.left, event.clientY - box.top];
	}
	const spread = () => {
		const [a, b] = [...pointers.values()];
		return { dist: Math.hypot(a[0] - b[0], a[1] - b[1]) || 1, cx: (a[0] + b[0]) / 2, cy: (a[1] + b[1]) / 2 };
	};

	function down(event) {
		if (event.button > 0) return;
		// A first finger or the mouse: nothing else can still be down.
		if (event.isPrimary) pointers.clear();
		const [x, y] = local(event);
		pointers.set(event.pointerId, [x, y]);
		svg.setPointerCapture?.(event.pointerId);
		if (pointers.size === 2) {
			gesture = { kind: 'pinch', dist: spread().dist, zoom };
			grabbed = false;
			return;
		}
		if (pointers.size > 2) return;
		const part = event.target.closest?.('[data-part]');
		const what = drawing ? '' : part?.dataset.part;
		if (what === 'handle' || what === 'mid') {
			const id = part.dataset.id;
			let index = Number(part.dataset.index);
			const tag = `drag:${++gestures}`;
			selected = id;
			if (what === 'mid') {
				onedit(insertPoint(doc, id, index), tag);
				index += 1;
			}
			gesture = { kind: 'point', id, index, tag, moved: what === 'mid', fresh: what === 'mid' };
			grabbed = true;
		} else {
			gesture = { kind: 'pan', x, y, px: pan.px, py: pan.py, moved: false, shape: what === 'shape' ? part.dataset.id : '' };
		}
	}

	function move(event) {
		if (!pointers.has(event.pointerId)) return;
		const [x, y] = local(event);
		pointers.set(event.pointerId, [x, y]);
		if (gesture?.kind === 'pinch') {
			if (pointers.size < 2) return;
			const now = spread();
			zoomTo(gesture.zoom * (now.dist / gesture.dist), now.cx, now.cy);
		} else if (gesture?.kind === 'point') {
			gesture.moved = true;
			onedit(movePoint(doc, gesture.id, gesture.index, toPicture(view, pan, x, y)), gesture.tag);
		} else if (gesture?.kind === 'pan') {
			if (!gesture.moved && Math.hypot(x - gesture.x, y - gesture.y) < 6) return;
			gesture.moved = true;
			grabbed = true;
			pan = clampPan(view, gesture.px + x - gesture.x, gesture.py + y - gesture.y);
		}
	}

	function up(event) {
		if (!pointers.delete(event.pointerId)) return;
		const done = gesture;
		if (done?.kind === 'pinch') {
			if (pointers.size < 2) gesture = null;
			return;
		}
		gesture = null;
		grabbed = false;
		if (!done || event.type === 'pointercancel') return;
		if (done.kind === 'pan' && !done.moved) {
			if (drawing) addPoint(toPicture(view, pan, done.x, done.y));
			else selected = done.shape;
		} else if (done.kind === 'point' && !done.fresh) {
			// Two quick presses on one corner remove it.
			const again = !done.moved && pressed?.id === done.id && pressed.index === done.index && Date.now() - pressed.at < 400;
			pressed = done.moved || again ? null : { id: done.id, index: done.index, at: Date.now() };
			if (again) onedit(removePoint(doc, done.id, done.index));
		}
	}

	// Ctrl and the wheel (a pinch on a trackpad) zoom about the pointer. The
	// listener must be able to stop the browser's own zoom.
	$effect(() => {
		const element = svg;
		if (!element) return;
		const wheel = (event) => {
			if (!event.ctrlKey && !event.metaKey) return;
			event.preventDefault();
			const [x, y] = local(event);
			zoomTo(zoom * Math.exp(-event.deltaY * 0.0022), x, y);
		};
		element.addEventListener('wheel', wheel, { passive: false });
		return () => element.removeEventListener('wheel', wheel);
	});

	// --- Drawing -------------------------------------------------------------
	function addPoint(at) {
		const point = [round(at[0]), round(at[1])];
		const first = drawing.points[0];
		// A press on the first corner closes an area.
		if (drawing.type === 'area' && drawing.points.length >= LEAST.area &&
			Math.hypot((point[0] - first[0]) * view.sw, (point[1] - first[1]) * view.sh) < 14) return onfinish();
		if (drawing.points.length < MOST[drawing.type]) drawing = { ...drawing, points: [...drawing.points, point] };
	}

	$effect(() => {
		if (!drawing) cursor = null;
	});

	// --- Keys ----------------------------------------------------------------
	// A corner that has the focus: the arrows move it, Delete removes it,
	// Insert (or n) adds one after it.
	function cornerKeys(event, shape, index) {
		const by = nudge(event.key, { shift: event.shiftKey, alt: event.altKey });
		const refocus = async (to) => {
			await tick();
			svg?.querySelector(`[data-part=handle][data-index="${to}"]`)?.focus({ preventScroll: true });
		};
		if (by) {
			const point = [round(shape.points[index][0] + by[0]), round(shape.points[index][1] + by[1])];
			onedit(movePoint(doc, shape.id, index, point), `nudge:${shape.id}:${index}`);
			pan = reveal(view, pan, point);
		} else if (event.key === 'Delete' || event.key === 'Backspace') {
			onedit(removePoint(doc, shape.id, index));
			refocus(Math.max(0, index - 1));
		} else if (event.key === 'Insert' || event.key === 'n') {
			if (index + 1 >= shape.points.length && chosen?.type === 'line') return;
			onedit(insertPoint(doc, shape.id, index));
			refocus(index + 1);
		} else return;
		event.preventDefault();
		event.stopPropagation();
	}

	function keys(event) {
		if (event.defaultPrevented || event.ctrlKey || event.metaKey || typing(event)) return;
		const onButton = !!event.target.closest?.('button, a, summary');
		if (drawing) {
			const by = nudge(event.key, { shift: event.shiftKey, alt: event.altKey });
			if (by) {
				const from = cursor ?? toPicture(view, pan, view.vw / 2, view.vh / 2);
				cursor = [round(from[0] + by[0]), round(from[1] + by[1])];
				pan = reveal(view, pan, cursor);
			} else if (event.key === ' ' && cursor && !onButton) addPoint(cursor);
			else if (event.key === 'Enter' && !onButton) onfinish();
			else if (event.key === 'Escape') drawing = null;
			else if (event.key === 'Backspace') drawing = { ...drawing, points: drawing.points.slice(0, -1) };
			else return zoomKeys(event);
			event.preventDefault();
			return;
		}
		if (event.key === 'Escape' && selected) {
			selected = '';
			event.preventDefault();
			return;
		}
		zoomKeys(event);
	}

	function zoomKeys(event) {
		if (event.key === '+' || event.key === '=') step(0.5);
		else if (event.key === '-') step(-0.5);
		else if (event.key === '0') zoomTo(1);
		else return;
		event.preventDefault();
	}
</script>

<svelte:window onkeydown={keys} bind:innerHeight={screen} />

<div class="stage-wrap">
	<div
		class="stage" class:drawing={!!drawing} class:grabbed class:locked={!!drawing || !!selected || view.sh > view.vh + 1}
		bind:clientWidth={width} style:height="{view.vh}px"
	>
		<img
			{src} alt="{label}: the picture to draw on" draggable="false"
			style:width="{view.sw}px" style:height="{view.sh}px" style:transform="translate({pan.px}px, {pan.py}px)"
		/>
		<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
		<svg
			bind:this={svg} role="application" aria-label="Shapes on {label}'s picture"
			onpointerdown={down} onpointermove={move} onpointerup={up} onpointercancel={up} onlostpointercapture={up}
		>
			{#each paths as path (path.id)}
				{#each path.pieces as piece, i (i)}
					<polyline class="trail" points={px(piece)} stroke={COLORS[path.label] ?? '#fff'} />
				{/each}
				<circle class="trail-start" cx={X(path.pieces[0][0][0])} cy={Y(path.pieces[0][0][1])} r="4" fill={COLORS[path.label] ?? '#fff'} />
			{/each}
			{#each areas as area (area.id)}
				{@const color = KIND_COLORS[area.kind] ?? '#fff'}
				{@const mid = centre(area.points)}
				<polygon
					data-part="shape" data-id={area.id} points={px(area.points)} fill={color} fill-opacity={selected === area.id ? 0.28 : 0.12}
					stroke={color} stroke-width={selected === area.id ? 3 : 2} stroke-dasharray={area.kind === 'ignore' ? '6 5' : null}
				/>
				<text x={X(mid[0])} y={Y(mid[1]) + 4} fill={color} text-anchor="middle">{area.name}</text>
			{/each}
			{#each doc.lines as line (line.id)}
				<polyline class="reach" data-part="shape" data-id={line.id} points={px(line.points)} />
				<!-- The kind is the stroke: a boundary whole, a doorway in long dashes, a passage in dots. -->
				<polyline
					data-part="shape" data-id={line.id} data-kind={lineKind(line)} points={px(line.points)} fill="none" stroke={LINE_COLOR}
					stroke-width={selected === line.id ? 4 : 3} stroke-dasharray={lineDashes(line)} stroke-linecap={lineKind(line) === 'passage' ? 'round' : 'butt'}
				/>
				{#each line.points.slice(0, -1) as point, i (i)}
					{@const mark = insideMark(point, line.points[i + 1], line.inside, view.sw, view.sh, 18)}
					<line class="tick" x1={pan.px + mark[0]} y1={pan.py + mark[1]} x2={pan.px + mark[2]} y2={pan.py + mark[3]} stroke={LINE_COLOR} />
					<!-- What lies on the inside of a line of this kind: the property, the house or this view. -->
					{#if i === 0}<text class="side" x={pan.px + mark[2]} y={pan.py + mark[3]} fill={LINE_COLOR} text-anchor="middle" dy={mark[3] > mark[1] ? 13 : -5}>{LINE_KIND_WORDS[lineKind(line)].side}</text>{/if}
				{/each}
				<text x={Math.max(6, X(line.points[0][0]) + 6)} y={Y(line.points[0][1]) - 8} fill={LINE_COLOR}>{line.name}</text>
			{/each}
			{#if chosen}
				{@const shape = chosen.shape}
				{@const closed = chosen.type === 'area'}
				{#each shape.points as point, i (i)}
					{#if closed || i + 1 < shape.points.length}
						{@const next = shape.points[(i + 1) % shape.points.length]}
						{#if Math.hypot((next[0] - point[0]) * view.sw, (next[1] - point[1]) * view.sh) >= 64 && shape.points.length < MOST[chosen.type]}
							<g class="mid" data-part="mid" data-id={shape.id} data-index={i} transform="translate({X((point[0] + next[0]) / 2)} {Y((point[1] + next[1]) / 2)})">
								<circle class="hit" r="16" /><circle class="knob" r="6" />
								<title>Drag to add a corner here</title>
							</g>
						{/if}
					{/if}
				{/each}
				{#each shape.points as point, i (i)}
					<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
					<g
						class="handle" data-part="handle" data-id={shape.id} data-index={i} role="button" tabindex="0"
						aria-label="Corner {i + 1} of {shape.points.length} of {shape.name}, {pct(point[0])} across and {pct(point[1])} down"
						transform="translate({X(point[0])} {Y(point[1])})" onkeydown={(event) => cornerKeys(event, shape, i)}
					>
						<circle class="hit" r={REACH} /><circle class="knob" r={KNOB} />
					</g>
				{/each}
			{/if}
			{#if drawing}
				{#if drawing.type === 'area' && drawing.points.length > 2}
					<polygon points={px(drawing.points)} fill="#fff" fill-opacity="0.12" stroke="none" />
				{/if}
				<polyline points={px(cursor ? [...drawing.points, cursor] : drawing.points)} fill="none" stroke="#fff" stroke-width="2" stroke-dasharray="5 4" />
				{#each drawing.points as point, i (i)}
					<circle class="drawn" cx={X(point[0])} cy={Y(point[1])} r={i === 0 && drawing.type === 'area' ? 10 : 6} />
				{/each}
				{#if cursor}
					<g class="cursor" transform="translate({X(cursor[0])} {Y(cursor[1])})"><circle r="9" /><path d="M-15 0H15M0 -15V15" /></g>
				{/if}
			{/if}
		</svg>
		<span class="burn">{label}</span>
	</div>
	<div class="stage-tools">
		<span class="zoom" role="group" aria-label="Zoom">
			<button class="toggle icon" aria-label="Zoom out" disabled={zoom <= 1} onclick={() => step(-0.5)}><Minus aria-hidden="true" /></button>
			<span class="num" role="status" aria-label="Zoom, {zoomWords(zoom)}">{zoomWords(zoom)}</span>
			<button class="toggle icon" aria-label="Zoom in" disabled={zoom >= ZOOM_MAX} onclick={() => step(0.5)}><Plus aria-hidden="true" /></button>
		</span>
		{#if twoModes}
			<span class="seg" role="group" aria-label="How the picture is shown">
				<button aria-pressed={mode === 'whole'} onclick={() => setMode('whole')}>Whole</button>
				<button aria-pressed={mode === 'fill'} onclick={() => setMode('fill')}>Fill</button>
			</span>
		{/if}
		{@render tools?.()}
	</div>
</div>

<style>
	.stage-wrap { min-width: 0; }
	.stage { position: relative; overflow: hidden; border-radius: var(--radius-control); background: #05060a; border: 1px solid var(--edge); user-select: none; -webkit-user-select: none; line-height: 0; min-height: 60px; }
	.stage img { position: absolute; left: 0; top: 0; max-width: none; transform-origin: 0 0; }
	.stage svg { position: absolute; inset: 0; width: 100%; height: 100%; touch-action: pan-y; cursor: grab; outline: none; }
	.stage.locked svg { touch-action: none; }
	.stage.drawing svg { cursor: crosshair; }
	.stage.grabbed svg { cursor: grabbing; }
	svg text { font: 600 12px "DM Sans Variable", system-ui, sans-serif; paint-order: stroke; stroke: #10121c; stroke-width: 3px; pointer-events: none; }
	polygon[data-part], polyline[data-part] { cursor: pointer; }
	.reach { fill: none; stroke: transparent; stroke-width: 22; }
	.tick { stroke-width: 2; pointer-events: none; }
	.trail { fill: none; stroke-width: 3; stroke-dasharray: 1 8; stroke-linecap: round; pointer-events: none; }
	.trail-start { stroke: #10121c; stroke-width: 1.5; pointer-events: none; }
	.hit { fill: transparent; }
	.handle { cursor: grab; outline: none; }
	.handle .knob { fill: #fff; stroke: #10121c; stroke-width: 2.5; }
	.handle:focus-visible .knob { fill: var(--accent); stroke: #fff; stroke-width: 3; }
	.mid { cursor: copy; }
	.mid .knob { fill: #10121c; stroke: #fff; stroke-width: 1.5; opacity: .9; }
	.drawn { fill: #fff; stroke: #10121c; stroke-width: 2; pointer-events: none; }
	.cursor { pointer-events: none; fill: none; stroke: #fff; stroke-width: 2; }
	.cursor circle { stroke: var(--accent); }
	.burn { position: absolute; left: 8px; top: 8px; font: 600 11px/1 ui-monospace, monospace; letter-spacing: .5px; color: #fff; text-shadow: 0 1px 2px #000, 0 0 6px #000; pointer-events: none; }
	.stage-tools { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; margin-top: 10px; }
	.zoom { display: inline-flex; align-items: center; gap: 6px; }
	.zoom .num { min-width: 34px; text-align: center; font-size: 12.5px; color: var(--secondary); }
	@media (max-width: 640px) {
		.seg button { min-height: 44px; }
	}
</style>
