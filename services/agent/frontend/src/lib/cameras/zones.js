// Shapes drawn on a camera's picture: colours, words and the faint overlay.
// Points are relative to the picture (0..1), so one shape fits every size.

export const KINDS = ['property', 'street', 'driveway', 'door', 'other', 'ignore'];
export const KIND_COLORS = {
	property: '#63d76b',
	street: '#59aeff',
	driveway: '#ffb86b',
	door: '#ff7ad9',
	other: '#d7d9e0',
	ignore: '#9aa0b4'
};
export const LINE_COLOR = '#ffe14d';

// What a line is. Its kind says what lies on its inside, and so what
// crossing it means. The worker's zones answer lists the kinds it knows
// (`line_kinds`) and serves each kind's sentence (`words`).
export const LINE_KINDS = ['boundary', 'doorway', 'passage'];
/** A line from before there were kinds, or of a kind this page does not know, is a boundary. */
export const lineKind = (line) => (LINE_KINDS.includes(line?.kind) ? line.kind : 'boundary');
// Every kind is drawn in the line colour and told apart by its stroke: whole, long dashes, dots.
const LINE_DASH = { boundary: [], doorway: [10, 5], passage: [2, 6] };
export const lineDash = (line, scale = 1) => LINE_DASH[lineKind(line)].map((n) => n * scale);
/** The same stroke for an SVG line, or null for a whole one. */
export const lineDashes = (line) => lineDash(line).join(' ') || null;

// A short tick from the middle of a line segment towards the line's inside,
// in pixels. Right and left are as seen walking from a to b in the picture.
export function insideMark(a, b, inside, w, h, length = 14) {
	const ax = a[0] * w, ay = a[1] * h, bx = b[0] * w, by = b[1] * h;
	const dx = bx - ax, dy = by - ay;
	const size = Math.hypot(dx, dy) || 1;
	const sign = inside === 'right' ? 1 : -1;
	const mx = (ax + bx) / 2, my = (ay + by) / 2;
	return [mx, my, mx + (sign * -dy * length) / size, my + (sign * dx * length) / size];
}

export function centre(points) {
	return [
		points.reduce((sum, p) => sum + p[0], 0) / points.length,
		points.reduce((sum, p) => sum + p[1], 0) / points.length
	];
}

// Faint areas and lines over a video. Nothing is hidden by them.
export function drawZones(ctx, shapes, w, h) {
	ctx.save();
	ctx.font = '600 11px system-ui';
	ctx.lineWidth = 1.5;
	const trace = (points, close) => {
		ctx.beginPath();
		points.forEach((p, i) => (i ? ctx.lineTo(p[0] * w, p[1] * h) : ctx.moveTo(p[0] * w, p[1] * h)));
		if (close) ctx.closePath();
	};
	for (const area of shapes.areas ?? []) {
		const color = KIND_COLORS[area.kind] ?? '#fff';
		trace(area.points, true);
		ctx.setLineDash(area.kind === 'ignore' ? [4, 4] : []);
		ctx.globalAlpha = 0.07;
		ctx.fillStyle = color;
		ctx.fill();
		ctx.globalAlpha = 0.5;
		ctx.strokeStyle = color;
		ctx.stroke();
		const [x, y] = centre(area.points);
		ctx.globalAlpha = 0.75;
		ctx.fillStyle = color;
		ctx.textAlign = 'center';
		ctx.fillText(area.name, x * w, y * h);
	}
	ctx.setLineDash([]);
	for (const line of shapes.lines ?? []) {
		trace(line.points, false);
		ctx.globalAlpha = 0.6;
		ctx.strokeStyle = LINE_COLOR;
		ctx.setLineDash(lineDash(line, 0.6));
		ctx.stroke();
		ctx.setLineDash([]);
		ctx.beginPath();
		for (let i = 0; i + 1 < line.points.length; i++) {
			const [x0, y0, x1, y1] = insideMark(line.points[i], line.points[i + 1], line.inside, w, h, 9);
			ctx.moveTo(x0, y0);
			ctx.lineTo(x1, y1);
		}
		ctx.stroke();
		ctx.globalAlpha = 0.75;
		ctx.fillStyle = LINE_COLOR;
		ctx.textAlign = 'left';
		ctx.fillText(line.name, line.points[0][0] * w + 4, line.points[0][1] * h - 5);
	}
	ctx.restore();
}

// --- The editor ---------------------------------------------------------------
// A drawing is `{ areas, lines }` as the worker stores it. Every change makes
// a new drawing, so that each one can be undone. No framework and no DOM.

export const LEAST = { area: 3, line: 2 };
export const MOST = { area: 40, line: 20 };
export const MOST_SHAPES = { area: 24, line: 12 };
export const NAME_MAX = 40;

/** What each kind of area means for an event, in plain words. */
export const KIND_WORDS = {
	property: { label: 'Property', means: 'Your own ground: a lawn, a path, a yard. Events say “on the property”.' },
	street: { label: 'Street', means: 'The road or the pavement. Somebody who only passes here is not worth a look.' },
	driveway: { label: 'Driveway', means: 'Where vehicles arrive and park. Events say “on the driveway”.' },
	door: { label: 'Door', means: 'The doorstep or the porch. Events say “at the door”, the most telling place.' },
	other: { label: 'Other', means: 'Any other place worth naming, such as a gate or a shed. Events say “in a marked area”.' },
	ignore: { label: 'Ignore', means: 'A place where movement never matters, such as a flag or a neighbour’s tree. A subject that stays inside is left out of the counts. Nothing is hidden: video and analysis stay complete.' }
};
/**
 * What each kind of line is for, and what lies on its inside. `side` is the
 * word beside the tick on the picture, `to` the same in a sentence and
 * `inside` the sentence about it.
 */
export const LINE_KIND_WORDS = {
	boundary: {
		label: 'Boundary', side: 'property side', to: 'the property side',
		means: 'An edge of your property: a fence, a kerb, the mouth of the driveway. Crossing it is coming onto the property or leaving it.',
		inside: 'The inside is the property side: the tick points onto your ground.'
	},
	doorway: {
		label: 'Doorway', side: 'house side', to: 'the house side',
		means: 'Right in front of a door of the house, a step or two out and wider than the door. Somebody first seen behind it who walks out across it came from inside the house, so they are no concern by themselves.',
		inside: 'The inside is the house side: the tick points at the door.'
	},
	passage: {
		label: 'Way in from elsewhere', side: 'this view', to: 'this view',
		means: 'Where a way from another part of your property reaches this picture: the edge where somebody from the back door appears, or where the path along the house arrives. Crossing it is coming into view or going out of view, never coming onto the property.',
		inside: 'The inside is this camera’s view: the tick points into the picture, away from where they come from.'
	}
};
/** "Boundary", "Doorway", "Way in from elsewhere". */
export const lineLabel = (line) => LINE_KIND_WORDS[lineKind(line)].label;

/**
 * The rows of "What each kind means": every kind of area and of line, what
 * it is for, and the sentences a verdict is told about it. The sentences are
 * the worker's own (`words` of its zones answer), so this page has none to
 * keep in step. Without them a row has no examples.
 * @param {any} words  { areas: { kind: [sentence] }, lines: { kind: { onto, off } } }
 */
export function kindRows(words, kinds = KINDS, lineKinds = LINE_KINDS) {
	const areas = kinds.map((kind) => ({
		type: 'area', kind, label: KIND_WORDS[kind]?.label ?? kind, means: KIND_WORDS[kind]?.means ?? '',
		told: [...(words?.areas?.[kind] ?? [])]
	}));
	const lines = lineKinds.filter((kind) => LINE_KIND_WORDS[kind]).map((kind) => ({
		type: 'line', kind, label: LINE_KIND_WORDS[kind].label, means: `${LINE_KIND_WORDS[kind].means} ${LINE_KIND_WORDS[kind].inside}`,
		// Outwards first for a doorway, inwards first for the other two: the way it usually happens.
		told: (kind === 'doorway' ? ['off', 'onto'] : ['onto', 'off']).map((way) => words?.lines?.[kind]?.[way]).filter(Boolean)
	}));
	return [...areas, ...lines];
}

export const round = (value) => Math.round(Math.min(1, Math.max(0, value)) * 10000) / 10000;
export const newId = () => Math.random().toString(36).slice(2, 10).padEnd(8, '0');
const copy = (value) => JSON.parse(JSON.stringify(value));

/** Only what is stored: the shapes, without the revision and the counts around them. Every line has its kind. */
export const drawingOf = (shapes) => ({
	areas: copy(shapes?.areas ?? []),
	lines: copy(shapes?.lines ?? []).map((line) => ({ ...line, kind: lineKind(line) }))
});
export const same = (a, b) => JSON.stringify([a.areas, a.lines]) === JSON.stringify([b.areas, b.lines]);

/** A shape by its id: `{ type, shape, index }`, or null. */
export function find(doc, id) {
	for (const [type, list] of [['area', doc.areas], ['line', doc.lines]]) {
		const index = list.findIndex((shape) => shape.id === id);
		if (index >= 0) return { type, shape: list[index], index };
	}
	return null;
}

/** "area · 4 corners", "line · 2 points · the tick points to the house side". */
export const describe = (type, shape) =>
	type === 'area' ? `area · ${shape.points.length} corners` : `line · ${shape.points.length} points · the tick points to ${LINE_KIND_WORDS[lineKind(shape)].to}`;

/** A polygon's size as a part of the picture. Small areas are drawn over large ones, as the worker lets the smallest win. */
export function sizeOf(points) {
	let sum = 0;
	for (let i = 0; i < points.length; i++) {
		const a = points[i], b = points[(i + 1) % points.length];
		sum += a[0] * b[1] - b[0] * a[1];
	}
	return Math.abs(sum) / 2;
}

function freeName(doc, word) {
	const taken = new Set([...doc.areas, ...doc.lines].map((shape) => shape.name));
	for (let n = (word === 'Area' ? doc.areas : doc.lines).length + 1; ; n++) if (!taken.has(`${word} ${n}`)) return `${word} ${n}`;
}

/** Whether one more area or line fits. The worker takes 24 areas and 12 lines. */
export const room = (doc, type) => (type === 'area' ? doc.areas : doc.lines).length < MOST_SHAPES[type];

/** A drawn shape joins the drawing. Returns `{ doc, id }`, or null for too few points. */
export function addShape(doc, type, points, id = newId()) {
	if (points.length < LEAST[type] || !room(doc, type)) return null;
	const next = copy(doc);
	const drawn = points.slice(0, MOST[type]).map((p) => [round(p[0]), round(p[1])]);
	if (type === 'area') next.areas.push({ id, name: freeName(doc, 'Area'), kind: 'property', points: drawn });
	else next.lines.push({ id, name: freeName(doc, 'Line'), kind: 'boundary', inside: 'left', points: drawn });
	return { doc: next, id };
}

function edit(doc, id, change) {
	const next = copy(doc);
	const found = find(next, id);
	if (!found || change(found.shape, found.type) === false) return doc;
	return next;
}

export const movePoint = (doc, id, index, point) =>
	edit(doc, id, (shape) => (shape.points[index] ? void (shape.points[index] = [round(point[0]), round(point[1])]) : false));

/** A new corner half way between corner `index` and the next. */
export const insertPoint = (doc, id, index) =>
	edit(doc, id, (shape, type) => {
		if (shape.points.length >= MOST[type]) return false;
		const a = shape.points[index], b = shape.points[(index + 1) % shape.points.length];
		shape.points.splice(index + 1, 0, [round((a[0] + b[0]) / 2), round((a[1] + b[1]) / 2)]);
	});

/** Remove a corner, unless the shape would have too few. */
export const removePoint = (doc, id, index) =>
	edit(doc, id, (shape, type) => (shape.points.length > LEAST[type] ? void shape.points.splice(index, 1) : false));

/** Rename, change the kind, or flip a line's inside: `patch` holds the new values. */
export const patchShape = (doc, id, patch) => edit(doc, id, (shape) => void Object.assign(shape, patch));

export const flipped = (inside) => (inside === 'left' ? 'right' : 'left');

/** Take a shape out. Returns `{ doc, removed }`; `removed` puts it back with restoreShape. */
export function removeShape(doc, id) {
	const found = find(doc, id);
	if (!found) return { doc, removed: null };
	const next = copy(doc);
	(found.type === 'area' ? next.areas : next.lines).splice(found.index, 1);
	return { doc: next, removed: { type: found.type, index: found.index, shape: copy(found.shape) } };
}

/** Put a removed shape back where it was, unless it is there again. */
export function restoreShape(doc, removed) {
	if (!removed || find(doc, removed.shape.id)) return doc;
	const next = copy(doc);
	const list = removed.type === 'area' ? next.areas : next.lines;
	list.splice(Math.min(removed.index, list.length), 0, copy(removed.shape));
	return next;
}

/** Why the drawing cannot be saved as it is, or ''. The worker checks the rest. */
export function problem(doc) {
	const shapes = [...doc.areas, ...doc.lines];
	if (shapes.some((shape) => !shape.name.trim())) return 'Every shape needs a name.';
	if (shapes.some((shape) => shape.name.trim().length > NAME_MAX)) return `A name is at most ${NAME_MAX} characters.`;
	return '';
}

/** What differs from the stored shapes, for the question asked before leaving. */
export function changes(stored, doc) {
	const before = new Map([...stored.areas, ...stored.lines].map((shape) => [shape.id, JSON.stringify(shape)]));
	const now = [...doc.areas, ...doc.lines];
	const added = now.filter((shape) => !before.has(shape.id)).length;
	const changed = now.filter((shape) => before.has(shape.id) && before.get(shape.id) !== JSON.stringify(shape)).length;
	const ids = new Set(now.map((shape) => shape.id));
	const removed = [...before.keys()].filter((id) => !ids.has(id)).length;
	return { added, changed, removed };
}

// Undo and redo. `tag` joins the steps of one gesture (a drag, typing a name,
// nudging one corner with the arrow keys) into one step.
const DEEPEST = 100;
export const history = (doc) => ({ past: [], now: doc, next: [], tag: '' });
export function record(h, doc, tag = '') {
	if (doc === h.now || same(doc, h.now)) return h;
	if (tag && tag === h.tag) return { ...h, now: doc, next: [] };
	return { past: [...h.past, h.now].slice(-DEEPEST), now: doc, next: [], tag };
}
export const undo = (h) => (h.past.length ? { past: h.past.slice(0, -1), now: h.past.at(-1), next: [h.now, ...h.next], tag: '' } : h);
export const redo = (h) => (h.next.length ? { past: [...h.past, h.now], now: h.next[0], next: h.next.slice(1), tag: '' } : h);

/**
 * Where an event's moving subjects walked: the bottom middle of each box,
 * which is the point the worker tests against the shapes. One entry per
 * subject, `pieces` per track (a subject can be joined from several).
 * @param {any} subjects  From subjects.js subjectsOf(): each with `rows`.
 * @returns {{ id: string, label: string, pieces: number[][][] }[]}
 */
export function pathsOf(subjects) {
	return (subjects ?? [])
		.filter((subject) => !subject.static)
		.map((subject) => ({
			id: subject.id,
			label: subject.label,
			pieces: subject.rows
				.map((row) => (row.points ?? []).map((p) => [(p.box[0] + p.box[2]) / 2, p.box[3]]))
				.filter((piece) => piece.length > 1)
		}))
		.filter((path) => path.pieces.length);
}

/** The pan that brings a point of the picture into sight, `margin` pixels from the viewport's edge. Unchanged when it is. */
export function reveal(view, pan, point, margin = 30) {
	const x = pan.px + point[0] * view.sw, y = pan.py + point[1] * view.sh;
	const mx = Math.min(margin, view.vw / 3), my = Math.min(margin, view.vh / 3);
	const px = x < mx ? pan.px + (mx - x) : x > view.vw - mx ? pan.px - (x - (view.vw - mx)) : pan.px;
	const py = y < my ? pan.py + (my - y) : y > view.vh - my ? pan.py - (y - (view.vh - my)) : pan.py;
	return {
		px: view.sw <= view.vw ? (view.vw - view.sw) / 2 : Math.min(0, Math.max(view.vw - view.sw, px)),
		py: view.sh <= view.vh ? (view.vh - view.sh) / 2 : Math.min(0, Math.max(view.vh - view.sh, py))
	};
}

/** A step of the arrow keys, as a part of the picture: fine with Alt, coarse with Shift. */
export const nudge = (key, { shift = false, alt = false } = {}) => {
	const step = alt ? 0.001 : shift ? 0.025 : 0.005;
	return { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[key] ?? null;
};
