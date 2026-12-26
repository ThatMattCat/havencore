// The Zones editor's plain logic: changes that can be undone, what differs
// from the stored shapes, an event's paths, keeping a point in sight.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
	KINDS, KIND_WORDS, LEAST, LINE_KINDS, LINE_KIND_WORDS, MOST_SHAPES, addShape, changes, describe, drawingOf, find, flipped, history, insertPoint,
	kindRows, lineDash, lineDashes, lineKind, lineLabel, movePoint, nudge,
	patchShape, pathsOf, problem, record, redo, removePoint, removeShape, restoreShape, reveal, room, same, sizeOf, undo
} from '../src/lib/cameras/zones.js';
import { GROUPS, PLACE_WORDS } from '../src/lib/cameras/list.js';
import { wording, zones } from './fixtures-cameras.js';

const stored = () => drawingOf(zones.porch);

test('a drawing is only the stored shapes, and edits never touch the one they started from', () => {
	const doc = stored();
	assert.deepEqual(Object.keys(doc), ['areas', 'lines']);
	const moved = movePoint(doc, 'a1street', 0, [0.123456, 1.4]);
	assert.deepEqual(moved.areas[0].points[0], [0.1235, 1], 'rounded to four places and kept inside the picture');
	assert.deepEqual(doc.areas[0].points[0], [0, 0.05], 'the drawing before is unchanged');
	assert.ok(same(doc, stored()));
	assert.ok(!same(moved, doc));
	assert.equal(movePoint(doc, 'nobody', 0, [0, 0]), doc, 'an unknown shape changes nothing');
});

test('corners are added between two others and removed down to the least a shape needs', () => {
	let doc = insertPoint(stored(), 'a1street', 0);
	assert.deepEqual(doc.areas[0].points.slice(0, 3), [[0, 0.05], [0.5, 0.05], [1, 0.05]]);
	doc = insertPoint(doc, 'a1street', 4);
	assert.deepEqual(doc.areas[0].points.at(-1), [0, 0.16], 'after the last corner: half way back to the first');
	doc = removePoint(removePoint(doc, 'a1street', 5), 'a1street', 1);
	assert.ok(same(doc, stored()));
	const triangle = removePoint(doc, 'a1street', 0);
	assert.equal(triangle.areas[0].points.length, LEAST.area);
	assert.equal(removePoint(triangle, 'a1street', 0), triangle, 'an area keeps three corners');
	assert.equal(removePoint(doc, 'l1proper', 0), doc, 'a line keeps two points');
});

test('a drawn shape gets a free name and the worker\'s limits hold', () => {
	const doc = stored();
	assert.equal(addShape(doc, 'area', [[0, 0], [1, 1]]), null, 'two points are no area');
	const made = addShape(doc, 'area', [[0.1, 0.1], [0.2, 0.1], [0.2, 1.7]], 'newarea0');
	assert.deepEqual(made.doc.areas.at(-1), {id: 'newarea0', name: 'Area 5', kind: 'property', points: [[0.1, 0.1], [0.2, 0.1], [0.2, 1]]});
	const named = patchShape(made.doc, 'a1street', {name: 'Area 6'});
	assert.equal(addShape(named, 'area', [[0, 0], [1, 0], [1, 1]]).doc.areas.at(-1).name, 'Area 7', 'a name in use is passed over');
	const line = addShape(doc, 'line', [[0, 0.5], [1, 0.5]]);
	assert.equal(line.doc.lines.at(-1).name, 'Line 2');
	assert.equal(line.doc.lines.at(-1).inside, 'left');
	let full = doc;
	while (room(full, 'line')) full = addShape(full, 'line', [[0, 0.5], [1, 0.5]]).doc;
	assert.equal(full.lines.length, MOST_SHAPES.line);
	assert.equal(addShape(full, 'line', [[0, 0.5], [1, 0.5]]), null);
});

test('rename, change of kind and a flipped inside; a deleted shape goes back where it was', () => {
	let doc = patchShape(stored(), 'a2lawn00', {name: 'Lawn', kind: 'ignore'});
	assert.deepEqual([doc.areas[1].name, doc.areas[1].kind], ['Lawn', 'ignore']);
	doc = patchShape(doc, 'l1proper', {inside: flipped(doc.lines[0].inside)});
	assert.equal(doc.lines[0].inside, 'left');
	assert.equal(flipped('left'), 'right');
	const {doc: without, removed} = removeShape(doc, 'a2lawn00');
	assert.equal(without.areas.length, 3);
	assert.equal(find(without, 'a2lawn00'), null);
	const back = restoreShape(without, removed);
	assert.ok(same(back, doc));
	assert.equal(restoreShape(back, removed), back, 'not twice');
	assert.deepEqual(find(back, 'l1proper').type, 'line');
});

test('what differs from the stored shapes, and why a drawing cannot be saved', () => {
	let doc = stored();
	assert.deepEqual(changes(stored(), doc), {added: 0, changed: 0, removed: 0});
	doc = addShape(doc, 'line', [[0, 0.5], [1, 0.5]]).doc;
	doc = removeShape(doc, 'a4porch0').doc;
	doc = patchShape(doc, 'a1street', {name: ''});
	assert.deepEqual(changes(stored(), doc), {added: 1, changed: 1, removed: 1});
	assert.equal(problem(doc), 'Every shape needs a name.');
	assert.equal(problem(patchShape(doc, 'a1street', {name: 'x'.repeat(41)})), 'A name is at most 40 characters.');
	assert.equal(problem(stored()), '');
});

test('undo and redo walk every change, and one gesture is one step', () => {
	const first = stored();
	let steps = history(first);
	steps = record(steps, movePoint(steps.now, 'a1street', 0, [0.1, 0.1]), 'drag:1');
	steps = record(steps, movePoint(steps.now, 'a1street', 0, [0.2, 0.2]), 'drag:1');
	steps = record(steps, movePoint(steps.now, 'a1street', 0, [0.3, 0.3]), 'drag:1');
	assert.equal(steps.past.length, 1, 'a drag is one step');
	steps = record(steps, patchShape(steps.now, 'a1street', {name: 'Road'}));
	steps = record(steps, steps.now);
	assert.equal(steps.past.length, 2, 'no change, no step');
	steps = undo(steps);
	assert.equal(steps.now.areas[0].name, 'Street');
	assert.deepEqual(steps.now.areas[0].points[0], [0.3, 0.3]);
	steps = undo(steps);
	assert.ok(same(steps.now, first));
	assert.equal(undo(steps), steps, 'nothing left to undo');
	steps = redo(redo(steps));
	assert.equal(steps.now.areas[0].name, 'Road');
	assert.equal(redo(steps), steps);
	steps = undo(steps);
	steps = record(steps, patchShape(steps.now, 'a1street', {name: 'Lane'}));
	assert.equal(steps.next.length, 0, 'a new change ends what could be done again');
	// The same gesture after an undo starts a new step.
	steps = record(undo(record(steps, movePoint(steps.now, 'a1street', 1, [0.9, 0.1]), 'nudge:a1street:1')), movePoint(steps.now, 'a1street', 1, [0.8, 0.1]), 'nudge:a1street:1');
	assert.equal(steps.past.length, 3);
});

test('each kind is explained, small areas lie over large ones, and a shape is described', () => {
	for (const kind of KINDS) assert.ok(KIND_WORDS[kind].label && KIND_WORDS[kind].means.length > 20, kind);
	const doc = stored();
	assert.ok(sizeOf(doc.areas[3].points) < sizeOf(doc.areas[1].points));
	assert.equal(Math.round(sizeOf(doc.areas[0].points) * 100), 22);
	assert.equal(describe('area', doc.areas[0]), 'area · 4 corners');
	assert.equal(describe('line', doc.lines[0]), 'line · 2 points · the tick points to the property side');
});

test('a line has a kind: a boundary unless it says otherwise, each with its stroke and its inside', () => {
	assert.deepEqual(LINE_KINDS, ['boundary', 'doorway', 'passage']);
	for (const kind of LINE_KINDS) {
		const words = LINE_KIND_WORDS[kind];
		assert.ok(words.label && words.side && words.to.endsWith(words.side) && words.means.length > 40 && words.inside.startsWith('The inside is '), kind);
	}
	assert.match(LINE_KIND_WORDS.doorway.inside, /^The inside is the house side/);
	assert.match(LINE_KIND_WORDS.boundary.inside, /^The inside is the property side/);
	assert.match(LINE_KIND_WORDS.passage.inside, /^The inside is this camera’s view/);
	// A line from before there were kinds, or of a kind this page does not know.
	for (const line of [{}, {kind: undefined}, {kind: 'tunnel'}, undefined]) assert.equal(lineKind(line), 'boundary');
	assert.equal(lineKind({kind: 'doorway'}), 'doorway');
	assert.equal(lineLabel({kind: 'passage'}), 'Way in from elsewhere');
	// Told apart without colour: whole, long dashes, dots.
	assert.equal(lineDashes({}), null);
	assert.equal(lineDashes({kind: 'doorway'}), '10 5');
	assert.equal(lineDashes({kind: 'passage'}), '2 6');
	assert.deepEqual(lineDash({kind: 'doorway'}, 0.5), [5, 2.5]);
	assert.equal(new Set(LINE_KINDS.map(kind => String(lineDash({kind})))).size, 3);
	assert.equal(describe('line', {kind: 'doorway', points: [[0, 0], [1, 1]]}), 'line · 2 points · the tick points to the house side');
	assert.equal(describe('line', {kind: 'passage', points: [[0, 0], [1, 1], [1, 0]]}), 'line · 3 points · the tick points to this view');

	// What the worker stored without a kind is a boundary in the drawing, and that is no change.
	const old = {areas: [], lines: [{id: 'l1', name: 'Fence', inside: 'left', points: [[0, 0.5], [1, 0.5]]}]};
	const doc = drawingOf(old);
	assert.equal(doc.lines[0].kind, 'boundary');
	assert.equal(old.lines[0].kind, undefined, 'what was read is left as it was');
	assert.ok(same(doc, drawingOf(old)));
	assert.deepEqual(changes(drawingOf(old), doc), {added: 0, changed: 0, removed: 0});
	// A new line is a boundary, and its kind is changed like an area's.
	const made = addShape(doc, 'line', [[0.1, 0.1], [0.9, 0.9]], 'l2new000');
	assert.deepEqual(Object.keys(made.doc.lines[1]), ['id', 'name', 'kind', 'inside', 'points']);
	assert.equal(made.doc.lines[1].kind, 'boundary');
	const door = patchShape(made.doc, 'l2new000', {kind: 'doorway'});
	assert.equal(door.lines[1].kind, 'doorway');
	assert.equal(door.lines[1].inside, 'left', 'the inside stays where it was');
	assert.deepEqual(changes(doc, door), {added: 1, changed: 0, removed: 0});
	assert.deepEqual(changes(made.doc, door), {added: 0, changed: 1, removed: 0});
});

test('every kind is explained with the sentences the worker tells a verdict, and the tags are worded as the worker words them', () => {
	const rows = kindRows(wording);
	assert.deepEqual(rows.map(row => `${row.type}:${row.kind}`), [...KINDS.map(kind => `area:${kind}`), ...LINE_KINDS.map(kind => `line:${kind}`)]);
	for (const row of rows) assert.ok(row.label && row.means.length > 20 && row.told.length, `${row.kind} has what it is for and an example`);
	const told = Object.fromEntries(rows.map(row => [row.kind, row.told]));
	assert.deepEqual(told.driveway, ['in <name> (driveway) from 14:03:07 for 38 s']);
	assert.deepEqual(told.ignore, ['Inside ignore areas the whole time (not judged): 1']);
	// Both directions of a line, the usual one first.
	assert.deepEqual(told.boundary, ['crossed onto the property over <name>', 'left the property over <name>']);
	assert.deepEqual(told.doorway, ['came out of the house through <name>', 'went into the house through <name>']);
	assert.deepEqual(told.passage, ['came into view from <name>', 'went out of view towards <name>']);
	// The sentences are the worker's and nobody else's: none is written in this page's own words.
	for (const kind of KINDS) assert.deepEqual(told[kind], wording.areas[kind]);
	for (const kind of LINE_KINDS) assert.deepEqual([...told[kind]].sort(), Object.values(wording.lines[kind]).sort());
	for (const row of rows.filter(row => row.type === 'line')) assert.ok(row.means.includes(LINE_KIND_WORDS[row.kind].inside), 'a line says which side is its inside');
	// An older worker serves no sentences and knows boundaries only.
	const bare = kindRows(undefined, KINDS, ['boundary']);
	assert.equal(bare.length, 7);
	assert.ok(bare.every(row => row.told.length === 0));
	// A kind a newer worker might add is left out until this page can explain it.
	assert.deepEqual(kindRows(wording, KINDS, ['boundary', 'tunnel']).filter(row => row.type === 'line').map(row => row.kind), ['boundary']);

	// The list's words for each crossing tag are the worker's, and each has its choice under Where.
	const where = GROUPS.find(group => group.id === 'tag').options;
	for (const [tag, words] of Object.entries(wording.tags)) {
		assert.equal(PLACE_WORDS[tag], words, tag);
		assert.ok(where.some(option => option.value === tag), `${tag} can be chosen under Where`);
	}
});

test('an event\'s paths are where the bottom of each moving box went', () => {
	const box = (t, x0, y0, x1, y1) => ({t, box: [x0, y0, x1, y1]});
	const subjects = [
		{id: 's1', label: 'person', rows: [{points: [box(0, 0.2, 0.2, 0.4, 0.6), box(500, 0.3, 0.3, 0.5, 0.8)]}, {points: [box(900, 0.5, 0.5, 0.7, 1)]}, {points: [box(1500, 0.6, 0.5, 0.8, 1), box(2000, 0.7, 0.5, 0.9, 0.9)]}]},
		{id: 's2', label: 'vehicle', static: true, rows: [{points: [box(0, 0, 0, 1, 1), box(500, 0, 0, 1, 1)]}]},
		{id: 's3', label: 'animal', rows: [{points: []}]}
	];
	const paths = pathsOf(subjects);
	assert.equal(paths.length, 1, 'a still subject and one without points have no path');
	assert.deepEqual(paths[0].pieces.map(piece => piece.map(p => p.map(v => Math.round(v * 100) / 100))), [[[0.3, 0.6], [0.4, 0.8]], [[0.7, 1], [0.8, 0.9]]]);
	assert.deepEqual(pathsOf(undefined), []);
});

test('a point out of sight is brought in, and the arrow keys step by a part of the picture', () => {
	const view = {vw: 400, vh: 200, sw: 1600, sh: 400};
	const pan = {px: -600, py: -100};
	assert.deepEqual(reveal(view, pan, [0.5, 0.5]), pan, 'in sight: nothing moves');
	assert.deepEqual(reveal(view, pan, [0.9, 0.5]), {px: -1070, py: -100});
	assert.deepEqual(reveal(view, pan, [0, 0]), {px: 0, py: 0}, 'never past the picture\'s edge');
	assert.deepEqual(reveal({vw: 400, vh: 200, sw: 400, sh: 112}, {px: 0, py: 44}, [1, 1]), {px: 0, py: 44}, 'a picture smaller than its viewport stays centred');
	assert.deepEqual(nudge('ArrowLeft'), [-0.005, 0]);
	assert.deepEqual(nudge('ArrowDown', {shift: true}), [0, 0.025]);
	assert.deepEqual(nudge('ArrowUp', {alt: true}), [0, -0.001]);
	assert.equal(nudge('a'), null);
});
