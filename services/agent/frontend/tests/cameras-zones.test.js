// The Zones editor against an in-memory camera worker. Invented data only.
// Rebuild before running: the pages are loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { cameraService, dashboard, ids, origin } from './cameras-harness.js';
import { wording, zones } from './fixtures-cameras.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

const button = (page, name) => page.getByRole('button', {name, exact: true});
const toast = (page, text) => page.locator('.toast').getByText(text);
const dialog = page => page.getByRole('dialog');
const view = (page, name) => page.getByRole('navigation', {name: 'Camera views'}).getByRole('link', {name, exact: true});
const writes = (state, path) => state.writes.filter(write => write.path === path);
const shapeRow = (page, id) => page.locator(`[data-shape="${id}"]`);
const handles = page => page.locator('.stage .handle');
const overflow = page => page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
const saved = page => page.locator('.saved');

async function open(t, {width = 1366, query = '', change, options} = {}) {
	const {page} = await dashboard(browser, t, width, options);
	const state = await cameraService(page, change);
	await page.goto(origin + '/cameras/zones' + query);
	return {page, state};
}
async function ready(page) {
	await page.locator('.stage img').waitFor();
	await page.waitForFunction(() => document.querySelector('.stage img')?.getBoundingClientRect().width > 50);
}
// Where a point of the picture (0..1) is on the screen, from the picture's own rectangle.
async function at(page, x, y) {
	const box = await page.locator('.stage img').boundingBox();
	return [box.x + x * box.width, box.y + y * box.height];
}
async function press(page, x, y) {
	const [sx, sy] = await at(page, x, y);
	await page.mouse.click(sx, sy);
}
async function drag(page, from, to) {
	const [x0, y0] = await at(page, ...from);
	const [x1, y1] = await at(page, ...to);
	await page.mouse.move(x0, y0);
	await page.mouse.down();
	await page.mouse.move((x0 + x1) / 2, (y0 + y1) / 2, {steps: 3});
	await page.mouse.move(x1, y1, {steps: 3});
	await page.mouse.up();
}
// The corners of the chosen shape as the page says them: [[across %, down %], …].
const corners = page => handles(page).evaluateAll(list => list.map(el => el.getAttribute('aria-label').match(/(\d+)% across and (\d+)% down/).slice(1).map(Number)));
async function save(page, state, camera = 'porch') {
	const before = writes(state, `cameras/${camera}/zones`).length;
	await button(page, 'Save').click();
	await toast(page, /Saved as revision/).waitFor();
	return writes(state, `cameras/${camera}/zones`)[before].body;
}
const inside = shapes => [...shapes.areas, ...shapes.lines].every(shape => shape.points.every(point => point.every(v => v >= 0 && v <= 1)));

test('Zones: the shapes are listed beside the picture, and a shape and its row choose each other', async t => {
	const {page, state} = await open(t, {width: 1920});
	await ready(page);
	// The camera choice is a segmented control, and the list sits beside the picture on a wide page.
	const cameras = page.getByRole('group', {name: 'Camera'});
	assert.deepEqual(await cameras.getByRole('button').allTextContents(), ['Front porch', 'Back yard']);
	assert.equal(await button(cameras, 'Front porch').getAttribute('aria-pressed'), 'true');
	const list = page.getByRole('list', {name: 'Shapes on Front porch'});
	assert.equal(await list.getByRole('listitem').count(), 5);
	const stage = await page.locator('.stage').boundingBox(), side = await list.boundingBox();
	assert.ok(side.x > stage.x + stage.width, 'the list is beside the picture');
	assert.ok(Math.abs(side.y - stage.y) < 40, 'and starts at its top');
	assert.ok(Math.abs(stage.width / stage.height - 32 / 9) < 0.1, 'the whole 32:9 picture');
	await shapeRow(page, 'a1street').getByText('area · 4 corners').waitFor();
	await shapeRow(page, 'l1proper').getByText('line · 2 points · the tick points to the property side').waitFor();
	assert.equal(await shapeRow(page, 'a3drive0').getByLabel('Kind of Driveway').inputValue(), 'driveway');
	assert.equal(await handles(page).count(), 0, 'no corners until a shape is chosen');

	// A press on a shape in the picture chooses its row; the smallest area wins where two overlap.
	await press(page, 0.34, 0.5);
	assert.equal(await shapeRow(page, 'a2lawn00').getAttribute('data-picked'), '');
	assert.equal(await handles(page).count(), 4);
	assert.deepEqual(await corners(page), [[9, 34], [59, 34], [59, 72], [9, 72]]);
	// What the chosen shape's kind means is said in its row.
	const means = page.locator('.means');
	await means.getByText('Front lawn is a “Property” area. Your own ground: a lawn, a path, a yard. Events say “on the property”.').waitFor();
	// The row's own button chooses the shape, and a press on the bare picture lets go of it.
	await button(page, 'Show Porch on the picture').click();
	assert.equal(await shapeRow(page, 'a4porch0').getAttribute('data-picked'), '');
	assert.equal(await shapeRow(page, 'a2lawn00').getAttribute('data-picked'), null);
	assert.equal(await button(page, 'Show Porch on the picture').getAttribute('aria-pressed'), 'true');
	await means.getByText(/Porch is a “Door” area\. The doorstep or the porch/).waitFor();
	await press(page, 0.97, 0.6);
	assert.equal(await handles(page).count(), 0);
	await button(page, 'Show Property line on the picture').click();
	await means.getByText(/Property line is a “Boundary” line\. An edge of your property/).waitFor();
	await means.getByText('The inside is the property side: the tick points onto your ground.').waitFor();
	assert.equal(await handles(page).count(), 2);
	await page.keyboard.press('Escape');
	assert.equal(await handles(page).count(), 0, 'Esc lets go of the shape');
	assert.equal(await means.count(), 0);

	// Every kind is explained in plain words.
	await page.getByText('What each kind means').click();
	const kinds = page.locator('.kinds');
	assert.deepEqual((await kinds.locator('dt').allTextContents()).map(text => text.trim().replace(/\s+/g, ' ')),
		['Property', 'Street', 'Driveway', 'Door', 'Other', 'Ignore', 'Boundary line', 'Doorway line', 'Way in from elsewhere line']);
	await kinds.getByText(/A subject that stays inside is left out of the counts\. Nothing is hidden/).waitFor();
	await kinds.getByText(/Somebody who only passes here is not worth a look/).waitFor();
	assert.deepEqual(state.writes, []);
	assert.ok(await overflow(page) <= 0);

	// On a narrower page the list is under the picture.
	await page.setViewportSize({width: 1366, height: 844});
	await page.waitForFunction(() => document.querySelector('.shapes').getBoundingClientRect().top > document.querySelector('.stage').getBoundingClientRect().bottom);
});

test('Zones: rename, change the kind, flip a line, and delete with a way back, all written only by Save', async t => {
	const {page, state} = await open(t);
	await ready(page);
	await shapeRow(page, 'a1street').getByLabel('Area name').fill('Road');
	await shapeRow(page, 'a2lawn00').getByLabel('Kind of Front lawn').selectOption('ignore');
	assert.equal(await page.locator('.stage polygon[data-id="a2lawn00"]').getAttribute('stroke-dasharray'), '6 5', 'an ignore area is dashed');
	await button(shapeRow(page, 'l1proper'), 'Flip inside').click();
	await saved(page).getByText('Unsaved changes').waitFor();

	// Delete is immediate, says so, and its toast brings the shape back.
	await button(page, 'Delete Porch').click();
	assert.equal(await shapeRow(page, 'a4porch0').count(), 0);
	await toast(page, '“Porch” was deleted. Nothing is stored until you save.').waitFor();
	await button(page.locator('.toast'), 'Put it back').click();
	await shapeRow(page, 'a4porch0').waitFor();
	assert.equal(await shapeRow(page, 'a4porch0').getAttribute('data-picked'), '');
	assert.deepEqual(await page.getByLabel('Area name').evaluateAll(list => list.map(el => el.value)), ['Road', 'Front lawn', 'Driveway', 'Porch'], 'back in its place');
	await button(page, 'Delete Driveway').click();

	// A shape without a name cannot be saved, and the page says why.
	await shapeRow(page, 'a1street').getByLabel('Area name').fill('');
	await page.getByText('Every shape needs a name.').waitFor();
	assert.ok(await button(page, 'Save').isDisabled());
	await shapeRow(page, 'a1street').getByLabel('Area name').fill('Road');
	assert.deepEqual(state.writes, [], 'nothing is written before Save');

	const body = await save(page, state);
	assert.equal(body.revision, 3);
	assert.deepEqual(body.areas.map(area => [area.id, area.name, area.kind]), [['a1street', 'Road', 'street'], ['a2lawn00', 'Front lawn', 'ignore'], ['a4porch0', 'Porch', 'door']]);
	assert.deepEqual(body.lines.map(line => [line.id, line.name, line.inside, line.kind]), [['l1proper', 'Property line', 'left', 'boundary']]);
	assert.deepEqual(Object.keys(body).sort(), ['areas', 'lines', 'revision'], 'the saved format is the worker\'s');
	assert.deepEqual(Object.keys(body.areas[0]).sort(), ['id', 'kind', 'name', 'points']);
	assert.deepEqual(Object.keys(body.lines[0]).sort(), ['id', 'inside', 'kind', 'name', 'points']);
	await saved(page).getByText('Revision 4').waitFor();
	assert.ok(await button(page, 'Save').isDisabled());
});

test('Zones: a line is a boundary, a doorway or a way in from elsewhere: chosen in its row, shown by its stroke and its inside, and saved', async t => {
	const {page, state} = await open(t);
	await ready(page);
	const row = shapeRow(page, 'l1proper');
	const kind = row.getByLabel('Kind of Property line');
	const line = page.locator('.stage polyline[data-kind]');
	const side = page.locator('.stage text.side');
	const means = page.locator('.means');
	// A line drawn before there were kinds is a boundary: a whole stroke, the property on its inside, nothing to save.
	assert.equal(await kind.inputValue(), 'boundary');
	assert.deepEqual(await kind.locator('option').allTextContents(), ['Boundary', 'Doorway', 'Way in from elsewhere']);
	assert.deepEqual([await line.getAttribute('data-kind'), await line.getAttribute('stroke-dasharray')], ['boundary', null]);
	assert.equal(await side.textContent(), 'property side');
	await saved(page).getByText('Revision 3').waitFor();

	// A doorway, chosen with the keyboard alone: long dashes, and the inside is the house.
	await kind.focus();
	assert.equal(await row.getAttribute('data-picked'), '', 'the row with the focus is the chosen shape');
	await page.keyboard.press('ArrowDown');
	assert.equal(await kind.inputValue(), 'doorway');
	assert.deepEqual([await line.getAttribute('data-kind'), await line.getAttribute('stroke-dasharray')], ['doorway', '10 5']);
	assert.equal(await side.textContent(), 'house side');
	await row.getByText('line · 2 points · the tick points to the house side').waitFor();
	await means.getByText(/Property line is a “Doorway” line\. Right in front of a door of the house/).waitFor();
	await means.getByText('The inside is the house side: the tick points at the door.').waitFor();
	await means.getByText('If the tick points the other way, press Flip inside.').waitFor();
	await saved(page).getByText('Unsaved changes').waitFor();

	// Flip inside turns the tick to the other side of the line and leaves the kind alone.
	const tick = () => page.locator('.stage line.tick').first().evaluate(el => Number(el.getAttribute('y2')) - Number(el.getAttribute('y1')));
	const before = await tick();
	await button(row, 'Flip inside').click();
	assert.ok(Math.abs(await tick() + before) < 0.01 && Math.abs(before) > 5, 'the tick points the other way');
	assert.equal(await kind.inputValue(), 'doorway');
	assert.match(await button(row, 'Flip inside').getAttribute('title'), /points to the house side/);

	// A way in from elsewhere: dots, and the inside is this camera's view.
	await kind.selectOption('passage');
	assert.deepEqual([await line.getAttribute('data-kind'), await line.getAttribute('stroke-dasharray')], ['passage', '2 6']);
	assert.equal(await side.textContent(), 'this view');
	await means.getByText('The inside is this camera’s view: the tick points into the picture, away from where they come from.').waitFor();
	// Each change is one step back and forward.
	await button(page, 'Undo').click();
	assert.equal(await kind.inputValue(), 'doorway');
	await button(page, 'Redo').click();
	assert.equal(await kind.inputValue(), 'passage');

	// A new line is a boundary until it is said to be something else.
	await button(page, 'Add line').click();
	await press(page, 0.05, 0.8);
	await press(page, 0.15, 0.8);
	await page.keyboard.press('Enter');
	const made = page.locator('.shape[data-picked]');
	assert.equal(await made.getByLabel('Line name').inputValue(), 'Line 2');
	assert.equal(await made.getByLabel('Kind of Line 2').inputValue(), 'boundary');
	await made.getByLabel('Kind of Line 2').selectOption('doorway');
	await made.getByLabel('Line name').fill('Front door');
	assert.deepEqual(await page.locator('.stage polyline[data-kind]').evaluateAll(list => list.map(el => el.dataset.kind)), ['passage', 'doorway']);
	assert.deepEqual(await page.locator('.stage text.side').allTextContents(), ['this view', 'house side']);
	assert.deepEqual(state.writes, [], 'nothing is written before Save');

	const body = await save(page, state);
	assert.deepEqual(body.lines.map(shape => [shape.name, shape.kind, shape.inside]), [['Property line', 'passage', 'left'], ['Front door', 'doorway', 'left']]);
	await saved(page).getByText('Revision 4').waitFor();
	await button(dialog(page), 'Not now').click();
	assert.equal(await kind.inputValue(), 'passage', 'what was saved is what is shown');

	// Every kind is explained: what it is for, and the sentences a verdict is told, which are the worker's own.
	await page.getByText('What each kind means').click();
	const kinds = page.locator('.kinds');
	const told = name => kinds.locator(`dd[data-kind="${name}"] q`).allTextContents();
	for (const [name, sentences] of Object.entries(wording.areas)) assert.deepEqual(await told(name), sentences, name);
	assert.deepEqual(await told('boundary'), [wording.lines.boundary.onto, wording.lines.boundary.off]);
	assert.deepEqual(await told('doorway'), [wording.lines.doorway.off, wording.lines.doorway.onto]);
	assert.deepEqual(await told('passage'), [wording.lines.passage.onto, wording.lines.passage.off]);
	assert.equal(await kinds.locator('dd').count(), 9, 'six kinds of area and three of line');
	assert.equal(await kinds.locator('dd .told').count(), 9, 'each with its example');
	await kinds.getByText('The inside is the house side: the tick points at the door.').waitFor();
	await kinds.getByText(/Crossing it is coming into view or going out of view, never coming onto the property\./).waitFor();
	assert.equal(await kinds.locator('dd[data-kind="doorway"] .told').textContent(),
		'The verdict is told: came out of the house through <name> or went into the house through <name>.');
	assert.ok(await overflow(page) <= 0);
});

test('Zones: a worker from before there were line kinds offers none, and its lines stay boundaries', async t => {
	const older = JSON.parse(JSON.stringify(zones));
	for (const camera of Object.values(older)) {
		delete camera.line_kinds;
		delete camera.words;
		for (const shape of camera.lines) delete shape.kind;
	}
	const {page, state} = await open(t, {change: {zones: older}});
	await ready(page);
	const row = shapeRow(page, 'l1proper');
	await row.getByText('line · 2 points · the tick points to the property side').waitFor();
	assert.equal(await row.getByRole('combobox').count(), 0, 'no kind to choose');
	await saved(page).getByText('Revision 3').waitFor();
	assert.ok(await button(page, 'Save').isDisabled(), 'reading a line without a kind is no change');
	await page.getByText('What each kind means').click();
	assert.deepEqual((await page.locator('.kinds dt').allTextContents()).map(text => text.trim().replace(/\s+/g, ' ')),
		['Property', 'Street', 'Driveway', 'Door', 'Other', 'Ignore', 'Boundary line']);
	assert.equal(await page.locator('.kinds .told').count(), 0, 'and no sentence is made up here');
	await button(row, 'Flip inside').click();
	const body = await save(page, state);
	assert.deepEqual(body.lines.map(shape => [shape.inside, shape.kind]), [['left', 'boundary']]);
});

test('Zones on a phone: a line\'s kind and its flip have a row of their own, 44 px tall', async t => {
	const {page} = await open(t, {width: 390, options: {hasTouch: true}});
	await ready(page);
	const row = shapeRow(page, 'l1proper');
	const [name, kind, flip, remove] = await Promise.all([row.getByLabel('Line name'), row.getByLabel('Kind of Property line'), button(row, 'Flip inside'), button(page, 'Delete Property line')].map(el => el.boundingBox()));
	assert.ok(kind.y >= name.y + name.height - 1 && Math.abs(kind.y + kind.height / 2 - (flip.y + flip.height / 2)) < 3, 'under the name, side by side');
	assert.ok(Math.abs(remove.y - name.y) < 6, 'delete stays beside the name');
	for (const [what, box] of [['kind', kind], ['flip', flip], ['delete', remove]]) assert.ok(box.height >= 43.5 && box.width >= 43.5, `${what} is ${box.width}x${box.height}`);
	await row.getByLabel('Kind of Property line').selectOption('passage');
	assert.equal(await page.locator('.stage text.side').textContent(), 'this view');
	await page.locator('.means').getByText(/Property line is a “Way in from elsewhere” line/).waitFor();
	assert.ok(await overflow(page) <= 0, 'nothing scrolls sideways');
});

test('Zones: corners are large, drag, take the arrow keys, and are added and removed', async t => {
	const {page, state} = await open(t);
	await ready(page);
	await button(page, 'Show Front lawn on the picture').click();
	// 24 px to the eye and 44 px to the touch.
	const knob = await handles(page).first().locator('.knob').boundingBox();
	const hit = await handles(page).first().locator('.hit').boundingBox();
	assert.ok(knob.width >= 24 && knob.height >= 24, `a corner is ${knob.width} px`);
	assert.ok(hit.width >= 43.9 && hit.height >= 43.9, `and ${hit.width} px to the touch`);

	// Drag the first corner.
	await drag(page, [0.09, 0.34], [0.2, 0.5]);
	assert.deepEqual((await corners(page))[0], [20, 50]);
	await saved(page).getByText('Unsaved changes').waitFor();
	// A drag past the picture's edge stays on it.
	await drag(page, [0.59, 0.72], [0.59, 1.6]);
	assert.deepEqual((await corners(page))[2], [59, 100]);

	// Tab reaches a corner; the arrows move it, Shift in larger steps, Alt in finer ones.
	const corner = handles(page).nth(1);
	await corner.focus();
	assert.equal(await corner.getAttribute('aria-label'), 'Corner 2 of 4 of Front lawn, 59% across and 34% down');
	for (let i = 0; i < 4; i++) await page.keyboard.press('ArrowRight');
	await page.keyboard.press('Shift+ArrowDown');
	await page.keyboard.press('Alt+ArrowLeft');
	assert.deepEqual((await corners(page))[1], [61, 37]);
	assert.equal(await page.evaluate(() => document.activeElement.getAttribute('data-index')), '1', 'the corner keeps the focus');
	// Those six presses are one step to undo, the two drags one each.
	await button(page, 'Undo').click();
	assert.deepEqual((await corners(page))[1], [59, 34]);
	await button(page, 'Redo').click();

	// Insert adds a corner after this one and Delete removes one, down to three.
	await handles(page).nth(1).focus();
	await page.keyboard.press('Insert');
	assert.equal(await handles(page).count(), 5);
	assert.equal(await page.evaluate(() => document.activeElement.getAttribute('data-index')), '2');
	await page.keyboard.press('Delete');
	await page.keyboard.press('Delete');
	assert.equal(await handles(page).count(), 3);
	await page.waitForFunction(() => document.activeElement?.getAttribute('data-part') === 'handle');
	await page.keyboard.press('Delete');
	assert.equal(await handles(page).count(), 3, 'an area keeps three corners');
	await button(page, 'Undo').click();
	await button(page, 'Undo').click();
	assert.equal(await handles(page).count(), 5);
	await button(page, 'Undo').click();
	assert.equal(await handles(page).count(), 4);

	// The dot between two corners adds one where it is dragged to; two quick presses on a corner remove it.
	const mid = await page.locator('.stage .mid').first().boundingBox();
	await page.mouse.move(mid.x + mid.width / 2, mid.y + mid.height / 2);
	await page.mouse.down();
	const [mx, my] = await at(page, 0.4, 0.2);
	await page.mouse.move(mx, my, {steps: 4});
	await page.mouse.up();
	assert.equal(await handles(page).count(), 5);
	assert.deepEqual((await corners(page))[1], [40, 20]);
	const [cx, cy] = await at(page, 0.4, 0.2);
	await page.mouse.click(cx, cy);
	await page.mouse.click(cx, cy);
	assert.equal(await handles(page).count(), 4);

	const body = await save(page, state);
	const lawn = body.areas.find(area => area.id === 'a2lawn00');
	assert.equal(lawn.points.length, 4);
	assert.ok(Math.abs(lawn.points[0][0] - 0.2) < 0.005 && Math.abs(lawn.points[0][1] - 0.5) < 0.01, JSON.stringify(lawn.points[0]));
	assert.deepEqual(lawn.points[1], [0.609, 0.365], 'four steps of 0.005, one of 0.025 and one of 0.001');
	assert.equal(lawn.points[2][1], 1);
	assert.ok(inside(body), 'every point is 0..1 of the picture');
	assert.ok(lawn.points.flat().every(v => String(v).length <= 6), 'four decimal places');
});

test('Zones: an area and a line are drawn with the pointer or the keyboard', async t => {
	const {page, state} = await open(t);
	await ready(page);
	await button(page, 'Add area').click();
	const bar = page.locator('.draw-bar');
	await bar.getByText('Press the corners of the area, in order.').waitFor();
	await bar.getByText('0 points, at least 3.').waitFor();
	assert.ok(await button(page, 'Finish area').isDisabled());
	assert.ok(await button(page, 'Add line').isDisabled(), 'one shape at a time');
	for (const point of [[0.3, 0.8], [0.5, 0.8], [0.5, 0.95], [0.3, 0.95], [0.4, 0.99]]) await press(page, ...point);
	await bar.getByText('5 points.').waitFor();
	await page.keyboard.press('Backspace');
	await button(page, 'Remove last point').click();
	await bar.getByText('3 points.').waitFor();
	await button(page, 'Undo').click();
	await bar.getByText('2 points, at least 3.').waitFor();
	await press(page, 0.5, 0.95);
	await press(page, 0.3, 0.95);
	// A press on the first corner closes the area.
	await press(page, 0.3, 0.8);
	await bar.waitFor({state: 'detached'});
	const row = page.locator('.shape[data-picked]');
	assert.equal(await row.getByLabel('Area name').inputValue(), 'Area 5');
	assert.equal(await handles(page).count(), 4, 'the new area is chosen, ready to adjust');

	// A line by keyboard: the arrows move a cross, Space puts a point, Enter finishes.
	await button(page, 'Add line').click();
	await bar.getByText('Press along the line, from one end to the other.').waitFor();
	await page.locator('.stage svg').focus().catch(() => {});
	await page.keyboard.press('ArrowLeft');
	await page.locator('.stage .cursor').waitFor();
	await page.keyboard.press('Space');
	for (let i = 0; i < 6; i++) await page.keyboard.press('Shift+ArrowRight');
	await page.keyboard.press('Shift+ArrowDown');
	await page.keyboard.press('Space');
	await bar.getByText('2 points.').waitFor();
	await page.keyboard.press('Enter');
	await bar.waitFor({state: 'detached'});
	assert.equal(await page.locator('.shape[data-picked]').getByLabel('Line name').inputValue(), 'Line 2');

	// Esc cancels a drawing without a trace.
	await button(page, 'Add area').click();
	await press(page, 0.7, 0.7);
	await page.keyboard.press('Escape');
	await bar.waitFor({state: 'detached'});
	assert.equal(await page.getByLabel('Area name').count(), 5);

	const body = await save(page, state);
	assert.equal(body.areas.length, 5);
	const area = body.areas[4];
	assert.deepEqual([area.name, area.kind, area.points.length], ['Area 5', 'property', 4]);
	assert.match(area.id, /^[a-z0-9]{8}$/);
	for (const [i, want] of [[0.3, 0.8], [0.5, 0.8], [0.5, 0.95], [0.3, 0.95]].entries()) {
		assert.ok(Math.abs(area.points[i][0] - want[0]) < 0.003 && Math.abs(area.points[i][1] - want[1]) < 0.01, `corner ${i}: ${area.points[i]}`);
	}
	const line = body.lines[1];
	assert.deepEqual([line.name, line.inside, line.points.length], ['Line 2', 'left', 2]);
	assert.deepEqual(line.points, [[0.495, 0.5], [0.645, 0.525]], 'from the middle of the picture, by the keys\' steps');
	assert.ok(inside(body));
});

test('Zones: the picture zooms and moves, and a point lands where it was pressed', async t => {
	const {page, state} = await open(t);
	await ready(page);
	const img = page.locator('.stage img');
	const stage = await page.locator('.stage').boundingBox();
	const whole = await img.boundingBox();
	assert.ok(Math.abs(whole.width - stage.width) < 3, 'the whole picture at first');
	assert.ok(await button(page, 'Zoom out').isDisabled());
	await button(page, 'Zoom in').click();
	await button(page, 'Zoom in').click();
	await page.getByRole('status', {name: 'Zoom, 2×'}).waitFor();
	let now = await img.boundingBox();
	assert.ok(Math.abs(now.width - whole.width * 2) < 3, 'twice as large');
	assert.ok(Math.abs((now.x + now.width / 2) - (stage.x + stage.width / 2)) < 3, 'about the middle');
	assert.ok(Math.abs((await page.locator('.stage').boundingBox()).height - stage.height) < 2, 'in the same viewport');

	// Drag the bare picture to move it, never past its edge.
	const [sx, sy] = [stage.x + stage.width - 20, stage.y + 14];
	await page.mouse.move(sx, sy);
	await page.mouse.down();
	await page.mouse.move(sx - 200, sy + 40, {steps: 5});
	await page.mouse.up();
	const moved = await img.boundingBox();
	assert.ok(Math.abs(moved.x - (now.x - 200)) < 3, 'moved with the pointer');
	await page.mouse.move(sx, sy);
	await page.mouse.down();
	await page.mouse.move(sx - 5000, sy - 3000, {steps: 5});
	await page.mouse.up();
	now = await img.boundingBox();
	assert.ok(Math.abs(now.x + now.width - (stage.x + stage.width)) < 2 && Math.abs(now.y + now.height - (stage.y + stage.height)) < 2, 'stops at the picture\'s edge');
	assert.deepEqual(state.writes, []);

	// Ctrl and the wheel zoom about the pointer: the point under it stays there.
	const [wx, wy] = await at(page, 0.8, 0.8);
	await page.mouse.move(wx, wy);
	await page.keyboard.down('Control');
	await page.mouse.wheel(0, -200);
	await page.keyboard.up('Control');
	await page.waitForFunction(width => document.querySelector('.stage img').getBoundingClientRect().width > width + 10, now.width);
	const [ax, ay] = await at(page, 0.8, 0.8);
	assert.ok(Math.abs(ax - wx) < 2 && Math.abs(ay - wy) < 2, 'zoomed about the pointer');

	// Drawn while zoomed and moved, a line's points are still parts of the whole picture.
	await button(page, 'Add line').click();
	await press(page, 0.7, 0.75);
	await press(page, 0.9, 0.9);
	await page.keyboard.press('Enter');
	// A corner dragged while zoomed lands under the pointer too.
	await drag(page, [0.9, 0.9], [0.95, 0.85]);
	// The keys zoom as well: 0 shows the whole picture again.
	await page.locator('.stage svg').click({position: {x: 5, y: 5}});
	await page.keyboard.press('-');
	await page.keyboard.press('0');
	await page.getByRole('status', {name: 'Zoom, 1×'}).waitFor();
	const body = await save(page, state);
	const points = body.lines[1].points;
	assert.ok(Math.abs(points[0][0] - 0.7) < 0.004 && Math.abs(points[0][1] - 0.75) < 0.01, `first ${points[0]}`);
	assert.ok(Math.abs(points[1][0] - 0.95) < 0.004 && Math.abs(points[1][1] - 0.85) < 0.01, `second ${points[1]}`);
});

test('Zones: undo and redo walk every change, by button and by key', async t => {
	const {page, state} = await open(t);
	await ready(page);
	assert.ok(await button(page, 'Undo').isDisabled());
	assert.ok(await button(page, 'Redo').isDisabled());
	await shapeRow(page, 'a1street').getByLabel('Area name').fill('Road');
	await shapeRow(page, 'a1street').getByLabel('Area name').pressSequentially(' east');
	await button(page, 'Delete Porch').click();
	await button(shapeRow(page, 'l1proper'), 'Flip inside').click();
	assert.equal(await page.getByLabel('Area name').count(), 3);

	await button(page, 'Undo').click();
	await button(page, 'Undo').click();
	assert.equal(await page.getByLabel('Area name').count(), 4, 'the deleted area is back');
	assert.equal(await shapeRow(page, 'a1street').getByLabel('Area name').inputValue(), 'Road east');
	// Typing a name is one step, and Ctrl Z works from a shape's field and from the page.
	await shapeRow(page, 'a1street').getByLabel('Area name').focus();
	await page.keyboard.press('Control+z');
	assert.equal(await shapeRow(page, 'a1street').getByLabel('Area name').inputValue(), 'Street');
	await saved(page).getByText('Revision 3').waitFor();
	assert.ok(await button(page, 'Save').isDisabled(), 'back at the stored shapes: nothing to save');
	assert.ok(await button(page, 'Undo').isDisabled());

	await page.locator('h1').click();
	await page.keyboard.press('Control+Shift+z');
	await page.keyboard.press('Control+y');
	assert.equal(await shapeRow(page, 'a1street').getByLabel('Area name').inputValue(), 'Road east');
	assert.equal(await page.getByLabel('Area name').count(), 3);
	await button(page, 'Redo').click();
	assert.ok(await button(page, 'Redo').isDisabled());
	await saved(page).getByText('Unsaved changes').waitFor();
	// A new change ends what could be done again.
	await button(page, 'Undo').click();
	await shapeRow(page, 'a2lawn00').getByLabel('Kind of Front lawn').selectOption('other');
	assert.ok(await button(page, 'Redo').isDisabled());
	assert.deepEqual(state.writes, []);
	const body = await save(page, state);
	assert.deepEqual(body.areas.map(area => area.name), ['Road east', 'Front lawn', 'Driveway']);
	assert.equal(body.lines[0].inside, 'right');
	assert.ok(await button(page, 'Undo').isDisabled(), 'a save starts afresh');
});

test('Zones: ? lists the editor\'s keys first, with those of the other views, and takes the keys while it is open', async t => {
	const {page, state} = await open(t);
	await ready(page);
	await shapeRow(page, 'a1street').getByRole('button', {name: 'Show Street on the picture'}).click();
	await page.keyboard.press('?');
	const sheet = page.getByRole('dialog', {name: 'Keyboard shortcuts'});
	await sheet.waitFor();
	const titles = await sheet.locator('h3').allTextContents();
	assert.deepEqual(titles.slice(0, 3), ['Zones: drawing a shape', 'Zones: a chosen shape', 'Zones: the picture and your changes']);
	assert.ok(titles.includes('The list') && titles.includes('The player'), 'one sheet for every Cameras view');
	for (const text of ['Put a point at the cross', 'Finish the shape', 'Remove the last point', 'Go from corner to corner', 'Add a corner after this one', 'Remove the corner', 'The whole picture again', 'Undo, and do again']) {
		await sheet.getByText(text, {exact: true}).waitFor();
	}
	assert.equal(await page.evaluate(() => document.activeElement?.textContent), 'Done');
	// Under the sheet Esc closes the sheet and the shape stays chosen; no key reaches the editor.
	await page.keyboard.press('+');
	await page.keyboard.press('Escape');
	await sheet.waitFor({state: 'detached'});
	assert.equal(await shapeRow(page, 'a1street').getAttribute('data-picked'), '');
	assert.equal(await button(page, 'Zoom out').isDisabled(), true, 'the picture was not zoomed under the sheet');
	// In a name field "?" is a character.
	await shapeRow(page, 'a1street').getByLabel('Area name').focus();
	await page.keyboard.press('End');
	await page.keyboard.type('?');
	assert.equal(await sheet.count(), 0);
	assert.equal(await shapeRow(page, 'a1street').getByLabel('Area name').inputValue(), 'Street?');
	assert.equal(writes(state, 'cameras/porch/zones').length, 0);
});

test('Zones: leaving with unsaved shapes asks first, for a view, a camera and a half-drawn shape', async t => {
	const {page, state} = await open(t);
	await ready(page);
	// Nothing changed: leaving is free.
	await view(page, 'Live').click();
	await page.waitForURL(url => url.pathname === '/cameras/live');
	await view(page, 'Zones').click();
	await ready(page);

	await button(page, 'Delete Porch').click();
	await shapeRow(page, 'a1street').getByLabel('Area name').fill('Road');
	await button(page, 'Add line').click();
	await press(page, 0.2, 0.9);
	await page.keyboard.press('Escape');
	await button(page, 'Add area').click();
	await press(page, 0.2, 0.9);

	await view(page, 'Settings').click();
	const ask = dialog(page);
	await ask.getByRole('heading', {name: 'Leave without saving?'}).waitFor();
	await ask.getByText('The changes to Front porch\'s zones are only on this page. Leaving discards them.').waitFor();
	assert.deepEqual(await ask.locator('.facts li').allTextContents(), ['Changed shapes1', 'Deleted shapes1', 'The area being drawn1 point']);
	assert.equal(await page.evaluate(() => document.activeElement.textContent), 'Keep editing', 'the safe answer has the focus');
	await button(ask, 'Keep editing').click();
	assert.equal(new URL(page.url()).pathname, '/cameras/zones');
	assert.equal(await page.getByLabel('Area name').first().inputValue(), 'Road', 'the drawing is still there');
	await page.locator('.draw-bar').getByText('1 point, at least 3.').waitFor();
	await page.keyboard.press('Escape');
	await page.locator('.draw-bar').waitFor({state: 'detached'});

	// Another camera asks too, and Esc keeps editing.
	await button(page, 'Back yard').click();
	await ask.getByRole('heading', {name: 'Leave without saving?'}).waitFor();
	await page.keyboard.press('Escape');
	await ask.waitFor({state: 'detached'});
	assert.equal(await button(page, 'Front porch').getAttribute('aria-pressed'), 'true');
	assert.equal(await page.getByLabel('Area name').count(), 3);

	// A reload or a closed tab is the browser's question.
	const asked = await new Promise(resolve => {
		page.once('dialog', async prompt => { resolve(prompt.type()); await prompt.dismiss(); });
		page.reload().catch(() => {});
	});
	assert.equal(asked, 'beforeunload');
	assert.equal(await page.getByLabel('Area name').count(), 3);

	await button(page, 'Back yard').click();
	await button(ask, 'Discard changes').click();
	await page.waitForURL(url => url.searchParams.get('cam') === 'yard');
	await page.getByRole('heading', {name: 'No zones on Back yard yet'}).waitFor();
	// The discarded changes are gone, and leaving is free again.
	await button(page, 'Front porch').click();
	await page.getByLabel('Area name').first().waitFor();
	assert.deepEqual(await page.getByLabel('Area name').evaluateAll(list => list.map(el => el.value)), ['Street', 'Front lawn', 'Driveway', 'Porch']);
	await view(page, 'Live').click();
	await page.waitForURL(url => url.pathname === '/cameras/live');
	assert.deepEqual(state.writes, []);
});

test('Zones: Save offers to apply the shapes to stored events, with progress and a result', async t => {
	const {page, state} = await open(t);
	// The worker's job takes three looks to finish.
	const job = {starts: 0, looks: 0};
	await page.route(origin + '/api/camera-events/cameras/porch/retag', route => {
		job.starts += 1;
		return route.fulfill({json: {running: true, camera: 'porch', total: 7, done: 0}});
	});
	await page.route(origin + '/api/camera-events/retag', route => {
		job.looks += 1;
		return route.fulfill({json: job.looks < 3
			? {running: true, camera: 'porch', total: 7, done: job.looks * 3}
			: {running: false, camera: 'porch', total: 7, done: 7, seconds: 1.4, tagged: 4, unchanged: 2, busy: 1}});
	});
	await ready(page);
	const applyNow = button(page, 'Apply to stored events');
	await page.getByText('Front porch has 7 stored events. They keep their tags until the saved shapes are applied to them.').waitFor();
	await shapeRow(page, 'a1street').getByLabel('Area name').fill('Road');
	await page.getByText('Front porch has 7 stored events. Save before applying the shapes to them.').waitFor();
	assert.ok(await applyNow.isDisabled(), 'unsaved shapes cannot be applied');

	await button(page, 'Save').click();
	await toast(page, 'Saved as revision 4. New events on Front porch are tagged with these shapes.').waitFor();
	const ask = dialog(page);
	await ask.getByRole('heading', {name: 'Apply the zones to 7 stored events?'}).waitFor();
	await ask.getByText(/No video is read or changed\./).waitFor();
	await button(ask, 'Not now').click();
	assert.equal(job.starts, 0);

	// The standing button asks the same question.
	await applyNow.click();
	await button(ask, 'Apply to 7 events').click();
	const progress = page.locator('.toast.busy');
	await progress.getByText(/Applying the zones: \d of 7 stored events…/).waitFor();
	assert.equal(await progress.getByRole('progressbar').getAttribute('aria-valuemax'), '7');
	assert.equal(await progress.getByRole('button', {name: 'Stop'}).count(), 0, 'the worker cannot stop this job');
	await button(page, 'Applying…').waitFor();
	assert.ok(await button(page, 'Applying…').isDisabled());
	// The owner moves on; the result follows.
	await view(page, 'Live').click();
	await toast(page, 'The zones were applied to 7 stored events in 1.4 s: 4 changed, 2 already right, 1 busy (they are tagged when their analysis finishes).').waitFor();
	assert.equal(job.starts, 1);
	assert.equal(await page.locator('.toast.busy').count(), 0);
});

test('Zones: a refused save says why and keeps the drawing; a refused job says so', async t => {
	const {page, state} = await open(t);
	await ready(page);
	await shapeRow(page, 'a1street').getByLabel('Area name').fill('Road');
	state.refuse['PUT cameras/porch/zones'] = {status: 422, detail: 'The area “Road” is too small or has no inside'};
	await button(page, 'Save').click();
	await page.locator('.toast.bad').getByText('Not saved: The area “Road” is too small or has no inside').waitFor();
	await saved(page).getByText('Unsaved changes').waitFor();
	assert.equal(await shapeRow(page, 'a1street').getByLabel('Area name').inputValue(), 'Road');

	// Changed somewhere else meanwhile: the drawing stays, and the stored shapes are one question away.
	state.zones.porch = {...state.zones.porch, revision: 9, areas: state.zones.porch.areas.slice(0, 2)};
	state.refuse['PUT cameras/porch/zones'] = {status: 409, detail: 'The shapes were changed'};
	await button(page, 'Save').click();
	const conflict = page.locator('.toast.bad').filter({hasText: 'changed somewhere else'});
	await conflict.getByText('Not saved: these shapes were changed somewhere else after this page read them. Your drawing is still here.').waitFor();
	assert.equal(await page.getByLabel('Area name').count(), 4);
	await button(conflict, 'Load the stored shapes').click();
	await dialog(page).getByRole('heading', {name: 'Load the stored shapes?'}).waitFor();
	assert.deepEqual(await dialog(page).locator('.facts li').allTextContents(), ['Changed shapes1']);
	await button(dialog(page), 'Discard changes').click();
	await saved(page).getByText('Revision 9').waitFor();
	assert.equal(await page.getByLabel('Area name').count(), 2);

	delete state.refuse['PUT cameras/porch/zones'];
	state.refuse['POST cameras/porch/retag'] = {status: 409, detail: 'Events are already being tagged'};
	// A failure stays until it is dismissed.
	while (await page.locator('.toast.bad').count()) await button(page.locator('.toast.bad').first(), 'Dismiss').click();
	await button(page, 'Apply to stored events').click();
	await button(dialog(page), 'Apply to 7 events').click();
	await page.locator('.toast.bad').getByText('The zones were not applied to Front porch\'s stored events: Events are already being tagged.').waitFor();
	await button(page, 'Apply to stored events').waitFor();
	assert.equal(writes(state, 'cameras/porch/zones').length, 2, 'only the two refused saves were sent');
});

test('Zones: the Picture choice is the camera\'s own newest events, asked of the worker, whatever the Events view shows', async t => {
	const {page} = await dashboard(browser, t, 1366);
	const state = await cameraService(page);
	// The Events view is filtered to one verdict first: its list is a page of that filter.
	await page.goto(origin + '/cameras?level=concern');
	await page.locator('[data-stop]').first().waitFor();
	await view(page, 'Zones').click();
	await ready(page);
	const choice = page.getByLabel('Picture to draw on');
	const porch = state.events.filter(event => event.camera === 'porch').map(event => event.id).sort().reverse();
	assert.ok(porch.length > 3, 'the invented porch has several events');
	await page.waitForFunction(n => document.querySelectorAll('[aria-label="Picture to draw on"] option').length === n, porch.length + 1);
	assert.deepEqual(await choice.locator('option').evaluateAll(list => list.map(option => option.value)), ['live', ...porch]);
	assert.ok(state.asked.includes('events/page?cam=porch&limit=60'), 'asked with the camera as the filter');
	assert.deepEqual(state.asked.filter(path => /^events\?/.test(path)), [], 'the old list route is not used');

	// The other camera has its own, and none of the porch's.
	await button(page.getByRole('group', {name: 'Camera'}), 'Back yard').click();
	const yard = state.events.filter(event => event.camera === 'yard').map(event => event.id).sort().reverse();
	await page.waitForFunction(n => document.querySelectorAll('[aria-label="Picture to draw on"] option').length === n, yard.length + 1);
	assert.deepEqual(await choice.locator('option').evaluateAll(list => list.map(option => option.value)), ['live', ...yard]);

	// An event that is deleted elsewhere leaves the choice at the next look at the worker.
	state.bin(yard[0]);
	await page.waitForFunction(n => document.querySelectorAll('[aria-label="Picture to draw on"] option').length === n, yard.length, {timeout: 9000});
	assert.ok(!(await choice.locator('option').evaluateAll(list => list.map(option => option.value))).includes(yard[0]));
});

test('Zones: arriving from an event draws on its picture with the paths its subjects took, and Save applies to it', async t => {
	const {page, state} = await open(t, {query: `?cam=porch&from=${ids.NIGHT}`});
	await ready(page);
	const banner = page.locator('.banner.info');
	await banner.getByText('Drawing on the picture from the 03:21 Front porch event.').waitFor();
	await banner.getByText('The dotted lines are where its subjects walked. Saving applies the zones to that event again.').waitFor();
	assert.equal(await banner.getByRole('link', {name: 'Back to the event'}).getAttribute('href'), `/cameras?event=${ids.NIGHT}`);
	assert.match(await page.locator('.stage img').getAttribute('src'), new RegExp(`events/${ids.NIGHT}/thumb\\.jpg$`));
	assert.equal(await page.getByLabel('Picture to draw on').inputValue(), ids.NIGHT);
	assert.ok((await page.getByLabel('Picture to draw on').locator('option:checked').textContent()).includes('the event you came from'));

	// The person's path, as the bottom middle of its box: from the street down to the porch. The parked car has none.
	const trail = page.locator('.stage .trail');
	assert.equal(await trail.count(), 1);
	const img = await page.locator('.stage img').boundingBox();
	const points = (await trail.getAttribute('points')).split(' ').map(pair => pair.split(',').map(Number));
	const stage = await page.locator('.stage').boundingBox();
	const first = [(points[0][0] + stage.x - img.x) / img.width, (points[0][1] + stage.y - img.y) / img.height];
	const last = [(points.at(-1)[0] + stage.x - img.x) / img.width, (points.at(-1)[1] + stage.y - img.y) / img.height];
	assert.ok(Math.abs(first[0] - 0.32) < 0.01 && Math.abs(first[1] - 0.5) < 0.01, `starts at ${first}`);
	assert.ok(Math.abs(last[0] - 0.11) < 0.01 && Math.abs(last[1] - 0.95) < 0.01, `ends at ${last}`);
	assert.equal(await button(page, 'Paths').getAttribute('aria-pressed'), 'true');
	await button(page, 'Paths').click();
	assert.equal(await trail.count(), 0);
	await button(page, 'Paths').click();

	// A line drawn across the path, then Save: the shapes are stored and applied to that event.
	await button(page, 'Add line').click();
	await press(page, 0.05, 0.7);
	await press(page, 0.3, 0.7);
	await page.keyboard.press('Enter');
	await button(page, 'Save').click();
	await toast(page, 'Saved as revision 4. New events on Front porch are tagged with these shapes. They were applied to the 03:21 event.').waitFor();
	assert.equal(writes(state, 'cameras/porch/zones').length, 1);
	assert.equal(writes(state, `events/${ids.NIGHT}/retag`).length, 1);
	await button(dialog(page), 'Not now').click();
	// The live picture can be chosen instead; the banner and the paths go with the event's picture.
	await page.getByLabel('Picture to draw on').selectOption('live');
	await banner.waitFor({state: 'detached'});
	assert.match(await page.locator('.stage img').getAttribute('src'), /live\.jpg\?camera=porch&boxes=false/);
	assert.equal(await button(page, 'Paths').count(), 0);
	// Another camera does not take the event along.
	await button(page, 'Back yard').click();
	await page.getByRole('heading', {name: 'No zones on Back yard yet'}).waitFor();
	assert.equal(new URL(page.url()).search, '?cam=yard');
});

test('Zones: a camera without shapes says what that costs and starts a drawing; trouble reading says so', async t => {
	const {page, state} = await open(t, {query: '?cam=yard'});
	await page.getByRole('heading', {name: 'No zones on Back yard yet'}).waitFor();
	await page.getByText('Until there are some, events on this camera cannot say where a subject was, and an unidentified person is always notable.').waitFor();
	assert.equal(await button(page, 'Apply to stored events').count(), 0, 'nothing saved yet to apply');
	await button(page, 'Draw an area').click();
	await page.locator('.draw-bar').getByText('Press the corners of the area, in order.').waitFor();
	assert.equal(await page.getByRole('heading', {name: 'No zones on Back yard yet'}).count(), 0);
	for (const point of [[0.2, 0.3], [0.8, 0.3], [0.5, 0.9]]) await press(page, ...point);
	await button(page, 'Finish area').click();
	const body = await save(page, state, 'yard');
	assert.equal(body.revision, 0);
	assert.equal(body.areas.length, 1);
	assert.equal(body.areas[0].name, 'Area 1');

	state.refuse['GET cameras/porch/zones'] = {status: 500, detail: 'the shapes file could not be read'};
	await button(dialog(page), 'Not now').click();
	await button(page, 'Front porch').click();
	await page.getByRole('heading', {name: 'This camera\'s shapes could not be read'}).waitFor();
	await page.getByText('the shapes file could not be read').waitFor();
	assert.equal(await button(page, 'Add area').count(), 0, 'no editor over shapes that were not read');
	delete state.refuse['GET cameras/porch/zones'];
	await button(page, 'Try again').click();
	await page.getByLabel('Area name').first().waitFor();
});

test('Zones on a phone: a picture tall enough to draw on, moved by a finger, with 44 px controls', async t => {
	const {page, state} = await open(t, {width: 390, options: {hasTouch: true}});
	await ready(page);
	const stage = await page.locator('.stage').boundingBox();
	const img = await page.locator('.stage img').boundingBox();
	assert.ok(stage.height >= 200, `the picture's window is ${stage.height} px tall`);
	assert.ok(Math.abs(img.height - stage.height) < 2 && img.width > stage.width * 2, 'it fills the height and shows a part of the 32:9 picture');
	assert.equal(await button(page, 'Fill').getAttribute('aria-pressed'), 'true');
	assert.ok(Math.abs((img.x + img.width / 2) - (stage.x + stage.width / 2)) < 2, 'from its middle');

	// A finger moves it sideways.
	const drag = async (dx) => {
		const client = await page.context().newCDPSession(page);
		const y = stage.y + 30, x = stage.x + stage.width / 2;
		const touch = (type, tx) => client.send('Input.dispatchTouchEvent', {type, touchPoints: type === 'touchEnd' ? [] : [{x: tx, y}]});
		await touch('touchStart', x);
		for (let i = 1; i <= 4; i++) await touch('touchMove', x + (dx * i) / 4);
		await touch('touchEnd');
	};
	await drag(-120);
	const moved = await page.locator('.stage img').boundingBox();
	assert.ok(Math.abs(moved.x - (img.x - 120)) < 4, `moved by the finger: ${moved.x - img.x}`);

	// Whole shows all of it; Fill returns.
	await button(page, 'Whole').click();
	const whole = await page.locator('.stage img').boundingBox();
	assert.ok(Math.abs(whole.width - stage.width) < 3);
	await button(page, 'Fill').click();

	// A tap chooses a shape; its corners are 44 px to the touch and drag under a finger.
	const [lx, ly] = await at(page, 0.5, 0.6);
	await page.touchscreen.tap(lx, ly);
	assert.equal(await shapeRow(page, 'a2lawn00').getAttribute('data-picked'), '');
	const hit = await handles(page).nth(1).locator('.hit').boundingBox();
	assert.ok(hit.width >= 43.9 && hit.height >= 43.9, `a corner is ${hit.width} px to the touch`);
	await page.touchscreen.tap(...await at(page, 0.5, 0.15));

	// A shape chosen in the list is brought into sight.
	await button(page, 'Show Driveway on the picture').click();
	const inSight = await handles(page).locator('.knob').evaluateAll(list => {
		const view = document.querySelector('.stage').getBoundingClientRect();
		return list.map(el => el.getBoundingClientRect()).filter(box => box.left + box.width / 2 >= view.left && box.left + box.width / 2 <= view.right).length;
	});
	assert.equal(inSight, 4, 'all four corners of the driveway are in the window');
	await page.keyboard.press('Escape');

	// Every control is tall enough for a thumb.
	for (const name of ['Add area', 'Add line', 'Undo', 'Redo', 'Save', 'Zoom in', 'Zoom out', 'Whole', 'Fill', 'Front porch', 'Back yard', 'Show Street on the picture', 'Delete Street', 'Flip inside', 'Apply to stored events']) {
		const box = await button(page, name).first().boundingBox();
		assert.ok(box.height >= 44, `${name} is ${box.height} px tall`);
		if (['Undo', 'Redo', 'Zoom in', 'Zoom out', 'Show Street on the picture', 'Delete Street'].includes(name)) assert.ok(box.width >= 44, `${name} is ${box.width} px wide`);
	}
	for (const label of ['Area name', 'Kind of Street', 'Picture to draw on']) assert.ok((await page.getByLabel(label).first().boundingBox()).height >= 44, label);
	assert.ok(await overflow(page) <= 0, 'no sideways scroll');

	// Draw by taps, save, and the question is a dialog with full-width answers.
	await button(page, 'Add area').click();
	for (const point of [[0.7, 0.8], [0.8, 0.8], [0.75, 0.95]]) await page.touchscreen.tap(...await at(page, ...point));
	await button(page, 'Finish area').click();
	const body = await save(page, state);
	assert.equal(body.areas.length, 5);
	assert.ok(Math.abs(body.areas[4].points[0][0] - 0.7) < 0.004 && Math.abs(body.areas[4].points[2][1] - 0.95) < 0.01, 'the taps land where they were made, in the moved picture');
	await dialog(page).getByRole('heading', {name: 'Apply the zones to 7 stored events?'}).waitFor();
	assert.ok(await overflow(page) <= 0);
	await button(dialog(page), 'Apply to 7 events').click();
	await toast(page, /The zones were applied to 1 stored event in 0.2 s: 1 changed, 0 already right\./).waitFor();
});
