// The list side of the owner's corrections, against the in-memory camera
// worker: the "Corrected by you" chip with its count and its place in the
// address, the mark on a row whose level is the owner's, a subject the owner
// called "not an animal" (under no kind, in no kind's count, its box in no
// kind's colour), and "Right" over a selection, which leaves such a level.
// Invented data only (fixtures-event-view.js). Rebuild before running: the
// pages are loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { cameraService, dashboard, origin, poll, settled, shown, until } from './cameras-harness.js';
import { accepted } from './corrections-harness.js';
import { at } from './fixtures-cameras.js';
import { events, ids, service } from './fixtures-event-view.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

// 06:10 on 12 January at home, where the newest invented event began at 06:03.
const NOW = new Date('2027-01-12T14:10:00Z');
const ALL = events.map(event => event.id);
const button = (scope, name) => scope.getByRole('button', {name, exact: true});
const row = (page, id) => page.locator(`[data-event="${id}"]`);
const line = (page, id) => page.locator('li.row', {has: row(page, id)});
const chip = (page, name) => page.locator('.chip:not(.menu)').filter({hasText: new RegExp(`^\\s*${name}\\s*[\\d,]*\\s*$`)});
const count = async (page, name) => Number((await chip(page, name).locator('.n:not(.wait)').innerText()).replaceAll(',', ''));
const counts = (page, name, n) => until(() => count(page, name), n, name);
const rows = (page, list, why) => until(() => shown(page), list, why);
const query = page => new URL(page.url()).search;
const toast = (page, text) => page.locator('.toast', {hasText: text});
const bar = page => page.getByRole('region', {name: 'Actions for the selected events'});
const tick = (page, id) => line(page, id).locator('.pick input');
const find = (state, id) => state.events.find(event => event.id === id);
const overflow = page => page.locator('main').evaluate(el => Math.max(el.scrollWidth - el.clientWidth, document.documentElement.scrollWidth - innerWidth));
const MINE = 'Corrected by you';

// "It should have been No concern" on the notable event of the side gate.
const shouldBeNone = state => {
	find(state, ids.TALL).feedback = {right: false, note: '', should: 'none', at: at(ids.TALL, 7200000)};
};
// A request as the event view sends it: the in-memory worker writes the correction as the real one does.
const send = (page, method, path, body) => page.evaluate(async ([method, path, body]) => {
	const answer = await fetch(`/api/camera-events/${path}`, {method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
	return answer.status;
}, [method, path, body]);

async function open(t, {width = 1366, storing = true, prepare, query = '', touch = false} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'Asia/Tokyo', hasTouch: touch});
	await page.clock.setFixedTime(NOW);
	const state = await cameraService(page, service());
	if (storing) Object.assign(state.health, accepted());
	prepare?.(state);
	await page.goto(origin + '/cameras' + query);
	await page.locator('.list .list-head .what').waitFor();
	await settled(page);
	return {page, state};
}

test('"Corrected by you" lists what the owner corrected, counts it, and is in the address like the other filters', async t => {
	const {page, state} = await open(t, {prepare: shouldBeNone});
	assert.equal(await count(page, MINE), 1);
	assert.equal(await chip(page, MINE).getAttribute('aria-pressed'), 'false');
	const animals = await count(page, 'Animal');

	// The owner says that the "animal" of the 22:10 back yard event is no animal.
	assert.equal(await send(page, 'PUT', `events/${ids.WRONG}/subjects/s1/species`, {wrong: true, species: 'none'}), 200);
	assert.deepEqual(find(state, ids.WRONG).clear_labels, {object: 1}, 'as the worker counts it');
	await poll(page);
	await counts(page, MINE, 2);
	await counts(page, 'Animal', animals - 1);

	// Its row: no animal, no person, no vehicle; the box in none of the kinds' colours; what the owner did at the end.
	const thing = line(page, ids.WRONG);
	assert.equal(await thing.locator('.kind').count(), 0, 'no kind chip');
	assert.equal(await thing.locator('.identity, .who').count(), 0, 'nobody to name');
	const box = thing.locator('.thumb .box');
	assert.equal(await box.getAttribute('data-kind'), 'object');
	const colours = await page.evaluate(() => ['--kind-person', '--kind-vehicle', '--kind-animal'].map(name => {
		const probe = document.body.appendChild(document.createElement('i'));
		probe.style.color = `var(${name})`;
		const colour = getComputedStyle(probe).color;
		probe.remove();
		return colour;
	}));
	assert.ok(!colours.includes(await box.evaluate(el => getComputedStyle(el).borderTopColor)), 'not a person\'s, a vehicle\'s or an animal\'s colour');
	assert.match(await thing.locator('.l2').innerText(), /you said wrong · you corrected what it was$/);
	// The kind chips do not list it.
	await chip(page, 'Animal').click();
	await until(() => query(page), '?has=animal');
	await settled(page);
	assert.ok(!(await shown(page)).includes(ids.WRONG), 'not under Animal');
	await chip(page, 'Animal').click();
	await until(() => query(page), '');

	// The filter: in the address, "and" with the others, and the other chips count within it.
	await chip(page, MINE).click();
	await until(() => query(page), '?corrected=1');
	await rows(page, [ids.TALL, ids.WRONG], 'the two corrected events, newest first');
	assert.equal(await chip(page, MINE).getAttribute('aria-pressed'), 'true');
	await counts(page, MINE, 2);
	await counts(page, 'Concern', 1);
	await counts(page, 'Animal', 1);
	assert.ok(state.asked.some(path => /events\/page\?.*corrected=1/.test(path)), 'the worker is asked for them');
	await chip(page, 'Concern').click();
	await until(() => query(page), '?corrected=1&level=concern');
	await rows(page, [ids.WRONG]);
	await counts(page, MINE, 1);

	// A reload keeps it; "Clear filters" takes it away with the rest.
	await page.reload();
	await page.locator('.list .list-head .what').waitFor();
	await settled(page);
	await rows(page, [ids.WRONG]);
	assert.equal(await chip(page, MINE).getAttribute('aria-pressed'), 'true');
	await button(page, 'Clear filters').click();
	await until(() => query(page), '');
	await rows(page, ALL);
	await counts(page, MINE, 2);
});

test('a row whose level is the owner\'s shows it as theirs, also when it is "No concern", with the verdict\'s own level beside it', async t => {
	const {page, state} = await open(t, {prepare: shouldBeNone});
	const mine = line(page, ids.TALL).locator('.mine');
	await mine.waitFor();
	assert.equal(await mine.locator('small').innerText(), 'Your answer');
	assert.equal(await mine.locator('.verdict').getAttribute('data-level'), 'none', 'the badge is the owner\'s level, which a row otherwise leaves out for "No concern"');
	assert.equal(await mine.getAttribute('title'), 'Your answer: No concern. The chat model said Notable.');
	assert.match(await row(page, ids.TALL).innerText(), /Your answer: No concern\. The chat model said Notable\./, 'and in the row\'s name for a screen reader');
	assert.equal(await line(page, ids.TALL).getAttribute('data-level'), 'none');
	assert.equal(find(state, ids.TALL).verdict.level, 'notable', 'the stored verdict is the model\'s');
	// No other row carries the mark, and a verdict of the model's own shows as before.
	assert.equal(await page.locator('li.row .mine').count(), 1);
	assert.equal(await line(page, ids.WRONG).locator('.verdict').getAttribute('data-level'), 'concern');
	assert.match(await line(page, ids.WRONG).locator('.l2').innerText(), /you said wrong$/);

	// The owner's level filters and counts as the level.
	await chip(page, 'Notable').click();
	await until(() => query(page), '?level=notable');
	await settled(page);
	assert.ok(!(await shown(page)).includes(ids.TALL), 'no longer among the notable ones');
});

test('"Right" over a selection leaves an event where the owner said what the verdict should have been, and says so', async t => {
	const {page, state} = await open(t, {prepare: shouldBeNone});
	await tick(page, ids.TALL).check();
	await tick(page, ids.YARD_LAST).check();
	await button(bar(page), 'Right').click();
	await toast(page, '1 event marked right. 1 skipped: you said what the verdict should have been.').waitFor();
	assert.deepEqual(state.started.map(job => [job.action, job.ids]), [['right', [ids.YARD_LAST]]], 'only the verdict that is the model\'s is sent');
	assert.deepEqual(find(state, ids.TALL).feedback.should, 'none', 'the owner\'s answer stays');
	await line(page, ids.YARD_LAST).getByText('you said right').waitFor();

	await button(bar(page), 'Right').click();
	await toast(page, 'Nothing to mark: 1 already marked right, and 1 where you said what the verdict should have been.').waitFor();
	await tick(page, ids.YARD_LAST).uncheck();
	await button(bar(page), 'Right').click();
	await toast(page, 'You said what this verdict should have been. Your answer stays.').waitFor();
	assert.equal(state.started.length, 1, 'nothing more was sent');
});

test('the chip is there only with a worker that stores corrections, and says so when nothing is corrected yet', async t => {
	// A worker from before: no chip, on any width.
	const old = await open(t, {storing: false});
	assert.equal(await chip(old.page, MINE).count(), 0);
	await old.page.close();

	const {page} = await open(t);
	assert.equal(await count(page, MINE), 0);
	assert.equal(await chip(page, MINE).getAttribute('data-zero'), '');
	await chip(page, MINE).click();
	await until(() => query(page), '?corrected=1');
	await page.getByRole('heading', {name: 'You have corrected no event'}).waitFor();
	await button(page, 'Show all events').click();
	await until(() => query(page), '');
	await rows(page, ALL);
});

test('on a phone the chip is in the row of chips, 44 px high, and a marked row fits the screen', async t => {
	const {page} = await open(t, {width: 390, touch: true, prepare: shouldBeNone});
	const mine = chip(page, MINE);
	await mine.scrollIntoViewIfNeeded();
	assert.ok((await mine.boundingBox()).height >= 43.5, 'a finger\'s target');
	assert.ok(await overflow(page) <= 0, 'nothing scrolls sideways');
	const marked = line(page, ids.TALL);
	await marked.scrollIntoViewIfNeeded();
	const [outer, inner] = [await marked.boundingBox(), await marked.locator('.mine').boundingBox()];
	assert.ok(inner.x + inner.width <= outer.x + outer.width + 0.5, 'the mark is inside its row');
	await mine.tap();
	await until(() => query(page), '?corrected=1');
	await rows(page, [ids.TALL]);
});
