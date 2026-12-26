// The Events list against an in-memory camera worker: days, rows, folded
// runs, filters, search, states, the keyboard and the two layouts.
// The worker filters, counts and pages, so the list follows a chip or a key
// after a round trip: `until` waits for what it should then hold.
// Invented data only. Rebuild before running: the pages are loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { cameraService, dashboard, ids, origin, poll, settled, shown, toEnd, until, walk } from './cameras-harness.js';
import { crowd, events as fixtureEvents } from './fixtures-cameras.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

// 06:10 on 12 January at home, where the newest invented event began at 06:03.
const NOW = new Date('2027-01-12T14:10:00Z');
const newest = (a, b) => (a.id < b.id ? 1 : -1);
// The eleven events of every kind, and a long quiet history before them.
const history = count => [...structuredClone(fixtureEvents), ...crowd(count, Date.UTC(2027, 0, 10, 18, 0))].sort(newest);

async function open(t, {width = 1366, change, query = '', touch = false, wait = true} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'Asia/Tokyo', hasTouch: touch});
	await page.clock.setFixedTime(NOW);
	const state = await cameraService(page, change);
	await page.goto(origin + '/cameras' + query);
	if (wait) {
		await page.locator('.list .list-head .what').waitFor();
		await settled(page);
	}
	return {page, state};
}

const button = (page, name) => page.getByRole('button', {name, exact: true});
const row = (page, id) => page.locator(`[data-event="${id}"]`);
const line = (page, id) => page.locator('li.row', {has: row(page, id)});
const chip = (page, name) => page.locator('.chip:not(.menu)').filter({hasText: new RegExp(`^\\s*${name}\\s*[\\d,]+\\s*$`)});
const count = async (page, name) => Number((await chip(page, name).locator('.n:not(.wait)').innerText()).replaceAll(',', ''));
const menu = (page, id) => page.locator(`.chip.menu[data-menu="${id}"]`);
const option = (page, name) => page.getByRole('menuitemcheckbox', {name});
const head = page => page.locator('.list .list-head .what');
const search = page => page.getByRole('searchbox', {name: 'Search events'});
const query = page => new URL(page.url()).search;
const focused = page => page.evaluate(() => document.activeElement?.dataset.stop ?? document.activeElement?.tagName);
const overflow = page => page.locator('main').evaluate(el => el.scrollWidth - el.clientWidth);
// What the list holds once the worker has answered: the rows, the heading, a chip's count.
const rows = (page, list, why) => until(() => shown(page), list, why);
const says = (page, words) => until(() => head(page).innerText(), words);
const counts = (page, name, n) => until(() => count(page, name), n, name);

test('events are rows grouped by day, each day with its count and its strip', async t => {
	const {page, state} = await open(t);
	assert.equal(await head(page).innerText(), '11 events · 4 worth a look');
	const daysShown = await page.locator('.dayhead').evaluateAll(list => list.map(el => `${el.querySelector('h3').textContent} ${el.querySelector('.sum').textContent}`));
	assert.deepEqual(daysShown, [
		'Today Tue 12 Jan · 3 events · 1 worth a look',
		'Yesterday Mon 11 Jan · 5 events',
		'Sunday Sun 10 Jan · 3 events · 3 worth a look'
	]);
	await rows(page, fixtureEvents.map(event => event.id));
	// The list asks the worker for a page, whole days, with the counts.
	assert.ok(state.asked.includes('events/page?limit=50&days=1&counts=1'));
	assert.equal(state.count('events'), 0, 'never the whole list');

	// A full row: time on the home's clock, camera, night, verdict, sentence, who, where and how long.
	const night = line(page, ids.NIGHT);
	assert.equal(await night.locator('time').textContent(), '03:21');
	await night.getByText('Front porch', {exact: true}).waitFor();
	await night.getByLabel('At night').waitFor();
	await night.getByText('Notable', {exact: true}).waitFor();
	await night.getByText('A delivery was left at the door at 03:21 in the dark by a person who was not recognised.').waitFor();
	assert.equal(await night.locator('.who').getAttribute('data-who'), 'unknown');
	await night.getByText('at the door · 44 s').waitFor();
	// "No concern" gets no badge. A resident coming home still gets a full row.
	const arrival = line(page, ids.ARRIVAL);
	assert.equal(await arrival.locator('.verdict').count(), 0);
	assert.equal(await arrival.locator('.who').textContent(), 'Resident A');
	await arrival.getByText('3 vehicles', {exact: true}).waitFor();
	assert.equal(await arrival.getByLabel('At night').count(), 0);
	await line(page, ids.YARD_NEXT).getByText('1 animal', {exact: true}).waitFor();
	await line(page, ids.CONCERN).getByText('Concern', {exact: true}).waitFor();
	await line(page, ids.CONCERN).getByText('you said right').waitFor();
	await line(page, ids.NO_VERDICT).getByText('No verdict', {exact: true}).waitFor();
	await line(page, ids.NO_VERDICT).getByText('The chat model gave no verdict.').waitFor();
	// Recording and analysing replace the badge.
	await line(page, ids.RECORDING).getByText('Recording', {exact: true}).waitFor();
	await line(page, ids.RECORDING).getByText('Recording now.').waitFor();
	await line(page, ids.ANALYSING).getByText('Analysing', {exact: true}).waitFor();
	// A quiet event is one line.
	const street = line(page, ids.STREET);
	assert.ok(await street.evaluate(el => el.classList.contains('quiet')));
	assert.equal(await street.locator('.l1').textContent().then(text => text.replace(/\s+/g, ' ').trim()), '12:12 Front porch 2 vehicles on the street 21 s');
	await line(page, ids.EMPTY).getByText('nothing moved').waitFor();
	assert.ok((await street.boundingBox()).height < 60 && (await night.boundingBox()).height > 80);

	// The small picture: the crop around the subject, by its version, twice the size for a dense screen.
	const picture = night.locator('img');
	assert.equal(await picture.getAttribute('src'), `/api/camera-events/events/${ids.NIGHT}/thumb.jpg?kind=subject&size=1&v=2027011203211000`);
	assert.equal(await picture.getAttribute('srcset'), `/api/camera-events/events/${ids.NIGHT}/thumb.jpg?kind=subject&size=2&v=2027011203211000 2x`);
	assert.equal(await picture.getAttribute('loading'), 'lazy');
	assert.equal(await night.locator('.thumb .box').getAttribute('data-kind'), 'person');
	const slot = await night.locator('.thumb').boundingBox();
	assert.ok(Math.abs(slot.width / slot.height - 16 / 9) < 0.02, 'a 16:9 slot');
	// The whole view fills the slot; an event from before the small pictures gets its first picture.
	const whole = line(page, ids.EMPTY).locator('img');
	assert.match(await whole.getAttribute('src'), /kind=subject&size=1&v=/);
	assert.equal(await whole.evaluate(el => getComputedStyle(el).objectFit), 'cover');
	assert.equal(await line(page, ids.EMPTY).locator('.thumb .box').count(), 0);
	assert.equal(await line(page, ids.NO_VERDICT).locator('img').getAttribute('src'), `/api/camera-events/events/${ids.NO_VERDICT}/thumb.jpg`);
	assert.equal(await line(page, ids.NO_VERDICT).locator('img').getAttribute('srcset'), null);

	// No scores in the rows, and none of the camera maker's stream names.
	const text = await page.locator('.list').textContent() + await page.locator('.filters').textContent();
	assert.doesNotMatch(text, /clear|fluent/i);
	assert.doesNotMatch(text, /0\.\d\d/);

	// The strip: a lane per camera, a tick per event, coloured by what it is. A pointer aid only.
	const strips = page.locator('.strip');
	assert.equal(await strips.count(), 3);
	assert.equal(await strips.first().getAttribute('aria-hidden'), 'true');
	assert.deepEqual(await strips.nth(2).locator('.name').allInnerTexts(), ['Front porch', 'Back yard']);
	assert.equal(await page.locator('.tick').count(), 11);
	assert.ok(await page.locator(`[data-tick="${ids.CONCERN}"]`).evaluate(el => el.classList.contains('concern')));
	assert.ok(await page.locator(`[data-tick="${ids.NIGHT}"]`).evaluate(el => el.classList.contains('notable')));
	assert.ok(await page.locator(`[data-tick="${ids.ARRIVAL}"]`).evaluate(el => el.classList.contains('person')));
	assert.equal(await page.locator('.tick[tabindex="-1"]').count(), 11);
	assert.equal(await page.locator('.legend').count(), 1, 'one legend, under the first day');
	await page.locator(`[data-tick="${ids.ARRIVAL}"]`).click();
	await page.locator(`[data-open-event="${ids.ARRIVAL}"]`).waitFor();
	assert.equal(await page.locator(`[data-tick="${ids.ARRIVAL}"]`).getAttribute('data-open'), '');
	assert.equal(await line(page, ids.ARRIVAL).getAttribute('data-open'), '');
	assert.deepEqual(state.writes, []);
});

test('three or more quiet events in a row fold into one line, which opens and folds again', async t => {
	const events = history(120);
	const {page} = await open(t, {change: {events}});
	const runs = page.locator('li.run');
	const total = events.length;
	const all = events.map(event => event.id);
	// The heading counts every stored event, though the first page holds the newest days only.
	assert.match(await head(page).innerText(), new RegExp(`^${total} events · \\d+ worth a look$`));
	assert.ok(await runs.count() >= 2, 'runs near the top of the list');
	// Scrolled from top to end, the rows are fewer than half of the events: the rest are in runs.
	const rowsFolded = await walk(page);
	assert.ok(rowsFolded.length < total / 2, 'most of a quiet history is folded away');
	assert.ok(rowsFolded.every(id => all.includes(id)));
	const first = runs.first();
	const words = await first.innerText();
	assert.match(words.replace(/\s+/g, ' '), /^\d+ \d+ quiet events · \d\d:\d\d to \d\d:\d\d (\d+ with vehicles passing)?(, )?(\d+ with nothing moving)? Show$/);
	const held = Number(/(\d+) quiet events/.exec(words)[1]);
	assert.ok(held >= 3);
	// Show: its events are rows under it. Fold: they go again.
	const under = () => first.locator('~ li.row.quiet').count();
	const before = await under();
	await first.getByRole('button').click();
	assert.equal(await first.getByRole('button').getAttribute('aria-expanded'), 'true');
	assert.equal(await under(), before + held);
	await first.getByText('Fold').waitFor();
	await first.getByRole('button').click();
	assert.equal(await under(), before);
	// "Fold quiet" off shows every event, and the address remembers it.
	await button(page, 'Fold quiet').click();
	await page.waitForURL(url => url.search === '?fold=0');
	assert.equal(await runs.count(), 0);
	assert.deepEqual(await walk(page), all, 'every event is a row, from the top of the list to its end');
	assert.equal(await runs.count(), 0);
	await page.reload();
	await head(page).waitFor();
	await settled(page);
	assert.equal(await button(page, 'Fold quiet').getAttribute('aria-pressed'), 'false');
	assert.equal(await runs.count(), 0);
	await button(page, 'Fold quiet').click();
	await page.waitForURL(url => url.search === '');
	await until(async () => await runs.count() >= 2, true);
	// An event opened from a link is shown in the list: its run unfolds.
	const hidden = events.find(event => !fixtureEvents.some(known => known.id === event.id) && event.state === 'empty');
	assert.equal(await row(page, hidden.id).count(), 0);
	await page.goto(`${origin}/cameras?event=${hidden.id}`);
	await page.locator(`[data-open-event="${hidden.id}"]`).waitFor();
	await row(page, hidden.id).waitFor();
	assert.equal(await line(page, hidden.id).getAttribute('data-open'), '');
	await page.waitForFunction(id => {
		const box = document.querySelector(`[data-event="${id}"]`).getBoundingClientRect();
		const pane = document.querySelector('.list .pane-scroll').getBoundingClientRect();
		return box.top >= pane.top && box.bottom <= pane.bottom;
	}, hidden.id); // and its row is in sight
});

test('every chip narrows the list and counts what it would show; the address keeps the filters', async t => {
	const {page, state} = await open(t);
	const everything = fixtureEvents.map(event => event.id);
	// The counts with nothing set.
	for (const [name, n] of [['Worth a look', 4], ['Concern', 1], ['Notable', 2], ['No concern', 5], ['No verdict', 1], ['Person', 8], ['Vehicle', 3], ['Animal', 2]]) {
		assert.equal(await count(page, name), n, name);
	}
	await chip(page, 'Concern').click();
	await rows(page, [ids.CONCERN]);
	await says(page, '1 event matches · 1 worth a look');
	await page.waitForURL(url => url.search === '?level=concern');
	// The worker was asked for this list, with its counts. It is never filtered here.
	assert.ok(state.asked.includes('events/page?limit=50&days=1&counts=1&level=concern'));
	// "Or" within a group.
	await chip(page, 'Notable').click();
	await rows(page, [ids.NIGHT, ids.CONCERN, ids.AWAY]);
	await says(page, '3 events match · 3 worth a look');
	// "And" between groups: the other groups' counts follow, a chip's own group does not.
	assert.equal(await count(page, 'Vehicle'), 1);
	assert.equal(await count(page, 'Animal'), 0);
	assert.equal(await chip(page, 'Animal').getAttribute('data-zero'), '');
	assert.equal(await count(page, 'No concern'), 5);
	await chip(page, 'Vehicle').click();
	await rows(page, [ids.NIGHT]);
	assert.equal(await count(page, 'Concern'), 0);
	assert.equal(await chip(page, 'Concern').getAttribute('aria-pressed'), 'true', 'a pressed chip is not dimmed away');
	await page.waitForURL(url => url.search === '?level=concern%2Cnotable&has=vehicle');
	await button(page, 'Clear filters').click();
	await rows(page, everything);
	assert.equal(query(page), '');
	assert.equal(await button(page, 'Clear filters').count(), 0);

	for (const [name, list] of [['No verdict', [ids.NO_VERDICT]], ['Animal', [ids.ANALYSING, ids.YARD_NEXT]], ['Worth a look', [ids.NIGHT, ids.CONCERN, ids.AWAY, ids.NO_VERDICT]]]) {
		await chip(page, name).click();
		await rows(page, list, name);
		await chip(page, name).click();
		await rows(page, everything, name + ' off');
	}

	// The three menus: who, where, which camera.
	await menu(page, 'who').click();
	assert.deepEqual(await page.getByRole('menuitemcheckbox').evaluateAll(list => list.map(el => el.innerText.replace(/\s+/g, ' ').trim())),
		['Anyone recognised 2', 'Resident A 2', 'Unknown face 1', 'No usable face 4']);
	await option(page, /Unknown face/).click();
	await rows(page, [ids.NIGHT]);
	await option(page, /Resident A/).click();
	await rows(page, [ids.NIGHT, ids.YARD_FIRST, ids.ARRIVAL]);
	await page.keyboard.press('Escape');
	assert.match(await menu(page, 'who').innerText(), /^Who\s*2$/);
	await menu(page, 'tag').click();
	await option(page, /At the door/).click();
	await page.keyboard.press('Escape');
	await rows(page, [ids.NIGHT, ids.ARRIVAL]);
	assert.match(await menu(page, 'tag').innerText(), /^Where\s*At the door$/);
	await menu(page, 'cam').click();
	assert.equal(await option(page, /Back yard/).getAttribute('data-zero'), '');
	await option(page, /Front porch/).click();
	await page.keyboard.press('Escape');
	await page.waitForURL(url => url.searchParams.get('cam') === 'porch');
	await settled(page);
	assert.deepEqual(await shown(page), [ids.NIGHT, ids.ARRIVAL]);
	await chip(page, 'Worth a look').click();
	await rows(page, [ids.NIGHT]);
	assert.equal(await count(page, 'Worth a look'), 1);

	// A reload and a pasted link give the same list; Back does not walk through the filters.
	const address = query(page);
	assert.equal(address, '?who=unknown%2Cis%3AResident%2520A&tag=at_door&cam=porch&look=1');
	await page.reload();
	await head(page).waitFor();
	await rows(page, [ids.NIGHT]);
	assert.equal(await chip(page, 'Worth a look').getAttribute('aria-pressed'), 'true');
	assert.match(await menu(page, 'cam').innerText(), /Front porch/);
	await menu(page, 'who').click();
	assert.equal(await option(page, /Resident A/).getAttribute('aria-checked'), 'true');
	await page.keyboard.press('Escape');
	await row(page, ids.NIGHT).click();
	await page.locator(`[data-open-event="${ids.NIGHT}"]`).waitFor();
	await page.goBack();
	await page.locator('[data-open-event]').waitFor({state: 'detached'});
	assert.equal(query(page), address);
	// A link with a filter set, and one this page cannot read.
	await page.goto(`${origin}/cameras?has=animal&cam=yard,attic&level=loud`);
	await head(page).waitFor();
	await rows(page, [ids.ANALYSING, ids.YARD_NEXT]);
	assert.equal(state.count('events'), 0, 'never the whole list');
	assert.equal(await chip(page, 'Animal').getAttribute('aria-pressed'), 'true');
	assert.equal(await page.locator('.chip:not(.menu)[aria-pressed="true"]').count(), 1);
});

test('the search finds names, cameras and reasons, and takes the keys while it has the focus', async t => {
	const {page} = await open(t);
	const everything = fixtureEvents.map(event => event.id);
	await page.locator('main').focus();
	await page.keyboard.press('/');
	assert.equal(await page.evaluate(() => document.activeElement?.getAttribute('aria-label')), 'Search events');
	await page.keyboard.type('resident a');
	await page.waitForURL(url => url.searchParams.get('q') === 'resident a');
	await rows(page, [ids.YARD_NEXT, ids.YARD_FIRST, ids.ARRIVAL]);
	assert.equal(await head(page).innerText(), '3 events match · nothing needs a look');
	assert.equal(await count(page, 'No concern'), 3);
	assert.equal(await count(page, 'Animal'), 1);
	// Letters typed in the field are text, not shortcuts.
	await search(page).fill('');
	await page.keyboard.type('jkox?');
	assert.equal(await search(page).inputValue(), 'jkox?');
	assert.equal(await page.getByRole('dialog').count(), 0);
	assert.equal(await page.locator('[data-open-event]').count(), 0);
	await page.getByText('No event matches').waitFor();
	await page.getByText('The filters look at every stored event.').waitFor();
	await button(page, 'Clear filters').first().click();
	assert.equal(await search(page).inputValue(), '');
	await rows(page, everything);
	for (const [words, list] of [['back yard dark', [ids.CONCERN, ids.AWAY]], ['delivery', [ids.NIGHT]], ['porch door', [ids.NIGHT, ids.ARRIVAL]]]) {
		await search(page).fill(words);
		await page.waitForURL(url => url.searchParams.get('q') === words);
		await rows(page, list, words);
	}
	// A reload keeps the search. Esc clears it.
	await page.reload();
	await head(page).waitFor();
	assert.equal(await search(page).inputValue(), 'porch door');
	await rows(page, [ids.NIGHT, ids.ARRIVAL]);
	await search(page).focus();
	await page.keyboard.press('Escape');
	assert.equal(await search(page).inputValue(), '');
	await page.waitForURL(url => url.search === '');
	await rows(page, everything);
});

test('the list says why it is empty, shows what it is loading and when the share is away', async t => {
	// A quiet week: nothing is worth a look.
	const quiet = structuredClone(fixtureEvents).filter(event => [ids.ARRIVAL, ids.YARD_FIRST, ids.STREET, ids.EMPTY].includes(event.id));
	const {page, state} = await open(t, {change: {events: quiet}, query: '?look=1'});
	await page.getByRole('heading', {name: 'Nothing needs a look'}).waitFor();
	await page.getByText('None of the 4 stored events is a concern, notable, without a verdict or has an unknown face.').waitFor();
	assert.equal(await head(page).innerText(), '0 events match · nothing needs a look');
	assert.equal(await count(page, 'Worth a look'), 0);
	// With nothing open, the other pane says what to do.
	await page.getByRole('heading', {name: 'Choose an event'}).waitFor();
	await button(page, 'Show all events').click();
	await rows(page, quiet.map(event => event.id));
	assert.equal(query(page), '');
	// No match.
	await chip(page, 'Animal').click();
	await page.getByRole('heading', {name: 'No event matches'}).waitFor();
	await button(page, 'Clear filters').first().click();
	await rows(page, quiet.map(event => event.id));
	// No events at all.
	state.events = [];
	await poll(page);
	await page.getByRole('heading', {name: 'No events yet'}).waitFor();
	await page.getByRole('link', {name: 'Open Live to record 15 s'}).waitFor();
	assert.equal(await head(page).innerText(), '0 events · nothing needs a look');
	// The Events link counts every stored event.
	assert.equal(await page.locator('nav[aria-label="Camera views"] a[aria-current="page"] b').innerText(), '0');

	// Loading: a skeleton shaped like the list, and no claim about events.
	const slow = await open(t, {wait: false, change: {gates: {'GET health': new Promise(() => {})}}});
	const loading = slow.page.getByRole('status', {name: 'Loading the events'});
	await loading.waitFor();
	assert.equal(await loading.getAttribute('aria-busy'), 'true');
	assert.equal(await loading.locator('.sk').count(), 25);
	assert.equal(await slow.page.getByText(/No events yet|0 events/).count(), 0);

	// The share is away: a banner with the way to Storage, and the rows stored there are dimmed and say so.
	const away = await open(t, {change: {away: new Set([ids.AWAY, ids.CONCERN])}});
	away.state.health = {...away.state.health, archive: {...away.state.health.archive, available: false}};
	await poll(away.page);
	const banner = away.page.locator('.events > .banner');
	await banner.getByText('The recordings share is unavailable.').waitFor();
	await banner.getByText(/cannot be played or deleted until then/).waitFor();
	assert.equal(await banner.getByRole('link', {name: 'Storage'}).getAttribute('href'), '/cameras/settings#storage');
	await line(away.page, ids.AWAY).getByText('On the share, which is unavailable').waitFor();
	assert.ok(await line(away.page, ids.AWAY).locator('.thumb').evaluate(el => el.classList.contains('dim')));
	assert.equal(await line(away.page, ids.NIGHT).locator('.thumb.dim').count(), 0);
});

test('j and k walk the list, Enter and o open, and ? lists the shortcuts', async t => {
	const {page} = await open(t, {change: {events: history(60)}});
	await page.locator('main').focus();
	await page.keyboard.press('j');
	assert.equal(await focused(page), ids.RECORDING);
	await page.keyboard.press('j');
	await page.keyboard.press('j');
	assert.equal(await focused(page), ids.NIGHT);
	await page.keyboard.press('k');
	assert.equal(await focused(page), ids.ANALYSING);
	assert.equal(await page.locator('[data-open-event]').count(), 0, 'moving does not open');
	// Enter is the link's own key; o does the same.
	await page.keyboard.press('j');
	await page.keyboard.press('Enter');
	await page.locator(`[data-open-event="${ids.NIGHT}"]`).waitFor();
	// With an event open, j and k open the next one in its place: one step of Back leaves.
	await page.keyboard.press('j');
	await page.locator(`[data-open-event="${ids.YARD_NEXT}"]`).waitFor();
	await page.keyboard.press('j');
	await page.locator(`[data-open-event="${ids.YARD_FIRST}"]`).waitFor();
	await page.keyboard.press('k');
	await page.locator(`[data-open-event="${ids.YARD_NEXT}"]`).waitFor();
	await page.goBack();
	await page.locator('[data-open-event]').waitFor({state: 'detached'});
	// A folded run is a stop: o (or Enter) opens it, and its rows are stops then.
	const run = page.locator('li.run button').first();
	await run.focus();
	const key = await focused(page);
	await page.keyboard.press('o');
	assert.equal(await run.getAttribute('aria-expanded'), 'true');
	await page.keyboard.press('j');
	const inside = await focused(page);
	assert.notEqual(inside, key);
	assert.ok(await line(page, inside).evaluate(el => el.classList.contains('quiet')));
	await page.keyboard.press('o');
	await page.locator(`[data-open-event="${inside}"]`).waitFor();
	// The shortcuts sheet.
	await row(page, inside).focus();
	await page.keyboard.press('?');
	const sheet = page.getByRole('dialog', {name: 'Keyboard shortcuts'});
	await sheet.getByText('Next and previous event').waitFor();
	assert.equal(await page.evaluate(() => document.activeElement?.textContent), 'Done');
	await page.keyboard.press('j');
	assert.equal(await page.locator(`[data-open-event="${inside}"]`).count(), 1, 'no shortcut while a dialog is open');
	await page.keyboard.press('Escape');
	await sheet.waitFor({state: 'detached'});
});

test('the list is beside the open event on a wide screen, and one pane at a time on a phone', async t => {
	const {page} = await open(t, {width: 1440, change: {events: history(120)}});
	// Wide: both panes fill the height and scroll on their own; the page does not scroll.
	await row(page, ids.NIGHT).click();
	const event = page.locator(`[data-open-event="${ids.NIGHT}"]`);
	await event.waitFor();
	const list = await page.locator('.list').boundingBox();
	const view = await page.locator('.view').boundingBox();
	assert.ok(list.width >= 360 && list.width <= 460, 'the list is 360 to 460 px wide');
	assert.ok(view.x > list.x + list.width && Math.abs(view.y - list.y) < 2, 'the event is beside it');
	assert.ok(list.y < 260, 'the first event starts high on the screen');
	assert.equal(await page.locator('main').evaluate(el => el.scrollHeight - el.clientHeight), 0);
	assert.ok(await page.locator('.list .pane-scroll').evaluate(el => el.scrollHeight > el.clientHeight));
	assert.equal(await overflow(page), 0);
	// The day heading stays at the top of the list while its day scrolls.
	await page.locator('.list .pane-scroll').evaluate(el => el.scrollTo(0, 1500));
	assert.ok(await page.locator('.list .pane-scroll').evaluate(el => [...el.querySelectorAll('.dayhead')]
		.some(day => Math.abs(day.getBoundingClientRect().top - el.getBoundingClientRect().top) < 2)));
	await event.locator('video').waitFor();
	await page.close();

	// A phone: the list alone, to the edges of the screen, with 44 px targets.
	const phone = await open(t, {width: 390, touch: true, change: {events: history(120)}});
	const small = phone.page;
	assert.equal(await overflow(small), 0);
	assert.equal(await small.locator('.view').isVisible(), false);
	for (const target of [chip(small, 'Worth a look'), chip(small, 'Concern'), menu(small, 'cam'), button(small, 'Fold quiet'), small.locator('label.search'), row(small, ids.NIGHT), row(small, ids.STREET)]) {
		const box = await target.boundingBox();
		assert.ok(box.height >= 44, `${await target.innerText().catch(() => 'search')} is ${box.height} px high`);
	}
	// The page itself scrolls the list here. Only the rows near the screen are in the document: a run further down comes with the scroll.
	assert.equal(await small.locator('.list .pane-scroll').evaluate(el => getComputedStyle(el).overflowY), 'visible');
	const run = small.locator('li.run button').first();
	for (let step = 0; step < 12 && !await run.count(); step += 1) {
		await small.locator('main').evaluate(el => el.scrollBy(0, 700));
		await settled(small);
	}
	assert.ok((await run.boundingBox()).height >= 44, 'a folded run is 44 px high');
	await small.locator('main').evaluate(el => el.scrollTo(0, 0));
	await settled(small);
	// The chips are one row that scrolls sideways; the page itself never does.
	const chips = small.locator('.chipline');
	assert.ok(await chips.evaluate(el => el.scrollWidth > el.clientWidth && getComputedStyle(el).overflowX === 'auto'));
	await menu(small, 'cam').scrollIntoViewIfNeeded();
	await menu(small, 'cam').click();
	const sheet = small.getByRole('menu', {name: 'Camera'});
	assert.equal(await sheet.evaluate(el => getComputedStyle(el).position), 'fixed');
	assert.ok((await option(small, /Back yard/).boundingBox()).height >= 48);
	await option(small, /Back yard/).click();
	await small.keyboard.press('Escape');
	assert.equal(await overflow(small), 0);
	await small.getByRole('button', {name: 'Clear filters'}).click();
	// Opening an event gives it the screen: no list, no filters, no page header.
	await small.locator('main').evaluate(el => el.scrollTo(0, 600));
	const before = await small.locator('main').evaluate(el => el.scrollTop);
	await row(small, ids.YARD_FIRST).scrollIntoViewIfNeeded();
	await settled(small);
	const at = await small.locator('main').evaluate(el => el.scrollTop);
	const place = (await row(small, ids.YARD_FIRST).boundingBox()).y;
	await row(small, ids.YARD_FIRST).tap();
	await small.locator(`[data-open-event="${ids.YARD_FIRST}"]`).waitFor();
	for (const part of ['.list', '.filters', 'header.top']) assert.equal(await small.locator(part).isVisible(), false, part);
	assert.equal(await overflow(small), 0);
	assert.ok(before >= 0);
	// "Events" and the Back button return to the list where it was.
	// It is the view's own bar: one control, not a link above it and another inside.
	const back = small.getByRole('button', {name: 'Events', exact: true});
	assert.equal(await back.count(), 1);
	assert.equal(await small.getByRole('link', {name: 'Events', exact: true}).filter({visible: true}).count(), 0);
	assert.ok((await back.boundingBox()).height >= 44);
	await small.goBack();
	await small.locator('[data-open-event]').waitFor({state: 'detached'});
	await row(small, ids.YARD_FIRST).waitFor();
	await small.waitForFunction(top => Math.abs(document.querySelector('main').scrollTop - top) < 80, at);
	await settled(small);
	assert.ok(Math.abs((await row(small, ids.YARD_FIRST).boundingBox()).y - place) < 4, 'its row is where it was, to the pixel: nothing was measured again while the list was away');
	await row(small, ids.YARD_FIRST).tap();
	await small.locator(`[data-open-event="${ids.YARD_FIRST}"]`).waitFor();
	await back.click();
	await small.locator('[data-open-event]').waitFor({state: 'detached'});
	assert.equal(await small.evaluate(() => document.activeElement?.dataset.event), ids.YARD_FIRST);
	assert.equal(await small.locator('header.top').isVisible(), true);
});

test('a list of 500 events opens quickly and stays quick to filter, unfold and scroll', async t => {
	const events = crowd(500);
	const {page, state} = await open(t, {width: 1440, change: {events}, wait: false});
	await page.locator('.dayhead').first().waitFor();
	const frame = () => page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(performance.now())))));
	// From an action to its result on screen: `there` waits for what the worker's answer brings.
	const timed = async (act, there = () => {}) => {
		const start = await page.evaluate(() => performance.now());
		await act();
		await there();
		return Math.round(await frame() - start);
	};
	const heading = pattern => page.waitForFunction(source => new RegExp(source).test(document.querySelector('.list .list-head .what')?.innerText ?? ''), pattern.source);
	const inDocument = () => page.locator('[data-event]').count();
	// The heading and the Events link say 500 from the first moment, with one page read.
	assert.match(await head(page).innerText(), /^500 events · \d+ worth a look$/);
	assert.equal(await page.locator('nav[aria-label="Camera views"] a[aria-current="page"] b').innerText(), '500');
	const times = {firstList: Math.round(await frame())};
	const firstPage = Number(/^([\d,]+) of 500 listed$/m.exec(await page.locator('.list-foot').innerText())[1]);
	assert.ok(firstPage >= 50 && firstPage < 200, `the first page is the newest day or so: ${firstPage} events`);
	// Pictures load as their rows come near: for the first screens, not for the page that was read.
	const pictures = () => state.asked.filter(path => path.includes('thumb.jpg')).length;
	await settled(page);
	const firstPictures = pictures();
	assert.ok(firstPictures <= await inDocument() && firstPictures < firstPage / 2, `${firstPictures} pictures requested for the first list`);
	times.filter = await timed(() => chip(page, 'Vehicle').click(), () => heading(/ match · /));
	times.clear = await timed(() => button(page, 'Clear filters').click(), () => heading(/^500 events · /));
	const folded = await inDocument();
	times.unfoldAll = await timed(() => button(page, 'Fold quiet').click(), () => page.locator('li.run').first().waitFor({state: 'detached'}));
	const unfolded = await inDocument();
	assert.ok(unfolded > folded && unfolded < 150, `${unfolded} rows in the document with nothing folded`);
	times.type = await timed(() => search(page).pressSequentially('street', {delay: 0}), () => heading(/ match · /));
	await search(page).fill('');
	await page.waitForURL(url => !url.searchParams.has('q'));
	await heading(/^500 events · /);
	// The end of the list brings the page of older events, until every one is listed.
	times.scroll = await timed(() => toEnd(page));
	let pages = 1;
	for (; await page.locator('.list-foot button').count(); pages += 1) {
		assert.ok(pages < 20, 'the list comes to its end');
		await toEnd(page);
	}
	assert.equal(await page.locator('.list-foot').innerText(), 'That is every stored event: 500.');
	assert.ok(await inDocument() < 150, 'the rows away from the screen are not in the document');
	await page.locator('.list .pane-scroll').evaluate(el => el.scrollTo(0, 0));
	await settled(page);
	times.open = await timed(() => page.locator('[data-event]').first().click(), () => page.locator('[data-open-event]').waitFor());
	await page.keyboard.press('Escape');
	times.refresh = await timed(() => poll(page));
	const requests = {page: state.count('events/page'), changes: state.count('events/changes'), wholeList: state.count('events')};
	console.log('500 events:', JSON.stringify({...times, rowsFolded: folded, rowsUnfolded: unfolded, firstPage, firstPictures, picturesRequested: pictures(), ...requests}));
	assert.equal(requests.wholeList, 0, 'never the whole list');
	// Generous: the worker's answer is part of each, and it is this test's own process.
	for (const [what, ms] of Object.entries(times)) assert.ok(ms < 3000, `${what} took ${ms} ms`);
	assert.ok(times.filter < 1500 && times.refresh < 1500, 'an interaction with 500 events stays quick');
});
