// The Events list over a long history, against an in-memory camera worker
// that filters, counts and pages: reading on demand past 500 events, only
// the rows near the screen in the document, counts from the worker, "all
// that match" as a selection, and a poll that asks what changed.
// Invented data only. Rebuild before running: the pages are loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { cameraService, dashboard, ids, origin, poll, scrollerOf, settled, shown, toEnd, until } from './cameras-harness.js';
import { at, crowd, events as fixtureEvents, row as listRow } from './fixtures-cameras.js';
import { countsOf, dayWords } from '../src/lib/cameras/list.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

// 06:10 on 12 January at home.
const NOW = new Date('2027-01-12T14:10:00Z');
const TODAY = '20270112';
const NAMES = {porch: 'Front porch', yard: 'Back yard'};
const none = {chosen: {}, look: false, q: ''};
const n = value => value.toLocaleString('en');
const dayOf = id => id.slice(0, 8);
// The worker's rows for these events, and what it counts for these filters: the page's own arithmetic.
const rowsOf = events => events.map(event => ({...listRow(event), available: true}));
const counted = (events, filters = {}) => countsOf(rowsOf(events), {...none, ...filters}, id => NAMES[id] ?? id);
// Where a page of 50 that starts at `from` ends: at the end of its last day.
function pageEnd(list, from = 0) {
	let end = Math.min(from + 50, list.length);
	while (end < list.length && dayOf(list[end]) === dayOf(list[end - 1])) end += 1;
	return end;
}

async function open(t, {width = 1366, change, query = '', touch = false, wait = true, slow = 0} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'Asia/Tokyo', hasTouch: touch});
	await page.clock.setFixedTime(NOW);
	// A browser that says late which rows are near the screen, as a busy one does.
	if (slow) await page.addInitScript(ms => {
		const Real = window.IntersectionObserver;
		window.IntersectionObserver = class extends Real {
			constructor(heard, options) {
				super((entries, self) => setTimeout(() => heard(entries, self), ms), options);
			}
		};
	}, slow);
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
const tick = (page, id) => line(page, id).locator('.pick input');
const all = page => page.locator('.list .list-head .pick input');
const bar = page => page.getByRole('region', {name: 'Actions for the selected events'});
const act = (page, name) => bar(page).getByRole('button', {name, exact: true});
const selected = async page => (await bar(page).count() ? Number.parseInt((await bar(page).locator('.count').innerText()).replaceAll(',', ''), 10) : 0);
const notice = page => page.locator('.list .notice');
const noticeWords = page => notice(page).innerText().then(text => text.replace(/\s+/g, ' ').trim());
const dialog = page => page.getByRole('dialog');
const toast = (page, text) => page.locator('.toast', {hasText: text});
const chip = (page, name) => page.locator('.chip:not(.menu)').filter({hasText: new RegExp(`^\\s*${name}\\s*[\\d,]+\\s*$`)});
const count = async (page, name) => Number((await chip(page, name).locator('.n:not(.wait)').innerText()).replaceAll(',', ''));
const menu = (page, id) => page.locator(`.chip.menu[data-menu="${id}"]`);
const head = page => page.locator('.list .list-head .what');
const foot = page => page.locator('.list-foot').innerText().then(text => text.replace(/\s+/g, ' ').trim());
const badge = page => page.locator('nav[aria-label="Camera views"] a[aria-current="page"] b').innerText();
const inDocument = page => page.locator('[data-event]').count();
const pages = state => state.asked.filter(path => path.startsWith('events/page'));
const deletes = state => state.writes.filter(write => write.method === 'DELETE').map(write => write.path.split('/')[1]);
const focused = page => page.evaluate(() => document.activeElement?.dataset.stop ?? document.activeElement?.tagName);
const frame = page => page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(performance.now())))));
// The rows a person sees: those inside the scroller's box.
const onScreen = (page, selector) => page.evaluate(sel => {
	const pane = document.querySelector(sel).getBoundingClientRect();
	return [...document.querySelectorAll('.list [data-event]')].filter(el => {
		const box = el.getBoundingClientRect();
		return box.bottom > pane.top && box.top < pane.bottom;
	}).map(el => el.dataset.event);
}, selector);
const inSight = (page, id) => page.waitForFunction(([wanted, sel]) => {
	const el = document.querySelector(`[data-event="${wanted}"]`);
	if (!el) return false;
	const box = el.getBoundingClientRect(), pane = document.querySelector(sel).getBoundingClientRect();
	return box.top >= pane.top - 1 && box.bottom <= pane.bottom + 1;
}, [id, '.list .pane-scroll']);
// Rows and blocks that enter or leave the document while nothing happens: there must be none.
const churn = (page, frames = 30) => page.evaluate(async count => {
	let moved = 0;
	const watcher = new MutationObserver(list => { moved += list.filter(change => change.type === 'childList').length; });
	watcher.observe(document.querySelector('.list .rows'), {childList: true, subtree: true});
	for (let i = 0; i < count; i += 1) await new Promise(done => requestAnimationFrame(done));
	watcher.disconnect();
	return moved;
}, frames);
// "Near the screen" reaches 900 px beyond the scroller's edges. Put the next block that is beyond it one
// pixel inside: a box that moved when it got its rows would leave again, and come back, for ever.
async function toEdge(page, selector) {
	const found = await page.evaluate(async sel => {
		const pane = document.querySelector(sel);
		const limit = () => pane.getBoundingClientRect().bottom + 900;
		const next = [...document.querySelectorAll('.list li.block[data-block="out"]')].find(el => el.getBoundingClientRect().top > limit());
		if (!next) return false;
		next.dataset.edge = '';
		// What comes into the zone on the way takes its real height and moves the block: go on until it is there.
		for (let turn = 0; turn < 40 && next.dataset.block === 'out'; turn += 1) {
			const gap = next.getBoundingClientRect().top - limit();
			if (gap >= 0) pane.scrollTop += Math.round(gap) + 1;
			await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
		}
		return true;
	}, selector);
	// Its rows come; from then on nothing may move.
	if (found) await page.locator('.list li.block[data-edge][data-block="in"]').evaluate(el => delete el.dataset.edge);
	return found;
}
// Blocks without their rows from the scroller's top to 700 px below its bottom: there must be none.
const gaps = (page, selector) => page.evaluate(sel => {
	const pane = document.querySelector(sel).getBoundingClientRect();
	return [...document.querySelectorAll('.list li.block[data-block="out"]')].filter(el => {
		const box = el.getBoundingClientRect();
		return box.bottom > pane.top && box.top < pane.bottom + 700;
	}).length;
}, selector);
async function hide(page, hidden) {
	await page.evaluate(now => {
		if (!('__hidden' in window)) {
			Object.defineProperty(document, 'hidden', {configurable: true, get: () => window.__hidden});
			Object.defineProperty(document, 'visibilityState', {configurable: true, get: () => (window.__hidden ? 'hidden' : 'visible')});
		}
		window.__hidden = now;
		document.dispatchEvent(new Event('visibilitychange'));
	}, hidden);
}

test('1,300 events are read a day or so at a time: the totals are true at once, and the end of the list or its button brings the older ones', async t => {
	const events = crowd(1300);
	const list = events.map(event => event.id);
	const whole = counted(events);
	const {page, state} = await open(t, {change: {events}});
	// The heading and the Events link count every stored event from the first moment.
	assert.equal(await head(page).innerText(), `1,300 events · ${n(whole.worth)} worth a look`);
	assert.equal(await badge(page), '1,300');
	// The first page is the newest day or so: fifty events, and on to the end of their last day.
	const first = pageEnd(list);
	assert.ok(first >= 50 && first < 200, `${first} events in the first page`);
	assert.equal(await foot(page), `Load older events ${n(first)} of 1,300 listed`);
	assert.equal(await all(page).getAttribute('aria-label'), `Select all ${first} loaded events`);
	assert.deepEqual(pages(state), ['events/page?limit=50&days=1&counts=1']);
	// Every row in the document is one of that page.
	assert.ok((await shown(page)).every(id => list.indexOf(id) < first));

	// The button, for when the end of the list is not on screen: the next page, from where the first ended.
	await button(page, 'Load older events').dispatchEvent('click');
	const second = pageEnd(list, first);
	await until(() => foot(page), `Load older events ${n(second)} of 1,300 listed`);
	assert.deepEqual(pages(state), ['events/page?limit=50&days=1&counts=1', `events/page?limit=50&days=1&before=${list[first - 1]}`]);
	assert.equal(await head(page).innerText(), `1,300 events · ${n(whole.worth)} worth a look`);

	// Scrolling to the end reads on, page by page, until every event is listed.
	let listed = second;
	for (let turns = 0; await page.locator('.list-foot button').count(); turns += 1) {
		assert.ok(turns < 40, 'the list comes to its end');
		await toEnd(page);
		const now = /^Load older events ([\d,]+) of 1,300 listed$/.exec(await foot(page));
		if (!now) break;
		assert.ok(Number(now[1].replaceAll(',', '')) > listed, 'each page adds older events');
		listed = Number(now[1].replaceAll(',', ''));
		assert.ok(await inDocument(page) < 150);
	}
	assert.equal(await foot(page), 'That is every stored event: 1,300.');
	assert.equal(await all(page).getAttribute('aria-label'), 'Select all 1,300 loaded events');
	// Each page was asked for once, from the end of the one before, never the whole list.
	const cursors = pages(state).slice(1).map(path => /^events\/page\?limit=50&days=1&before=([\w-]+)$/.exec(path)?.[1]);
	assert.ok(cursors.every(Boolean), 'every later request is a page of 50 before a cursor');
	assert.deepEqual(cursors, cursors.toSorted().reverse(), 'in order, oldest last');
	assert.equal(new Set(cursors).size, cursors.length, 'no page twice');
	assert.ok(cursors.every(cursor => list.includes(cursor) && dayOf(list[list.indexOf(cursor) + 1]) !== dayOf(cursor)), 'a page ends with its day');
	assert.equal(cursors.length, new Set(list.slice(first).map(dayOf)).size, 'one page for each older day of about a hundred events');
	assert.equal(state.count('events'), 0, 'never the whole list');
	// The oldest event of all is at the end of the list.
	if (!await row(page, list.at(-1)).count()) await page.locator('li.run button').last().click();
	await row(page, list.at(-1)).waitFor();
	assert.deepEqual(state.writes, []);
});

test('with 3,000 events read, only the rows near the screen are in the document, and the scrollbar stays honest', async t => {
	const events = crowd(3000);
	const list = events.map(event => event.id);
	// "Fold quiet" is off: every event is a row.
	const {page, state} = await open(t, {width: 1440, change: {events}, query: '?fold=0', wait: false});
	await page.locator('.dayhead').first().waitFor();
	const timed = async (act, there = () => {}) => {
		const start = await page.evaluate(() => performance.now());
		await act();
		await there();
		return Math.round(await frame(page) - start);
	};
	const heading = pattern => page.waitForFunction(source => new RegExp(source).test(document.querySelector('.list .list-head .what')?.innerText ?? ''), pattern.source);
	const pane = page.locator('.list .pane-scroll');
	const height = () => pane.evaluate(el => el.scrollHeight);
	const times = {firstList: Math.round(await frame(page))};
	assert.match(await head(page).innerText(), /^3,000 events · \d+ worth a look$/);
	assert.equal(await badge(page), '3,000');
	await settled(page);
	assert.deepEqual(await shown(page), list.slice(0, await inDocument(page)), 'the newest rows, in order');
	times.chip = await timed(() => chip(page, 'Vehicle').click(), () => heading(/ match · /));
	times.clear = await timed(() => button(page, 'Clear filters').click(), () => heading(/^3,000 events · /));

	// Read to the end. The pane grows with every page; the document does not.
	let tall = await height();
	const first = pageEnd(list);
	assert.ok(tall > first * 40, `${tall} px for the first ${first} rows`);
	let most = await inDocument(page);
	times.scrollToEnd = await timed(() => toEnd(page));
	for (let turns = 0; ; turns += 1) {
		assert.ok(turns < 60, 'the list comes to its end');
		const now = await height();
		assert.ok(now > tall, 'the pane is taller with the older rows');
		tall = now;
		most = Math.max(most, await inDocument(page));
		if (!await page.locator('.list-foot button').count()) break;
		await toEnd(page);
	}
	assert.equal(await foot(page), 'That is every stored event: 3,000.');
	assert.ok(most < 150, `at most ${most} of 3,000 rows were in the document`);
	// Honest: the height of 3,000 rows, a quiet one about 50 px and a full one about 100.
	assert.ok(tall > 3000 * 45 && tall < 3000 * 110, `${tall} px for 3,000 rows`);
	await pane.evaluate(el => el.scrollTo(0, el.scrollHeight));
	await settled(page);
	const last = await shown(page);
	assert.ok(last.length >= 5 && last.length < 150);
	assert.deepEqual(last, list.slice(-last.length), 'the oldest rows are at the end');

	// The middle of the scrollbar is the middle of the history, with the right rows in order.
	await pane.evaluate(el => el.scrollTo(0, el.scrollHeight / 2));
	await settled(page);
	const middle = await shown(page);
	const from = list.indexOf(middle[0]);
	assert.ok(from > 3000 * 0.3 && from < 3000 * 0.7, `row ${from} of 3,000 is in the middle`);
	assert.deepEqual(middle, list.slice(from, from + middle.length), 'the rows there are the next ones of the history, none missing');
	const seen = await onScreen(page, '.list .pane-scroll');
	assert.ok(seen.length >= 5 && seen.every(id => middle.includes(id)), 'the screen is full of rows');
	assert.ok(middle.length < 150);
	// And back at the top.
	times.scrollToTop = await timed(() => pane.evaluate(el => el.scrollTo(0, 0)), () => row(page, list[0]).waitFor());
	await settled(page);
	const top = await shown(page);
	assert.deepEqual(top, list.slice(0, top.length));
	assert.ok(top.length >= 5 && top.length < 150);
	// Nothing enters or leaves the document while nothing happens, also with a block right at the edge of "near".
	assert.equal(await churn(page), 0, 'the rows in the document are at rest');
	for (let turn = 0; turn < 3; turn += 1) {
		assert.equal(await toEdge(page, '.list .pane-scroll'), true);
		await settled(page);
		assert.equal(await churn(page), 0, 'a block at the edge stays');
		assert.equal(await gaps(page, '.list .pane-scroll'), 0);
	}
	await pane.evaluate(el => el.scrollTo(0, 0));
	await settled(page);
	// Rows that were never on screen have the height they are expected to have: the total moves a little as they are measured.
	assert.ok(Math.abs(await height() - tall) < tall * 0.01, 'the height hardly changed on the way');

	// A poll without changes: one question, no list.
	const asked = {page: state.count('events/page'), changes: state.count('events/changes')};
	times.poll = await timed(() => poll(page));
	assert.equal(state.count('events/page'), asked.page);
	assert.equal(state.count('events/changes'), asked.changes + 1);
	assert.equal(state.count('events'), 0, 'never the whole list');
	console.log('3,000 events:', JSON.stringify({...times, mostRowsInDocument: most, paneHeight: tall, pageRequests: asked.page}));
	// Generous: the invented worker runs in this test's process and reads all 3,000 for every answer.
	for (const [what, ms] of Object.entries(times)) assert.ok(ms < 5000, `${what} took ${ms} ms`);
	assert.deepEqual(state.writes, []);
});

test('the chips and the day headings count the whole history, with one page of it read', async t => {
	const events = crowd(1300);
	const list = events.map(event => event.id);
	const whole = counted(events);
	const {page, state} = await open(t, {change: {events}});
	const loaded = pageEnd(list);
	assert.equal(await foot(page), `Load older events ${n(loaded)} of 1,300 listed`);
	const inHand = counted(events.slice(0, loaded));
	// Every chip says how many of all 1,300 it would show, which is far more than the rows in hand hold.
	const chips = [['Concern', 'level', 'concern'], ['Notable', 'level', 'notable'], ['No concern', 'level', 'none'], ['Person', 'has', 'person'], ['Vehicle', 'has', 'vehicle'], ['Animal', 'has', 'animal']];
	for (const [name, group, value] of chips) {
		assert.equal(await count(page, name), whole.groups[group][value], name);
		assert.ok(whole.groups[group][value] > (inHand.groups[group][value] ?? 0), `${name}: more than the first page holds`);
	}
	assert.equal(await count(page, 'Worth a look'), whole.look);
	assert.equal(await head(page).innerText(), `1,300 events · ${n(whole.worth)} worth a look`);
	// The menus too: the people named anywhere in the history, and the cameras.
	await menu(page, 'who').click();
	const who = await page.getByRole('menuitemcheckbox').evaluateAll(items => items.map(el => el.innerText.replace(/\s+/g, ' ').trim()));
	const people = whole.groups.who;
	assert.deepEqual(who, [
		`Anyone recognised ${n(people.recognised)}`, `Resident A ${n(people['is:Resident%20A'])}`, `Resident B ${n(people['is:Resident%20B'])}`,
		`Unknown face ${n(people.unknown)}`, `No usable face ${n(people.noface)}`
	]);
	await page.keyboard.press('Escape');
	await menu(page, 'cam').click();
	assert.deepEqual(await page.getByRole('menuitemcheckbox').evaluateAll(items => items.map(el => el.innerText.replace(/\s+/g, ' ').trim())),
		[`Front porch ${n(whole.groups.cam.porch)}`, `Back yard ${n(whole.groups.cam.yard)}`]);
	await page.keyboard.press('Escape');

	// A day's heading says the whole day's count and how many are worth a look.
	const headings = page => page.locator('.dayhead').evaluateAll(heads => heads.map(el => `${el.querySelector('h3').textContent} ${el.querySelector('.sum').textContent}`));
	const expected = (counts, days) => counts.days.slice(0, days).map(day => {
		const words = dayWords(day.day, TODAY);
		return `${words.title} ${words.date} · ${n(day.events)} ${day.events === 1 ? 'event' : 'events'}${day.worth ? ` · ${n(day.worth)} worth a look` : ''}`;
	});
	const firstDays = new Set(list.slice(0, loaded).map(dayOf)).size;
	assert.deepEqual(await headings(page), expected(whole, firstDays));

	// With a filter the worker counts again: the heading, the other groups' chips and the days follow.
	// Until its answer is here the list is the one before, and says so to a screen reader.
	const before = await shown(page);
	const release = state.hold('GET events/page');
	await chip(page, 'Person').click();
	await page.locator('section.list[aria-busy="true"]').waitFor();
	assert.deepEqual(await shown(page), before);
	assert.equal(await head(page).innerText(), `1,300 events · ${n(whole.worth)} worth a look`, 'the heading is still about those rows');
	release();
	await page.locator('section.list[aria-busy="false"]').waitFor();
	const people1300 = counted(events, {chosen: {has: ['person']}});
	await until(() => head(page).innerText(), `${n(people1300.matched)} events match · ${n(people1300.worth)} worth a look`);
	assert.ok(pages(state).includes('events/page?limit=50&days=1&counts=1&has=person'));
	for (const [name, group, value] of chips) assert.equal(await count(page, name), people1300.groups[group][value], `${name} among the events with a person`);
	assert.equal(await count(page, 'Worth a look'), people1300.look);
	assert.equal(await count(page, 'Person'), whole.groups.has.person, 'a chip of the group itself keeps its count');
	// The rows in hand are the newest matches, whole days of them; more days than before fit in a page.
	const matches = rowsOf(events).filter(event => event.kinds?.person || event.clear_labels?.person).map(event => event.id);
	assert.equal(matches.length, people1300.matched);
	const read = pageEnd(matches);
	assert.equal(await foot(page), `Load older events ${n(read)} of ${n(people1300.matched)} listed`);
	const days = new Set(matches.slice(0, read).map(dayOf)).size;
	assert.ok(days > firstDays);
	assert.deepEqual(await headings(page), expected(people1300, days));
	assert.equal(state.count('events'), 0, 'never the whole list');
});

test('"Select all that match" selects the events that were never read; an action sends the filters and what was unticked, and reads no more of the list', async t => {
	const events = crowd(1300);
	const {page, state} = await open(t, {width: 1440, change: {events}, query: '?has=person'});
	const matches = rowsOf(events).filter(event => event.clear_labels?.person).map(event => event.id);
	const total = matches.length;
	const loaded = pageEnd(matches);
	assert.ok(loaded < total / 2, `${loaded} of ${total} are loaded`);
	assert.equal(await head(page).innerText().then(text => text.split(' · ')[0]), `${total} events match`);
	assert.equal(await all(page).getAttribute('aria-label'), `Select all ${loaded} loaded events`);

	// The heading's checkbox is for the rows that are loaded, and offers the rest.
	await all(page).check();
	assert.equal(await selected(page), loaded);
	assert.equal(await noticeWords(page), `All ${loaded} loaded events are selected. Select all ${total} that match`);
	await notice(page).getByRole('button', {name: `Select all ${total} that match`}).click();
	assert.equal(await noticeWords(page), `All ${total} events that match are selected. Those not read yet are included.`);
	assert.equal(await selected(page), total);
	assert.equal(await all(page).isChecked(), true);
	assert.equal(pages(state).length, 1, 'selecting reads nothing');
	// Rows that are read later are selected as they arrive: the count stays what the filters match.
	await toEnd(page);
	const more = pageEnd(matches, loaded);
	assert.equal(await all(page).getAttribute('aria-label'), `Select all ${more} loaded events`);
	await settled(page);
	const late = (await shown(page)).filter(id => matches.indexOf(id) >= loaded);
	assert.ok(late.length >= 3, 'rows of the second page are on screen');
	assert.equal(await page.locator('li.row[data-picked] [data-event]').count(), await inDocument(page), 'every row in the document is selected');
	assert.equal(await selected(page), total);
	assert.equal(await noticeWords(page), `All ${total} events that match are selected. Those not read yet are included.`);
	await page.locator('.list .pane-scroll').evaluate(el => el.scrollTo(0, 0));
	await settled(page);

	// Unticking one row takes it out of "all that match".
	const spared = matches[3];
	await tick(page, spared).uncheck();
	assert.equal(await noticeWords(page), `${total - 1} of the ${total} events that match are selected. Those not read yet are included.`);
	assert.equal(await selected(page), total - 1);
	assert.equal(await all(page).evaluate(el => el.indeterminate), true);
	assert.equal(await line(page, spared).getAttribute('data-picked'), null);
	// A poll leaves the selection as it is.
	await poll(page);
	await settled(page);
	assert.equal(await selected(page), total - 1);
	assert.equal(await line(page, matches[0]).getAttribute('data-picked'), '');
	assert.equal(await line(page, spared).getAttribute('data-picked'), null);

	// Other filters are another list: the selection ends.
	await chip(page, 'Animal').click();
	await page.waitForURL(url => url.searchParams.get('has') === 'person,animal');
	await bar(page).waitFor({state: 'detached'});
	assert.equal(await notice(page).count(), 0);
	await chip(page, 'Animal').click();
	await page.waitForURL(url => url.searchParams.get('has') === 'person');
	await until(() => all(page).getAttribute('aria-label'), `Select all ${loaded} loaded events`);
	assert.equal(await selected(page), 0);
	// Esc ends it too.
	await all(page).check();
	await notice(page).getByRole('button', {name: `Select all ${total} that match`}).click();
	assert.equal(await selected(page), total);
	await page.locator('main').focus();
	await page.keyboard.press('Escape');
	await bar(page).waitFor({state: 'detached'});
	assert.equal(await notice(page).count(), 0);
	assert.equal(await page.locator('li.row[data-picked]').count(), 0);

	// Delete on all that match but one: the worker counts what is in the selection for the question, and
	// the job is the filters less the unticked row. The events that were never read are not read for it.
	await all(page).check();
	await notice(page).getByRole('button', {name: `Select all ${total} that match`}).click();
	await tick(page, spared).uncheck();
	assert.equal(await selected(page), total - 1);
	assert.deepEqual(state.writes, []);
	const sofar = pages(state).length;
	const what = {filter: {has: 'person'}, except: [spared]};
	await act(page, 'Delete').click();
	await dialog(page).getByRole('heading', {name: `Delete ${total - 1} events?`}).waitFor();
	assert.deepEqual(state.selections, [what], 'the worker was asked what the selection holds');
	assert.equal(pages(state).length, sofar, 'and no more of the list was read for the question');
	const going = rowsOf(events).filter(event => event.clear_labels?.person && event.id !== spared);
	assert.deepEqual(await dialog(page).locator('.facts li').evaluateAll(list => list.map(el => el.children[1].textContent)), [
		`about ${(going.reduce((sum, event) => sum + event.bytes, 0) / 1e9).toFixed(1)} GB`,
		String(going.filter(event => event.verdict.level === 'none').length),
		String(going.filter(event => event.verdict.level !== 'none').length),
		String(going.length)
	], 'the facts are about all of them, read or not');
	assert.equal(await noticeWords(page), `${total - 1} of the ${total} events that match are selected. Those not read yet are included.`);
	assert.deepEqual(state.writes, [], 'nothing is deleted before the answer');
	state.jobStep = 60;
	state.jobHoldAt = 60;
	await dialog(page).getByRole('button', {name: `Delete ${total - 1} events`, exact: true}).click();
	// One job. Its progress is the worker's count.
	const working = toast(page, `Deleting ${total - 1} events`);
	await until(() => working.getByRole('progressbar').getAttribute('aria-valuenow'), '60');
	assert.equal(await working.getByRole('progressbar').getAttribute('aria-valuemax'), String(total - 1));
	assert.deepEqual(state.started, [{action: 'delete', ...what}]);
	state.jobHoldAt = null;
	const result = toast(page, `${total - 1} events moved to Recently deleted.`);
	await result.waitFor({timeout: 30000});
	assert.deepEqual(state.trash.map(item => item.event.id).toSorted(), matches.filter(id => id !== spared).toSorted(), 'every event that matches, less the unticked one');
	assert.deepEqual(state.writes.map(write => write.path), ['jobs'], 'one request for all of them');
	// The list reads on as its rows leave, a page at a time as for a person who scrolls: never the rest of it at once.
	assert.deepEqual(pages(state).filter(path => path.includes('limit=500')), [], 'the rest of the list was not read for it');
	// The one that was unticked is all that is left of the list. Events the filters hide were not touched.
	await until(() => shown(page), [spared]);
	await until(() => head(page).innerText().then(text => text.split(' · ')[0]), '1 event matches');
	assert.equal(await bar(page).count(), 0);
	assert.equal(state.events.length, 1300 - (total - 1));
	assert.equal(await badge(page), n(1300 - (total - 1)));
	// Undo names the job: the page never held the ids of what it deleted.
	await result.getByRole('button', {name: 'Undo'}).click();
	await toast(page, `${total - 1} events restored.`).waitFor({timeout: 30000});
	assert.deepEqual(state.started[1], {action: 'restore', job: state.jobs[0].id});
	assert.equal(state.events.length, 1300);
	await until(() => head(page).innerText().then(text => text.split(' · ')[0]), `${total} events match`);
	assert.equal(state.count('events'), 0, 'never the whole list');
});

test('Judge again and Right on all that match are the filters too', async t => {
	const events = crowd(1300);
	const {page, state} = await open(t, {width: 1440, change: {events, jobStep: 500}, query: '?has=person'});
	const matches = rowsOf(events).filter(event => event.clear_labels?.person);
	const total = matches.length;
	const spared = matches[2].id;
	await all(page).check();
	await notice(page).getByRole('button', {name: `Select all ${total} that match`}).click();
	await tick(page, spared).uncheck();
	const sofar = pages(state).length;
	await act(page, 'Right').click();
	await toast(page, `${total - 1} events marked right.`).waitFor({timeout: 30000});
	assert.deepEqual(state.started[0], {action: 'right', filter: {has: 'person'}, except: [spared]});
	assert.equal(state.events.filter(event => event.feedback?.right === true).length, total - 1);
	assert.equal(state.events.find(event => event.id === spared).feedback, undefined);
	// The selection stays for the next action, with the rows that were never read.
	assert.equal(await noticeWords(page), `${total - 1} of the ${total} events that match are selected. Those not read yet are included.`);
	await line(page, matches[0].id).getByText('you said right').waitFor();
	// Again: the worker says what it left alone, in the result.
	await act(page, 'Right').click();
	await toast(page, `0 events marked right. ${total - 1} skipped: already marked right.`).waitFor({timeout: 30000});
	await act(page, 'Judge again').click();
	await toast(page, `${total - 1} events judged again.`).waitFor({timeout: 30000});
	assert.deepEqual(state.started[2], {action: 'judge', filter: {has: 'person'}, except: [spared], force: true});
	assert.deepEqual(state.writes.map(write => write.path), ['jobs', 'jobs', 'jobs']);
	assert.deepEqual(state.selections, [], 'neither asks first');
	assert.equal(pages(state).length, sofar, 'no more of the list was read for them');
});

test('other filters or Esc while the worker counts the selection for the question: nothing is asked and nothing is done', async t => {
	const events = crowd(1300);
	const {page, state} = await open(t, {width: 1440, change: {events}, query: '?has=person'});
	const total = rowsOf(events).filter(event => event.clear_labels?.person).length;
	const everything = async () => {
		await all(page).check();
		await notice(page).getByRole('button', {name: `Select all ${total} that match`}).click();
		assert.equal(await selected(page), total);
	};
	await everything();
	let release = state.hold('POST events/selection');
	await act(page, 'Delete').click();
	await until(() => state.selections.length, 1);
	assert.equal(await act(page, 'Right').isDisabled(), true, 'one thing at a time while the worker counts');
	await chip(page, 'Animal').click();
	await page.waitForURL(url => url.searchParams.get('has') === 'person,animal');
	release();
	await bar(page).waitFor({state: 'detached'});
	await page.locator('section.list[aria-busy="false"]').waitFor();
	await page.waitForTimeout(400);
	assert.equal(await dialog(page).count(), 0, 'no question about a selection that other filters ended');
	assert.deepEqual(state.writes, [], 'nothing was deleted: not in the list that was selected, and not in the one that took its place');
	assert.equal(await page.locator('.toast').count(), 0, 'and it is not an error');
	// The same with Esc.
	await chip(page, 'Animal').click();
	await page.waitForURL(url => url.searchParams.get('has') === 'person');
	await until(() => head(page).innerText().then(text => text.split(' · ')[0]), `${total} events match`);
	await settled(page);
	await everything();
	release = state.hold('POST events/selection');
	await act(page, 'Delete').click();
	await until(() => state.selections.length, 2);
	await page.locator('main').focus();
	await page.keyboard.press('Escape');
	await bar(page).waitFor({state: 'detached'});
	release();
	await page.waitForTimeout(400);
	assert.equal(await dialog(page).count(), 0, 'no question about a selection that was cleared');
	assert.deepEqual(state.writes, []);
	assert.equal(await page.locator('.toast').count(), 0);
	// The worker does not answer the count: the page says so, and nothing is asked.
	await everything();
	state.refuse['POST events/selection'] = {status: 503, detail: 'Camera worker unavailable'};
	await act(page, 'Delete').click();
	await toast(page, 'The selected events could not be counted: Camera worker unavailable').waitFor();
	assert.equal(await dialog(page).count(), 0);
	assert.equal(await selected(page), total, 'the selection is as it was');
	assert.deepEqual(state.writes, []);
});

test('filters chosen while the first list is on its way are the list that arrives', async t => {
	let release;
	const gate = new Promise(done => (release = done));
	const {page, state} = await open(t, {wait: false, change: {gates: {'GET events/page': gate}}});
	await page.getByRole('status', {name: 'Loading the events'}).waitFor();
	await page.locator('.chip', {hasText: /^\s*Concern/}).click(); // no count beside it yet
	await page.waitForURL(url => url.search === '?level=concern');
	delete state.gates['GET events/page'];
	release();
	// At once, not with the next look at the worker four seconds later.
	await until(() => shown(page), [ids.CONCERN], 'the list for the chip', 2000);
	assert.equal(await head(page).innerText(), '1 event matches · 1 worth a look');
	assert.deepEqual(pages(state), ['events/page?limit=50&days=1&counts=1', 'events/page?limit=50&days=1&counts=1&level=concern']);
});

test('a poll asks what changed and never reads the list again: a new verdict, a new event and a deleted one arrive that way', async t => {
	const {page, state} = await open(t);
	const everything = fixtureEvents.map(event => event.id);
	await until(() => shown(page), everything);
	const asked = () => ({health: state.count('health'), changes: state.count('events/changes'), page: state.count('events/page')});
	const start = asked();
	assert.equal(start.page, 1);
	// The timer, with nothing changed: the worker's state alone, whose token for the list has not moved.
	await page.clock.runFor(4100);
	await until(() => state.count('health') > start.health, true);
	await frame(page);
	assert.equal(state.count('events/changes'), start.changes, 'no question about the list while its token stands');
	assert.equal(state.count('events/page'), 1);
	// The tab comes back to the front: one question, answered with nothing.
	await poll(page);
	assert.equal(state.count('events/changes'), start.changes + 1);
	assert.equal(state.count('events/page'), 1);
	assert.match(state.asked.findLast(path => path.startsWith('events/changes')), /^events\/changes\?since=harness-11-\w+$/);

	// A selection and the rows' places in the document are there to stay.
	await tick(page, ids.NIGHT).check();
	await page.evaluate(id => { window.kept = document.querySelector(`[data-event="${id}"]`); }, ids.NIGHT);

	// A verdict changes: the timer sees the token move and asks for the changed rows.
	const street = state.events.find(event => event.id === ids.STREET);
	street.verdict = {...street.verdict, level: 'notable', reason: 'A van stood at the kerb for a while.'};
	await page.clock.runFor(4100);
	await line(page, ids.STREET).getByText('A van stood at the kerb for a while.').waitFor();
	await line(page, ids.STREET).getByText('Notable', {exact: true}).waitFor();
	assert.equal(await head(page).innerText(), '11 events · 5 worth a look');
	assert.equal(await count(page, 'Notable'), 3);
	assert.equal(await page.evaluate(id => window.kept === document.querySelector(`[data-event="${id}"]`), ids.NIGHT), true, 'a row that did not change is not drawn again');

	// A new event: at the top of today.
	const fresh = {...structuredClone(state.events.find(event => event.id === ids.ANALYSING)), id: '20270112-060900-yard', state: 'recording', started_at: at('20270112-060900-yard')};
	state.events.push(fresh);
	await poll(page);
	await until(() => shown(page), [fresh.id, ...everything]);
	await line(page, fresh.id).getByText('Recording now.').waitFor();
	assert.equal(await head(page).innerText(), '12 events · 5 worth a look');
	assert.equal(await page.locator('.dayhead .sum').first().innerText(), 'Tue 12 Jan · 4 events · 1 worth a look');
	assert.equal(await badge(page), '12');

	// An event is deleted elsewhere: it leaves the list.
	state.events = state.events.filter(event => event.id !== ids.EMPTY);
	await poll(page);
	await until(() => shown(page), [fresh.id, ...everything].filter(id => id !== ids.EMPTY));
	assert.equal(await head(page).innerText(), '11 events · 5 worth a look');
	assert.equal(await badge(page), '11');

	// The selection came through all of it, and the list was read once.
	assert.equal(await selected(page), 1);
	assert.equal(await line(page, ids.NIGHT).getAttribute('data-picked'), '');
	assert.equal(state.count('events/page'), 1, 'the list was read once');
	assert.equal(state.count('events'), 0, 'never the whole list');
	assert.deepEqual(state.writes, []);
});

test('a hidden tab asks for nothing, and a list that cannot be read is not asked for over and over', async t => {
	const {page, state} = await open(t, {width: 1440, change: {events: crowd(1300)}});
	await hide(page, true);
	await frame(page);
	const quiet = state.reads.length;
	await page.clock.runFor(13000);
	await page.waitForTimeout(300);
	assert.equal(state.reads.length, quiet, 'no request while hidden');
	await hide(page, false);
	await until(() => state.reads.length > quiet, true);
	await settled(page);

	// The worker stops answering for pages while the end of the list is on screen.
	state.refuse['GET events/page'] = {status: 503, detail: 'The camera worker is busy'};
	const before = pages(state).length;
	await page.locator('.list .pane-scroll').evaluate(el => el.scrollTo(0, el.scrollHeight));
	await until(() => pages(state).length > before, true);
	await page.getByText('The camera worker is not answering.').waitFor();
	await page.waitForTimeout(700);
	assert.ok(pages(state).length - before <= 2, `${pages(state).length - before} requests for the page that failed`);
	// It answers again: the next look at the worker brings the page, without a press.
	delete state.refuse['GET events/page'];
	const listed = await foot(page);
	await poll(page);
	await until(async () => await foot(page) !== listed, true);
	await page.getByText('The camera worker is not answering.').waitFor({state: 'detached'});
});

test('an event opened by a link is shown in the list wherever its row is: in a block away from the screen, not read yet, or hidden by the filters', async t => {
	const events = crowd(1300);
	const list = events.map(event => event.id);
	const first = pageEnd(list);
	const {page, state} = await open(t, {width: 1440, change: {events}, query: '?fold=0'});
	// Deep in the first page: its row is not in the document until it is opened.
	const deep = list[first - 8];
	assert.equal(await row(page, deep).count(), 0);
	await page.goto(`${origin}/cameras?fold=0&event=${deep}`);
	await page.locator(`[data-open-event="${deep}"]`).waitFor();
	await inSight(page, deep);
	assert.equal(await line(page, deep).getAttribute('data-open'), '');
	await settled(page);
	const around = await shown(page);
	assert.deepEqual(around, list.slice(list.indexOf(around[0]), list.indexOf(around[0]) + around.length), 'with the rows around it, in order');

	// Far beyond what was read: the worker is asked for that one row, and it is listed after the rows read.
	const far = list[700];
	const sofar = pages(state).length;
	await page.goto(`${origin}/cameras?fold=0&event=${far}`);
	await page.locator(`[data-open-event="${far}"]`).waitFor();
	await inSight(page, far);
	assert.ok(state.asked.includes(`events/page?ids=${far}`));
	assert.equal(await line(page, far).getAttribute('data-open'), '');
	assert.equal(await page.locator('[data-event]').last().getAttribute('data-event'), far);
	const view = page.locator(`[data-open-event="${far}"]`);
	assert.equal(await button(view, 'Previous event').isDisabled(), false, 'the row above it is the last one read');
	assert.equal(await button(view, 'Next event').isDisabled(), true);
	// It stays in sight: the end of the list is on screen with it, and older events wait for the button,
	// because a page goes in above this row.
	await page.waitForTimeout(600);
	await settled(page);
	await inSight(page, far);
	assert.equal(await foot(page), `Load older events ${n(first)} of 1,300 listed`, 'it is not counted as read, and nothing was read for it');
	assert.deepEqual(pages(state).slice(sofar), ['events/page?limit=50&days=1&counts=1', `events/page?ids=${far}`]);
	await button(page, 'Load older events').click();
	const second = pageEnd(list, first);
	await until(() => foot(page), `Load older events ${n(second)} of 1,300 listed`);
	await button(page, 'Load older events').dispatchEvent('click');
	await until(() => foot(page), `Load older events ${n(pageEnd(list, second))} of 1,300 listed`);
	assert.equal(await row(page, far).count(), 1, 'older pages arrive above it; it stays one row');
	assert.equal(await line(page, far).getAttribute('data-open'), '');
	// Closed, the list reads on by itself again when its end is on screen.
	await page.locator('main').focus();
	await page.keyboard.press('Escape');
	await page.locator('[data-open-event]').waitFor({state: 'detached'});
	await toEnd(page);
	assert.equal(pages(state).slice(sofar).filter(path => path.includes('before=')).length, 3);

	// Hidden by the filters: it stays in the list at its place in time, and is not one of the matches.
	const flagged = rowsOf(events).filter(event => event.verdict?.level === 'concern').map(event => event.id);
	const quiet = list.find(id => !flagged.includes(id) && id < flagged[1] && id > flagged[2]);
	await page.goto(`${origin}/cameras?fold=0&level=concern&event=${quiet}`);
	await page.locator(`[data-open-event="${quiet}"]`).waitFor();
	await inSight(page, quiet);
	assert.equal(await head(page).innerText(), `${flagged.length} events match · ${flagged.length} worth a look`);
	const some = await shown(page);
	assert.deepEqual(some.slice(0, 4), [flagged[0], flagged[1], quiet, flagged[2]]);
	assert.equal(await all(page).getAttribute('aria-label'), `Select all ${Math.min(flagged.length, pageEnd(flagged))} loaded events`);
	// A poll keeps it there, and brings what changed in it, though it is not one of the rows read.
	state.events.find(event => event.id === quiet).state = 'recorded';
	await poll(page);
	await line(page, quiet).getByText('Analysing', {exact: true}).waitFor();
	await page.locator(`[data-open-event="${quiet}"]`).getByText('Being analysed.').waitFor();
	await settled(page);
	assert.deepEqual((await shown(page)).slice(0, 4), [flagged[0], flagged[1], quiet, flagged[2]]);
	assert.equal(await head(page).innerText(), `${flagged.length} events match · ${flagged.length} worth a look`);
	// Without the filter it is a row like the others, once.
	await button(page, 'Clear filters').click();
	await until(() => head(page).innerText().then(text => text.split(' · ')[0]), '1,300 events');
	await settled(page);
	assert.equal(await row(page, quiet).count(), 1);
	assert.equal(await line(page, quiet).getAttribute('data-open'), '');
	assert.equal(state.count('events'), 0, 'never the whole list');
});

test('an event opened by a link stays in sight where the browser is late to say which rows are near', async t => {
	const events = crowd(1300);
	const list = events.map(event => event.id);
	const first = pageEnd(list);
	const sight = (page, id) => page.evaluate(wanted => {
		const el = document.querySelector(`[data-event="${wanted}"]`);
		if (!el) return 'not in the document';
		const box = el.getBoundingClientRect(), pane = document.querySelector('.list .pane-scroll').getBoundingClientRect();
		return box.top >= pane.top - 1 && box.bottom <= pane.bottom + 1 ? 'in sight' : `at ${Math.round(box.top)} of ${Math.round(pane.top)} to ${Math.round(pane.bottom)}`;
	}, id);
	// The rows above it are not in the document when it is scrolled to: they come later, with other heights than were guessed.
	for (const query of ['?fold=0', '']) {
		const deep = list[first - 8];
		const {page} = await open(t, {width: 1440, change: {events}, query: `${query}${query ? '&' : '?'}event=${deep}`, slow: 120, wait: false});
		await page.locator(`[data-open-event="${deep}"]`).waitFor();
		await inSight(page, deep);
		await page.waitForTimeout(900);
		await settled(page);
		assert.equal(await sight(page, deep), 'in sight', `with ${query || 'quiet events folded'}`);
		await page.close();
	}
	// A hand on the list ends that at once: the row is not pulled back when the rows above it arrive.
	const deep = list[first - 8];
	const {page} = await open(t, {width: 1440, change: {events}, query: `?fold=0&event=${deep}`, slow: 120, wait: false});
	await page.locator('.list .pane-scroll').hover();
	await inSight(page, deep);
	await page.mouse.wheel(0, -2500);
	await page.waitForTimeout(700);
	await settled(page);
	assert.notEqual(await sight(page, deep), 'in sight');
});

test('j and k walk on past the rows in the document and past the last row read', async t => {
	const events = crowd(1300);
	const list = events.map(event => event.id);
	const first = pageEnd(list);
	const {page, state} = await open(t, {width: 1440, change: {events}, query: '?fold=0'});
	const start = await inDocument(page);
	assert.ok(start < first, 'the first page is not all in the document');
	await page.locator('main').focus();
	// Down through the whole first page, through one block after another, to the last row read.
	// The next page is asked for as the end comes near, by the list's end or by the keys three rows before it,
	// whichever is first; here it is slow to come.
	const steps = first + 12;
	const release = state.hold('GET events/page');
	for (let i = 0; i < first; i += 1) {
		await page.keyboard.press('j');
		if (i % 10 === 9 || i >= first - 3) await until(() => focused(page), list[i], `after ${i + 1} presses of j`);
	}
	await inSight(page, list[first - 1]);
	// One more press, past the last row read: the key waits for the page and goes on when it arrives.
	await page.keyboard.press('j');
	await page.locator('.list-foot', {hasText: 'Reading older events…'}).waitFor();
	assert.equal(await focused(page), list[first - 1]);
	release();
	await until(() => focused(page), list[first]);
	await until(() => foot(page), `Load older events ${n(pageEnd(list, first))} of 1,300 listed`);
	for (let i = first + 1; i < steps; i += 1) await page.keyboard.press('j');
	await until(() => focused(page), list[steps - 1]);
	await inSight(page, list[steps - 1]);
	assert.ok(pages(state).length >= 2, 'the page after the first was read on the way');
	assert.ok(await inDocument(page) < 150);
	// And back up, into rows that left the document meanwhile.
	for (let i = 0; i < 40; i += 1) await page.keyboard.press('k');
	await until(() => focused(page), list[steps - 41]);
	await inSight(page, list[steps - 41]);
	// With an event open, the keys open the next one in its place.
	await page.keyboard.press('Enter');
	await page.locator(`[data-open-event="${list[steps - 41]}"]`).waitFor();
	await page.keyboard.press('j');
	await page.locator(`[data-open-event="${list[steps - 40]}"]`).waitFor();
	await inSight(page, list[steps - 40]);
	assert.deepEqual(state.writes, []);
});

test('on a phone the page itself scrolls the list: its end brings the older events, and the rows away from the screen are not in the document', async t => {
	const events = crowd(1300);
	const list = events.map(event => event.id);
	const {page, state} = await open(t, {width: 390, touch: true, change: {events}});
	assert.equal(await scrollerOf(page), 'main');
	assert.equal(await page.locator('.list .pane-scroll').evaluate(el => getComputedStyle(el).overflowY), 'visible');
	const first = pageEnd(list);
	assert.equal(await foot(page), `Load older events ${n(first)} of 1,300 listed`);
	// Rows below the screen are ready before they are scrolled to, and those far below are not there.
	const below = await page.evaluate(() => [...document.querySelectorAll('.list [data-event]')].filter(el => el.getBoundingClientRect().top > innerHeight).length);
	assert.ok(below >= 3, `${below} rows are ready below the screen`);
	assert.equal(await gaps(page, 'main'), 0, 'every block within 700 px of the screen has its rows');
	assert.ok(await page.locator('li.block[data-block="out"]').count() > 0);
	assert.equal(await churn(page), 0, 'the rows in the document are at rest');
	// As many blocks as the first page has beyond the zone, one at least.
	let edges = 0;
	while (edges < 3 && await toEdge(page, 'main')) {
		edges += 1;
		await settled(page);
		assert.equal(await churn(page), 0, 'a block at the edge of "near" stays');
		assert.equal(await gaps(page, 'main'), 0);
	}
	assert.ok(edges >= 1);
	await page.locator('main').evaluate(el => el.scrollTo(0, 0));
	await settled(page);
	let listed = first;
	for (let turns = 0; turns < 4; turns += 1) {
		await toEnd(page);
		const now = Number(/([\d,]+) of 1,300 listed/.exec(await foot(page))[1].replaceAll(',', ''));
		assert.ok(now > listed, 'the end of the page brings older events');
		listed = now;
		assert.ok(await inDocument(page) < 150);
	}
	assert.ok(pages(state).slice(1).every(path => path.startsWith('events/page?limit=50&days=1&before=')));
	// Scrolled back up, the first rows are there again.
	await page.locator('main').evaluate(el => el.scrollTo(0, 0));
	await settled(page);
	const top = await onScreen(page, 'main');
	assert.ok(top.length >= 3 && top.every(id => list.indexOf(id) < first), 'the newest rows');
	assert.equal(await churn(page), 0);
	assert.equal(state.count('events'), 0, 'never the whole list');
});

test('after a worker restart a list longer than one request is read on to where it was, and a selection far down it stays', async t => {
	const events = crowd(1300);
	const list = events.map(event => event.id);
	const {page, state} = await open(t, {change: {events}});
	// Read on well past 500 rows, and past the day that the 500th is in: more than one request may carry.
	let listed = 0;
	for (let turns = 0; listed <= 700; turns += 1) {
		assert.ok(turns < 20, 'the list grows');
		await toEnd(page);
		listed = Number(/^Load older events ([\d,]+) of 1,300 listed$/.exec(await foot(page))[1].replaceAll(',', ''));
	}
	await all(page).check();
	assert.equal(await selected(page), listed);
	const before = pages(state).length;

	// The worker restarts: it knows no token from before, and says so when asked what changed.
	state.reindex();
	await poll(page);
	await until(() => pages(state).length > before + 1, true);
	await frame(page);
	const again = pages(state).slice(before);
	assert.equal(again[0], 'events/page?limit=500&days=1&counts=1');
	let first = 500;
	while (first < list.length && dayOf(list[first]) === dayOf(list[first - 1])) first += 1;
	assert.ok(first < listed, 'one request does not carry the list');
	assert.equal(again[1], `events/page?limit=${listed - first}&days=1&before=${list[first - 1]}`);
	assert.equal(again.length, 2, 'the rest in one more request');
	// The list is as long as it was, and every row of it is still selected.
	assert.equal(await foot(page), `Load older events ${n(listed)} of 1,300 listed`);
	assert.equal(await selected(page), listed);
	assert.equal(await all(page).getAttribute('aria-label'), `Select all ${n(listed)} loaded events`);
	assert.deepEqual(state.writes, []);
});
