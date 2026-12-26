// Filters, selection and bulk actions on the Face events and Needs review
// pages, against an in-memory face service that records every write.
// Invented data only. Rebuild before running: the pages are loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { dashboard, event, faceService, faceless, ignored, named, origin, residentA, residentB, uuid } from './people-harness.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

async function open(t, path, data = {}, {width = 1366, touch = false} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'UTC', hasTouch: touch});
	const state = await faceService(page, data);
	await page.goto(origin + path);
	return {page, state};
}

const button = (page, name) => page.getByRole('button', {name, exact: true});
const cards = page => page.locator('article');
const card = (page, n) => page.locator(`article[data-pick="${uuid(n)}"]`);
const tick = (page, n) => card(page, n).locator('.pick input');
const head = page => page.locator('.selectlist .list-head');
const what = page => head(page).locator('.what');
const all = page => head(page).locator('.pick input');
const notices = page => page.locator('.selectlist .notice').allInnerTexts();
const bar = page => page.getByRole('region', {name: /^Actions for the selected/});
const act = (page, name) => bar(page).getByRole('button', {name, exact: true});
const acts = page => bar(page).getByRole('button').evaluateAll(list => list.map(el => el.textContent.trim() || el.getAttribute('aria-label')));
const selected = async page => (await bar(page).count() ? Number.parseInt((await bar(page).locator('.count').innerText()).replaceAll(',', ''), 10) : 0);
const picked = page => page.locator('article[data-picked]').evaluateAll(list => list.map(el => el.dataset.pick));
const toast = (page, text) => page.locator('.toast', {hasText: text});
const dialog = page => page.getByRole('dialog');
const facts = page => dialog(page).locator('.facts li').evaluateAll(list => list.map(el => [el.children[0].textContent, el.children[1].textContent, el.classList.contains('warn')]));
const chip = (page, name) => page.locator('.chip:not(.menu)').filter({hasText: new RegExp(`^\\s*${name}\\s*[\\d,]*\\s*$`)});
const count = (page, name) => chip(page, name).locator('.n:not(.wait)').innerText();
const menu = (page, name) => page.locator('.chip.menu').filter({hasText: name});
const item = (page, name) => page.getByRole('menuitemcheckbox', {name});
const posts = (state, path) => state.writes.filter(write => write.path.endsWith(path));
const query = state => new URLSearchParams(state.lists.at(-1));
const search = page => new URL(page.url()).searchParams;
const focused = page => page.evaluate(() => document.activeElement?.textContent.trim());
const overflow = page => page.locator('main').evaluate(el => el.scrollWidth - el.clientWidth);

// Seven events: three wait for a review (one of them a poor view), two are
// named, one was ignored and one has no face.
const mixed = () => [
	event(1), event(2, {quality_score: 0.2}), event(3, named(residentA)), event(4, ignored(4)), event(5, faceless),
	event(6, named(residentB, {review_state: 'confirmed'})), event(40)
];

test('face events: the chips count what they would show, and a filter replaces the address and clears the selection', async t => {
	const {page, state} = await open(t, '/people/detections', {events: mixed(), people: [residentA, residentB]});
	await what(page).getByText('7 events · 3 need review').waitFor();
	const expected = {Automatic: '5', Confirmed: '1', Ignored: '1', Pending: '0', Identified: '2', Unmatched: '4', Uncertain: '0', 'No usable face': '1'};
	for (const [name, n] of Object.entries(expected)) assert.equal(await count(page, name), n, name);
	assert.equal(await chip(page, 'Pending').getAttribute('data-zero'), '', 'a chip that would show nothing is dimmed');
	assert.equal(state.facets.length, 1, 'with no filter set, one count request serves every group');
	// One card is a link to the person; a name is never a second link.
	assert.equal(await card(page, 3).getByRole('link', {name: 'Resident A'}).getAttribute('href'), '/people/' + residentA.id);
	assert.deepEqual(await card(page, 3).locator('.who, .state').allInnerTexts(), ['Recognised', 'Automatic']);
	assert.deepEqual(await card(page, 1).locator('.who, .state').allInnerTexts(), ['Unknown', 'Needs review']);
	assert.deepEqual(await card(page, 5).locator('.name, .who, .state').allInnerTexts(), ['No face detected', 'No usable face', 'Activity only']);

	// A flat chip: the address is replaced, the selection goes, the other group is counted again.
	await tick(page, 1).check();
	assert.equal(await selected(page), 1);
	const entries = await page.evaluate(() => history.length);
	await chip(page, 'Ignored').click();
	await what(page).getByText('1 event matches · 0 need review').waitFor();
	assert.equal(search(page).get('state'), 'rejected');
	assert.equal(await page.evaluate(() => history.length), entries, 'no history entry for a filter');
	assert.equal(await selected(page), 0);
	assert.equal(query(state).get('review_state'), 'rejected');
	assert.equal(await chip(page, 'Ignored').getAttribute('aria-pressed'), 'true');
	assert.deepEqual([await count(page, 'Automatic'), await count(page, 'Ignored')], ['5', '1'], 'a group is counted without its own filter');
	assert.deepEqual([await count(page, 'Unmatched'), await count(page, 'Identified')], ['1', '0']);
	// The service takes one value for a filter: a second chip of the group replaces the first.
	await chip(page, 'Confirmed').click();
	await what(page).getByText('1 event matches').waitFor();
	assert.equal(search(page).get('state'), 'confirmed');
	assert.equal(await chip(page, 'Ignored').getAttribute('aria-pressed'), 'false');
	await chip(page, 'Confirmed').click();
	await what(page).getByText('7 events · 3 need review').waitFor();
	assert.equal(new URL(page.url()).search, '');

	// A menu chip: people with their counts, one choice, Esc returns to the chip.
	await menu(page, 'Person').click();
	assert.deepEqual(await page.getByRole('menuitemcheckbox').evaluateAll(list => list.map(el => `${el.querySelector('.name').textContent} ${el.querySelector('.n').textContent}`)),
		['Anyone with a name 2', 'No name 5', 'Resident A 1', 'Resident B 1']);
	await item(page, /^Resident A/).click();
	await what(page).getByText('1 event matches').waitFor();
	assert.equal(search(page).get('person'), residentA.id);
	assert.equal(query(state).get('person_id'), residentA.id);
	assert.equal(await menu(page, 'Person').locator('b').innerText(), 'Resident A');
	await item(page, /^No name/).click();
	await what(page).getByText('5 events match').waitFor();
	assert.equal(search(page).get('who'), 'unnamed');
	assert.equal(search(page).get('person'), null);
	assert.equal(query(state).get('linked'), 'false');
	await page.keyboard.press('Escape');
	assert.equal(await page.getByRole('menu').count(), 0);
	assert.ok(await menu(page, 'Person').evaluate(el => el === document.activeElement));
	await menu(page, 'Camera').click();
	assert.match(await item(page, /^porch/).innerText(), /porch\s*5/);
	assert.equal(await item(page, /^drive/).getAttribute('data-zero'), '', 'a camera the other filters leave nothing of stays, dimmed');
	await page.keyboard.press('Escape');

	// The form behind "More": quality and days, which the service applies.
	await menu(page, 'More').click();
	const form = page.getByRole('group', {name: 'More'});
	await form.getByLabel('Face quality').selectOption('good');
	await what(page).getByText('3 events match').waitFor();
	assert.equal(search(page).get('quality'), 'good');
	assert.equal(query(state).get('min_quality'), '0.65');
	await form.getByLabel('From').fill('2026-12-24');
	await form.getByLabel('To').fill('2026-12-24');
	await what(page).getByText('2 events match').waitFor();
	assert.equal(Date.parse(query(state).get('captured_before')) - Date.parse(query(state).get('captured_after')), 86400000);
	assert.equal(await menu(page, 'More').locator('b').innerText(), '2');
	await form.getByRole('button', {name: 'Done'}).click();
	assert.equal(await form.count(), 0);
	await button(page, 'Clear filters').click();
	await what(page).getByText('7 events · 3 need review').waitFor();
	assert.equal(new URL(page.url()).search, '');
	assert.equal(await button(page, 'Clear filters').count(), 0);
	assert.equal(state.writes.length, 0);
});

test('face events: a count keeps the width it had on the last visit while the next one is on its way', async t => {
	const {page} = await open(t, '/people/detections', {events: Array.from({length: 130}, (_, i) => event(i + 1))}, {width: 1920});
	const flat = page.locator('.chipline .chip:not(.menu)');
	const widths = () => flat.evaluateAll(chips => chips.map(el => Math.round(el.getBoundingClientRect().width)));
	const tops = () => page.locator('.chipline .chip').evaluateAll(chips => chips.map(el => Math.round(el.getBoundingClientRect().top)));
	await flat.locator('.n:not(.wait)').first().waitFor();
	assert.ok((await flat.locator('.n').allInnerTexts()).some(text => text.length >= 3), 'a count of three digits is among them');
	const [wide, rows] = [await widths(), await tops()];

	// The next visit: the list answers, the counts do not yet.
	let release;
	const held = new Promise(done => { release = done; });
	await page.route(/\/face\/detections\/facets\/v1/, async route => { await held; await route.fallback(); });
	await page.reload();
	await cards(page).first().waitFor();
	const wells = page.locator('.chipline .n.wait');
	assert.equal(await wells.count(), await flat.count(), 'every count is on its way');
	assert.deepEqual(await wells.allInnerTexts(), (await wells.allInnerTexts()).map(() => ''), 'and none shows a number of last time');
	assert.deepEqual(await widths(), wide, 'each chip is as wide as it was');
	assert.deepEqual(await tops(), rows, 'and where it was');
	release();
	await flat.locator('.n:not(.wait)').first().waitFor();
	assert.equal(await wells.count(), 0);
	assert.deepEqual(await widths(), wide);
	assert.deepEqual(await tops(), rows);
});

test('face events: the counts are asked for beside the list, so a first visit lays the chips out once', async t => {
	// A browser that has never shown the page: no remembered widths. Three-digit counts.
	const {page, state} = await open(t, '/people', {events: Array.from({length: 130}, (_, i) => event(i + 1))}, {width: 1920});
	await page.evaluate(() => localStorage.clear());
	const release = state.hold('/detections');
	const asked = page.waitForResponse(/\/face\/detections\/facets\/v1/);
	await page.goto(origin + '/people/detections');
	// The list has not answered, and the counts are already asked for and answered.
	await asked;
	assert.equal(await cards(page).count(), 0);
	assert.equal(state.lists.length, 0, 'the list is still held');
	await page.locator('.chipline .chip:not(.menu) .n:not(.wait)').first().waitFor();
	const tops = () => page.locator('.chipline .chip').evaluateAll(chips => chips.map(el => Math.round(el.getBoundingClientRect().top)));
	const before = await tops();
	release();
	await cards(page).first().waitFor();
	assert.deepEqual(await tops(), before, 'the chips are where they were when the cards arrive');
	assert.ok((await page.locator('.chipline .chip:not(.menu) .n').allInnerTexts()).some(text => text.length >= 3));
});

test('face events: a link carries its filters, an edited value is dropped, and an older service offers no selection', async t => {
	const events = [event(1), event(2, {quality_score: 0.2}), event(3, named(residentA)), event(40)];
	const {page, state} = await open(t,
		'/people/detections?who=unnamed&quality=good&from=2026-12-24&to=2026-12-24&outcome=bogus', {events, people: [residentA]});
	await what(page).getByText('1 event matches · 1 needs review').waitFor();
	assert.equal(query(state).get('linked'), 'false');
	assert.equal(query(state).get('min_quality'), '0.65');
	assert.equal(query(state).get('outcome'), null);
	assert.equal(await menu(page, 'Person').locator('b').innerText(), 'No name');
	assert.equal(await menu(page, 'More').locator('b').innerText(), '2');
	await menu(page, 'More').click();
	assert.equal(await page.getByLabel('Face quality').inputValue(), 'good');
	await page.keyboard.press('Escape');

	// Nothing matches: say so, and offer the way back.
	await chip(page, 'Confirmed').click();
	await page.getByRole('heading', {name: 'No event matches'}).waitFor();
	assert.equal(await cards(page).count(), 0);
	await page.locator('.empty').getByRole('button', {name: 'Clear filters'}).click();
	await what(page).getByText('4 events · 3 need review').waitFor();

	// A face service without paging sends no row versions: nothing can be selected.
	// It refuses the counts, which are asked for beside the list, and the page goes on without them.
	state.older = true;
	state.facets.length = 0;
	await button(page, 'Refresh').click();
	await page.getByText('This face service is older.', {exact: false}).waitFor();
	assert.ok(state.facets.length > 0, 'the counts were asked for, and refused');
	assert.equal(await cards(page).count(), 4, 'the list is there all the same');
	assert.equal(await page.getByRole('checkbox').count(), 0);
	assert.equal(await menu(page, 'Person').count() + await menu(page, 'More').count() + await chip(page, 'Unmatched').count(), 0);
	assert.equal(await chip(page, 'Automatic').locator('.n').count(), 0, 'and it has no counts');
	await page.keyboard.press('Control+a');
	assert.equal(await selected(page), 0);
	assert.equal(state.writes.length, 0);
});

test('face events: loading shows a skeleton, a failure says so with Try again, and an empty store says why', async t => {
	const {page, state} = await open(t, '/people/detections', {events: []});
	await page.getByRole('heading', {name: 'No face events yet'}).waitFor();
	assert.equal(await button(page, 'Clear filters').count(), 0);
	state.down = true;
	await button(page, 'Refresh').click();
	await page.getByRole('heading', {name: 'Face events could not be loaded'}).waitFor();
	await page.getByText('The face service did not answer. Nothing was changed.').waitFor();
	state.down = false;
	state.events = [event(1)];
	// Hold the list back: the skeleton stands in, marked busy.
	let release;
	const held = new Promise(resolve => (release = resolve));
	await page.route('**/api/face/detections?*', async route => { await held; return route.fallback(); });
	await button(page, 'Try again').click();
	const busy = page.locator('[aria-busy="true"]');
	await busy.waitFor();
	assert.equal(await busy.getAttribute('aria-label'), 'Loading face events');
	assert.ok(await busy.locator('.sk').count() > 5);
	release();
	await what(page).getByText('1 event · 1 needs review').waitFor();
	assert.equal(await busy.count(), 0);
});

test('face events: everything shown, then everything that matches, is deleted after one question; a refused event stays selected', async t => {
	const events = [...Array.from({length: 30}, (_, i) => event(i + 1)), event(31, named(residentA))];
	const {page, state} = await open(t, '/people/detections?limit=20', {events, people: [residentA]});
	await what(page).getByText('20 of 31 events · 20 need review').waitFor();
	assert.equal(await page.locator('article .pick input').count(), 20);
	assert.equal(await bar(page).count(), 0, 'no bar until something is selected');
	assert.equal(await all(page).getAttribute('aria-label'), 'Select all 20 loaded events');

	await all(page).check();
	assert.equal(await selected(page), 20);
	assert.deepEqual((await notices(page)).map(text => text.replace(/\s+/g, ' ')), ['All 20 loaded events are selected. Select all 31 that match']);
	await button(page, 'Select all 31 that match').click();
	await page.locator('.notice', {hasText: 'All 31 events that match are selected.'}).waitFor();
	assert.equal(await selected(page), 31);
	assert.deepEqual(await acts(page), ['Clear selection', 'Label', 'Ignore', 'Delete'], 'the destructive action is last, and no button carries a count');
	state.fate[uuid(2)] = 'changed';

	// One dialog. The named sighting is selected and is not something Delete may touch.
	await act(page, 'Delete').click();
	await dialog(page).getByRole('heading', {name: 'Delete 30 face events?'}).waitFor();
	await dialog(page).getByText('This permanently removes these 30 events and their snapshots.', {exact: false}).waitFor();
	await dialog(page).getByText('This cannot be undone.').waitFor();
	assert.deepEqual(await facts(page), [
		['Events and their snapshots', '30', false],
		['Faces that still wait for a review', '30', true],
		['Skipped: named faces, which are never deleted here', '1', true]
	]);
	assert.equal(await focused(page), 'Cancel');
	await page.keyboard.press('Enter');
	await dialog(page).waitFor({state: 'detached'});
	assert.equal(state.writes.length, 0);
	assert.equal(await selected(page), 31);
	await act(page, 'Delete').click();
	await page.keyboard.press('Escape');
	await dialog(page).waitFor({state: 'detached'});
	assert.equal(state.writes.length, 0);
	assert.equal(await selected(page), 31, 'Esc in the dialog cancels it and keeps the selection');

	await act(page, 'Delete').click();
	await button(page, 'Delete 30 events').click();
	const result = toast(page, 'Deleted 29 of 30 face events.');
	await result.waitFor();
	assert.equal(await result.locator('.msg').innerText(), 'Deleted 29 of 30 face events. 1 not deleted: changed after it was listed. ' +
		'1 skipped: named faces are never deleted here. Everything that is not done stays selected.');
	assert.equal(state.writes.length, 1);
	const [{path, body}] = state.writes;
	assert.equal(path, '/detections/bulk/v1/delete');
	assert.deepEqual(body.items, events.slice(0, 30).map(e => ({id: e.id, revision: 0})));
	assert.deepEqual(state.events.map(e => e.id), [uuid(2), uuid(31)]);

	// The refused event and the named one are what is left, selected, and the refused one says why.
	await what(page).getByText('2 events · 1 needs review').waitFor();
	assert.equal(await selected(page), 2);
	assert.deepEqual(await picked(page), [uuid(2), uuid(31)]);
	await card(page, 2).getByText('Changed after it was listed').waitFor();

	// The toast keeps one action: the list of what was not done, in a dialog.
	await result.getByRole('button', {name: 'Show details'}).click();
	await dialog(page).getByRole('heading', {name: 'Deleted 29 of 30 face events.'}).waitFor();
	await dialog(page).getByText('Changed after it was listed · 1').waitFor();
	assert.match(await dialog(page).locator('li').innerText(), /^porch · .+ · 00000000$/);
	await dialog(page).getByText('Everything that is not done stays selected.').waitFor();
	await dialog(page).getByRole('button', {name: 'Close'}).click();
	await result.getByRole('button', {name: 'Dismiss'}).click();
	assert.equal(state.writes.length, 1);
});

test('face events: a lost reply stops the run, sends nothing more and keeps the rest selected', async t => {
	const events = Array.from({length: 250}, (_, i) => event(i + 1));
	const {page, state} = await open(t, '/people/detections?limit=20', {events});
	await all(page).check();
	await button(page, 'Select all 250 that match').click();
	await page.locator('.notice', {hasText: 'All 250 events that match are selected.'}).waitFor();
	let sent = 0;
	state.lose = path => path.endsWith('/delete') && ++sent === 2;
	await act(page, 'Delete').click();
	await button(page, 'Delete 250 events').click();
	const result = toast(page, 'Deleted 200 of 250 face events.');
	await result.waitFor();
	assert.equal(await result.locator('.msg').innerText(), 'Deleted 200 of 250 face events. The reply for 50 face events was lost or could not be verified. ' +
		'They may have changed. Refresh and check before trying again. Everything that is not done stays selected.');
	assert.equal(await result.getByRole('button', {name: 'Show details'}).count(), 0);
	// Two requests of at most 200 items. The lost one is never repeated.
	assert.deepEqual(posts(state, '/delete').map(write => write.body.items.length), [200, 50]);
	await what(page).getByText('20 of 50 events').waitFor();
	assert.equal(await selected(page), 50);
	assert.ok((await notices(page)).includes('30 of the 50 selected events are not shown here. They stay selected.'));
	assert.equal(state.events.length, 50);
});

test('face events: a long delete shows its progress and can be stopped; what was not sent stays selected', async t => {
	const events = Array.from({length: 450}, (_, i) => event(i + 1));
	const {page, state} = await open(t, '/people/detections?limit=20', {events});
	await all(page).check();
	await button(page, 'Select all 450 that match').click();
	await page.locator('.notice', {hasText: 'All 450 events that match are selected.'}).waitFor();
	const release = state.hold('/detections/bulk/v1/delete');
	await act(page, 'Delete').click();
	await button(page, 'Delete 450 events').click();
	const progress = toast(page, 'Deleting 450 face events');
	await progress.getByRole('progressbar').waitFor();
	assert.equal(await progress.getByRole('progressbar').getAttribute('aria-valuemax'), '450');
	assert.ok(await act(page, 'Delete').isDisabled(), 'one action at a time');
	await progress.getByRole('button', {name: 'Stop'}).click();
	await toast(page, 'stopping after the request that is under way').waitFor();
	release();
	const result = toast(page, 'Deleted 200 of 450 face events.');
	await result.waitFor();
	assert.equal(await result.locator('.msg').innerText(), 'Deleted 200 of 450 face events. 250 face events were not sent. Everything that is not done stays selected.');
	assert.equal(posts(state, '/delete').length, 1, 'nothing is sent after Stop');
	assert.equal(state.events.length, 250);
	await what(page).getByText('20 of 250 events').waitFor();
	assert.equal(await selected(page), 250);
});

test('face events: several faces are ignored and labeled through one dialog each, and a review is undone from the toast or the bar', async t => {
	const events = [event(1), event(2), event(3, named(residentA)), event(4, ignored(4)), event(5, ignored(5)), event(6)];
	const {page, state} = await open(t, '/people/detections', {events, people: [residentA]});
	await what(page).getByText('6 events · 3 need review').waitFor();
	for (const n of [1, 2, 3]) await tick(page, n).check();
	assert.deepEqual(await acts(page), ['Clear selection', 'Label', 'Ignore', 'Delete']);

	// Ignore: the faces are shown as crops, the named sighting is left out, then one question.
	await act(page, 'Ignore').click();
	await dialog(page).getByText('2 selected · 0 left out').waitFor();
	assert.equal(await dialog(page).getByAltText('Face crop').count(), 2);
	assert.equal(await focused(page), 'Cancel');
	await button(page, 'Ignore selected').click();
	await dialog(page).getByRole('heading', {name: 'Ignore 2 faces?'}).waitFor();
	assert.equal(await focused(page), 'Back');
	assert.equal(posts(state, '/review').length, 0);
	await button(page, 'Ignore 2 faces').click();
	await dialog(page).waitFor({state: 'detached'});
	const done = toast(page, 'Ignored 2 faces.');
	await done.waitFor();
	assert.deepEqual(posts(state, '/review')[0].body.items.map(entry => [entry.id, entry.command.action]), [[uuid(1), 'dismiss'], [uuid(2), 'dismiss']]);
	await what(page).getByText('6 events · 1 needs review').waitFor();
	assert.deepEqual(await picked(page), [uuid(3)], 'what was done leaves the selection');

	// The toast takes it back: a fresh preview of each face, then its undo.
	const sentIds = posts(state, '/review')[0].body.items.map(entry => entry.command.request_id);
	await done.getByRole('button', {name: 'Undo', exact: true}).click();
	await toast(page, 'Undid the review of 2 faces.').waitFor();
	assert.deepEqual(posts(state, '/preview').at(-1).body.ids, [uuid(1), uuid(2)]);
	assert.deepEqual(posts(state, '/review')[1].body.items.map(entry => [entry.command.action, entry.command.undo_request_id]), sentIds.map(id => ['undo', id]));
	await what(page).getByText('6 events · 3 need review').waitFor();
	assert.ok(state.events.slice(0, 2).every(e => e.review_eligible && e.review_state === 'auto'));

	// Reviewed faces and nothing that waits: the bar offers the undo in place of Label and Ignore.
	await page.keyboard.press('Escape');
	assert.equal(await selected(page), 0);
	for (const n of [3, 4, 5]) await tick(page, n).check();
	assert.deepEqual(await acts(page), ['Clear selection', 'Undo review', 'Delete']);
	await act(page, 'Undo review').click();
	await dialog(page).getByRole('heading', {name: 'Undo the review of 2 faces?'}).waitFor();
	assert.deepEqual(await facts(page), [['Ignored faces', '2', false], ['Labeled or confirmed faces', '0', false], ['Skipped: no review to undo', '1', true]]);
	assert.equal(await focused(page), 'Cancel');
	const before = posts(state, '/review').length;
	await button(page, 'Undo 2 reviews').click();
	await toast(page, 'Undid the review of 2 faces.').last().waitFor();
	await what(page).getByText('6 events · 5 need review').waitFor();
	assert.equal(posts(state, '/review').length, before + 1);
	assert.deepEqual(posts(state, '/review').at(-1).body.items.map(entry => entry.command.undo_request_id), [uuid(8004), uuid(8005)]);
	assert.deepEqual(await picked(page), [uuid(3)]);

	// Label: an existing profile, chosen once for all the faces.
	await page.keyboard.press('Escape');
	for (const n of [4, 6]) await tick(page, n).check();
	await act(page, 'Label').click();
	await dialog(page).getByText('2 selected · 0 left out').waitFor();
	assert.ok(await button(page, 'Label selected').isDisabled());
	await dialog(page).getByRole('combobox').selectOption(residentA.id);
	await button(page, 'Label selected').click();
	await dialog(page).getByRole('heading', {name: 'Label 2 faces as Resident A?'}).waitFor();
	await dialog(page).getByText('This labels these 2 faces as Resident A.').waitFor();
	await button(page, 'Label 2 faces').click();
	await toast(page, 'Labeled 2 faces as Resident A.').waitFor();
	assert.ok(posts(state, '/review').at(-1).body.items.every(entry => entry.command.action === 'label' && entry.command.person_id === residentA.id && entry.command.name === undefined));
	assert.equal(state.events.filter(e => e.person_id === residentA.id).length, 3);
	assert.equal(posts(state, '/delete').length, 0);

	// Nothing in the selection that an action applies to: it says so and sends nothing.
	await what(page).getByText('6 events · 3 need review').waitFor();
	await tick(page, 3).check();
	const writes = state.writes.length;
	await act(page, 'Delete').click();
	await toast(page, 'This face has a name, so it cannot be deleted here.').waitFor();
	assert.equal(await dialog(page).count(), 0);
	assert.equal(state.writes.length, writes);
});

test('face events: the keyboard selects, clears and asks to delete, and keeps out of fields, menus and dialogs', async t => {
	const events = Array.from({length: 5}, (_, i) => event(i + 1));
	const {page, state} = await open(t, '/people/detections', {events});
	await what(page).getByText('5 events · 5 need review').waitFor();
	// Delete on the focused card, with nothing selected, asks about that one.
	await card(page, 2).focus();
	await page.keyboard.press('Delete');
	await dialog(page).getByRole('heading', {name: 'Delete 1 face event?'}).waitFor();
	await page.keyboard.press('x');
	await page.keyboard.press('Escape');
	await dialog(page).waitFor({state: 'detached'});
	assert.equal(await selected(page), 0, 'no letter fires under a dialog');
	// x selects the focused card, Shift x the range from the last one.
	await card(page, 2).focus();
	await page.keyboard.press('x');
	assert.deepEqual(await picked(page), [uuid(2)]);
	const height = (await card(page, 2).boundingBox()).height;
	await card(page, 4).focus();
	await page.keyboard.press('Shift+X');
	assert.deepEqual(await picked(page), [uuid(2), uuid(3), uuid(4)]);
	assert.equal((await card(page, 2).boundingBox()).height, height, 'a selected card keeps its size');
	await page.keyboard.press('x');
	assert.deepEqual(await picked(page), [uuid(2), uuid(3)]);
	// A click with Shift does the same with the mouse.
	await tick(page, 5).click({modifiers: ['Shift']});
	assert.deepEqual(await picked(page), [uuid(2), uuid(3), uuid(4), uuid(5)]);
	await page.keyboard.press('Escape');
	assert.equal(await selected(page), 0);
	await page.keyboard.press('Control+a');
	assert.equal(await selected(page), 5);
	assert.ok(await all(page).isChecked());

	// In a field and in a menu the keys are the field's and the menu's.
	await menu(page, 'More').click();
	await page.getByRole('group', {name: 'More'}).getByLabel('From').focus();
	for (const key of ['x', 'Delete', 'Control+a']) await page.keyboard.press(key);
	assert.equal(await dialog(page).count(), 0);
	await page.keyboard.press('Escape');
	assert.equal(await selected(page), 5, 'Esc closes the form first');
	await menu(page, 'Camera').click();
	await item(page, /^porch/).waitFor();
	for (const key of ['x', 'Delete']) await page.keyboard.press(key);
	assert.equal(await dialog(page).count(), 0);
	await page.keyboard.press('Escape');
	assert.equal(await selected(page), 5);
	// Esc with the focus still on the chip of an open menu closes that menu, not the selection.
	await menu(page, 'Camera').click();
	await item(page, /^porch/).waitFor();
	await menu(page, 'Camera').focus();
	await page.keyboard.press('Escape');
	assert.equal(await page.getByRole('menu').count(), 0);
	assert.equal(await selected(page), 5);

	// Delete asks about the selection; Ctrl Z takes back the last job that offers it.
	await card(page, 1).focus();
	await page.keyboard.press('Delete');
	await dialog(page).getByRole('heading', {name: 'Delete 5 face events?'}).waitFor();
	await page.keyboard.press('Escape');
	await page.keyboard.press('Escape');
	assert.equal(await selected(page), 0);
	await card(page, 1).focus();
	await page.keyboard.press('x');
	await act(page, 'Ignore').click();
	await button(page, 'Ignore selected').click();
	await button(page, 'Ignore 1 face').click();
	await toast(page, 'Ignored 1 face.').waitFor();
	await card(page, 1).getByText('Ignored', {exact: true}).waitFor();
	await card(page, 1).focus();
	await page.keyboard.press('Control+z');
	await toast(page, 'Undid the review of 1 face.').waitFor();
	await card(page, 1).getByText('Needs review').waitFor();
	assert.deepEqual(posts(state, '/review').map(write => write.body.items[0].command.action), ['dismiss', 'undo']);
	assert.equal(posts(state, '/delete').length, 0);
});

test('face events on a phone: chips in one row, a menu from the bottom, Select or a long press, and a bar that floats', async t => {
	const events = Array.from({length: 8}, (_, i) => event(i + 1, i === 2 ? named(residentA) : {}));
	const {page, state} = await open(t, '/people/detections', {events, people: [residentA]}, {width: 390, touch: true});
	await what(page).getByText('8 events · 7 need review').waitFor();
	assert.equal(await overflow(page), 0);
	// One row of chips that scrolls sideways.
	const line = page.locator('.chipline');
	assert.ok(await line.evaluate(el => el.scrollWidth > el.clientWidth && getComputedStyle(el).flexWrap === 'nowrap'));
	assert.equal(new Set(await line.locator('.chip').evaluateAll(list => list.map(el => Math.round(el.getBoundingClientRect().top)))).size, 1);
	// A menu opens as a sheet from the bottom of the screen.
	await menu(page, 'Camera').scrollIntoViewIfNeeded();
	await menu(page, 'Camera').tap();
	const sheet = await page.getByRole('menu').boundingBox();
	assert.ok(sheet.x >= 0 && sheet.x + sheet.width <= 390 && sheet.y + sheet.height > 800 && sheet.y + sheet.height <= 844);
	assert.ok((await item(page, /^porch/).boundingBox()).height >= 44);
	await page.keyboard.press('Escape');
	await menu(page, 'More').tap();
	const form = await page.getByRole('group', {name: 'More'}).boundingBox();
	assert.ok(form.x >= 0 && form.x + form.width <= 390 && form.y + form.height <= 844 && form.y + form.height > 800);
	for (const field of await page.getByRole('group', {name: 'More'}).locator('input, select, button').all()) assert.ok((await field.boundingBox()).height >= 44);
	await page.getByRole('group', {name: 'More'}).getByRole('button', {name: 'Done'}).tap();

	// No checkboxes until selecting starts.
	assert.equal(await page.locator('.selectlist .pick').count(), 0);
	assert.equal(await bar(page).count(), 0);
	// A long press starts it with that card, and does not press what was under the finger.
	const where = card(page, 2).locator('.name');
	await where.dispatchEvent('pointerdown', {pointerType: 'touch', isPrimary: true});
	await page.waitForTimeout(650);
	await where.dispatchEvent('pointerup', {pointerType: 'touch', isPrimary: true});
	await where.dispatchEvent('click');
	assert.deepEqual(await picked(page), [uuid(2)]);
	assert.equal(await page.locator('.selectlist .pick').count(), 9);
	await tick(page, 1).tap();
	assert.equal(await selected(page), 2);
	// The bar is fixed above the bottom of the screen, with 44 px targets, inside the screen.
	const box = await bar(page).boundingBox();
	assert.equal(await bar(page).evaluate(el => getComputedStyle(el).position), 'fixed');
	assert.ok(box.x >= 0 && box.x + box.width <= 390 && box.y + box.height <= 844 && box.y > 700);
	for (const control of [...await bar(page).getByRole('button').all(), tick(page, 1), all(page), button(page, 'Done'), button(page, 'Refresh'),
		card(page, 1).getByRole('button', {name: 'Review face'}), ...await line.locator('.chip').all(), ...await page.locator('main .sub-nav a').all()]) {
		const size = await control.boundingBox();
		assert.ok(size.width >= 44 && size.height >= 44, `${(await control.getAttribute('aria-label')) ?? (await control.innerText())} is ${size.width} by ${size.height}`);
	}
	assert.ok((await head(page).boundingBox()).height <= 64, 'the heading stays one line');
	assert.equal(await overflow(page), 0);
	// The confirmation fits the screen and its buttons are full width.
	await act(page, 'Delete').tap();
	await dialog(page).getByRole('heading', {name: 'Delete 2 face events?'}).waitFor();
	const asked = await dialog(page).boundingBox();
	assert.ok(asked.x >= 0 && asked.x + asked.width <= 390);
	const [cancel, confirm] = [await button(page, 'Cancel').boundingBox(), await button(page, 'Delete 2 events').boundingBox()];
	assert.ok(cancel.height >= 44 && confirm.height >= 44 && cancel.width + confirm.width > asked.width * 0.75, 'the buttons share the full width');
	await button(page, 'Cancel').tap();
	// The faces to ignore fit too, and a face can be left out.
	await act(page, 'Ignore').tap();
	await dialog(page).getByText('2 selected · 0 left out').waitFor();
	assert.ok(await dialog(page).evaluate(el => el.scrollWidth <= el.clientWidth));
	await dialog(page).getByRole('checkbox').nth(1).tap();
	await dialog(page).getByText('1 selected · 1 left out').waitFor();
	await button(page, 'Cancel').tap();
	// Done ends selecting: the selection, the checkboxes and the bar go.
	await button(page, 'Done').tap();
	assert.equal(await bar(page).count(), 0);
	assert.equal(await page.locator('.selectlist .pick').count(), 0);
	await button(page, 'Select').tap();
	assert.equal(await page.locator('.selectlist .pick').count(), 9);
	assert.deepEqual(state.writes.filter(write => !write.path.endsWith('/preview')), []);
});

// --- Needs review ---

// Six faces that wait: two cameras, three steps of quality, two days.
const waiting = () => [
	event(1), event(2, {quality_score: 0.2}), event(3, {quality_score: 0.5}), event(4), event(5, {quality_score: 0.3}),
	event(30, {quality_score: 0.5}), event(7, named(residentA))
];

test('needs review: the chips count the queue, a filter stays in the address and clears the selection', async t => {
	const {page, state} = await open(t, '/people/unknowns', {events: waiting(), people: [residentA]});
	await what(page).getByText('6 faces to review').waitFor();
	assert.equal(await cards(page).count(), 6, 'a named sighting is not in the queue');
	assert.deepEqual([await count(page, 'Good'), await count(page, 'Usable'), await count(page, 'Low')], ['2', '4', '2']);
	assert.deepEqual(state.lists, ['?grouped=true&unknowns_only=true&limit=100']);
	assert.equal(state.facets.length, 0, 'the queue is counted where it is shown');

	await tick(page, 1).check();
	assert.equal(await selected(page), 1);
	const entries = await page.evaluate(() => history.length);
	await chip(page, 'Low').click();
	await what(page).getByText('2 of 6 faces match').waitFor();
	assert.equal(search(page).get('quality'), 'low');
	assert.equal(await page.evaluate(() => history.length), entries, 'no history entry for a filter');
	assert.equal(await selected(page), 0);
	assert.equal(await chip(page, 'Low').getAttribute('aria-pressed'), 'true');
	assert.deepEqual(await cards(page).evaluateAll(list => list.map(el => el.dataset.pick)), [uuid(2), uuid(5)]);
	// One step at a time: a second chip replaces the first.
	await chip(page, 'Usable').click();
	await what(page).getByText('4 of 6 faces match').waitFor();
	assert.equal(search(page).get('quality'), 'usable');
	// The camera menu counts with the quality as it is.
	await menu(page, 'Camera').click();
	assert.deepEqual(await page.getByRole('menuitemcheckbox').evaluateAll(list => list.map(el => `${el.querySelector('.name').textContent} ${el.querySelector('.n').textContent}`)),
		['drive 2', 'porch 2']);
	await item(page, /^drive/).click();
	await what(page).getByText('2 of 6 faces match').waitFor();
	assert.equal(search(page).get('camera'), 'camera.drive');
	await page.keyboard.press('Escape');
	assert.deepEqual([await count(page, 'Good'), await count(page, 'Usable'), await count(page, 'Low')], ['0', '2', '0']);
	// Days, behind their own chip.
	await menu(page, 'Dates').click();
	const form = page.getByRole('group', {name: 'Dates'});
	assert.equal(await form.getByLabel('Face quality').count(), 0, 'quality has its chips here');
	await form.getByLabel('From').fill('2026-12-24');
	await what(page).getByText('1 of 6 faces matches').waitFor();
	assert.equal(search(page).get('from'), '2026-12-24');
	assert.match(await menu(page, 'Dates').locator('b').innerText(), /^from /);
	await form.getByLabel('From').fill('2026-12-25');
	await page.getByRole('heading', {name: 'No face matches'}).waitFor();
	await page.getByText('The filters look at the 6 faces that wait for a review.').waitFor();
	assert.equal(await cards(page).count(), 0);
	await form.getByRole('button', {name: 'Done'}).click();
	await page.locator('.empty').getByRole('button', {name: 'Clear filters'}).click();
	await what(page).getByText('6 faces to review').waitFor();
	assert.equal(new URL(page.url()).search, '');
	assert.deepEqual(state.lists, ['?grouped=true&unknowns_only=true&limit=100'], 'a filter reads nothing again');
	assert.equal(state.writes.length, 0);

	// A link opens the queue narrowed; an edited value is dropped.
	await page.goto(origin + '/people/unknowns?camera=camera.drive&quality=bogus');
	await what(page).getByText('2 of 6 faces match').waitFor();
	assert.equal(await menu(page, 'Camera').locator('b').innerText(), 'drive');
});

test('needs review: a range is labeled as a new profile, a refused face stays selected and says why, and Undo takes it back', async t => {
	const events = Array.from({length: 5}, (_, i) => event(i + 1));
	const {page, state} = await open(t, '/people/unknowns', {events, people: [residentA]});
	await what(page).getByText('5 faces to review').waitFor();
	await tick(page, 1).check();
	await tick(page, 4).click({modifiers: ['Shift']});
	assert.deepEqual(await picked(page), [1, 2, 3, 4].map(uuid));
	assert.deepEqual(await acts(page), ['Clear selection', 'Label', 'Ignore', 'Delete']);
	state.review[uuid(3)] = 409;

	await act(page, 'Label').click();
	await dialog(page).getByText('4 selected · 0 left out').waitFor();
	// A face can be left out before anything is sent.
	await dialog(page).getByRole('checkbox').nth(3).uncheck();
	await dialog(page).getByText('3 selected · 1 left out').waitFor();
	await dialog(page).getByRole('combobox').selectOption('new');
	await dialog(page).getByLabel('New person name').fill('resident a');
	await dialog(page).getByText('This name already has a profile. Choose it from the list.').waitFor();
	assert.ok(await button(page, 'Label selected').isDisabled());
	await dialog(page).getByLabel('New person name').fill('  Guest C ');
	await button(page, 'Label selected').click();
	await dialog(page).getByRole('heading', {name: 'Label 3 faces as Guest C?'}).waitFor();
	assert.equal(posts(state, '/review').length, 0);
	await button(page, 'Label 3 faces').click();
	const result = toast(page, 'Labeled 2 of 3 faces as Guest C.');
	await result.waitFor();
	assert.equal(await result.locator('.msg').innerText(),
		'Labeled 2 of 3 faces as Guest C. 1 not labeled: changed or already reviewed. Everything that is not done stays selected.');
	// The first label creates the profile, alone; the rest carry its ID and never the name.
	const sent = posts(state, '/review').map(write => write.body.items.map(entry => [entry.id, entry.command.name ?? null, entry.command.person_id ?? null]));
	const made = state.people.find(p => p.name === 'Guest C');
	assert.deepEqual(sent, [[[uuid(1), 'Guest C', null]], [[uuid(2), null, made.id], [uuid(3), null, made.id]]]);
	assert.equal(state.people.filter(p => p.name === 'Guest C').length, 1);
	// The queue is read again: the refused face and the one left out are still selected.
	await what(page).getByText('3 faces to review').waitFor();
	assert.deepEqual(await picked(page), [uuid(3), uuid(4)]);
	await card(page, 3).getByText('Changed or already reviewed').waitFor();
	await result.getByRole('button', {name: 'Show details'}).click();
	await dialog(page).getByText('Changed or already reviewed · 1').waitFor();
	await dialog(page).getByRole('button', {name: 'Close'}).click();

	// Undo on the toast restores the two faces to the queue.
	await result.getByRole('button', {name: 'Undo', exact: true}).click();
	await toast(page, 'Undid the review of 2 faces.').waitFor();
	await what(page).getByText('5 faces to review').waitFor();
	assert.ok(state.events.every(e => e.person_id === null && e.review_eligible));
	assert.equal(posts(state, '/delete').length, 0);
});

test('needs review: Delete asks with what is unusual about it, a failure offers Try again, and a hidden page closes the view', async t => {
	const events = Array.from({length: 3}, (_, i) => event(i + 1, i === 0 ? {appearances: 3, group_revision: 'a1'.repeat(32)} : {}));
	const {page, state} = await open(t, '/people/unknowns', {events});
	await what(page).getByText('3 faces to review').waitFor();
	await card(page, 1).getByText('Best of 3 available photos').waitFor();
	assert.equal(await card(page, 1).getByRole('button', {name: 'Related appearances'}).count(), 1);
	// Every face here still waits: the dialog says so in amber.
	await page.keyboard.press('Control+a');
	assert.equal(await selected(page), 3);
	await page.keyboard.press('Delete');
	await dialog(page).getByRole('heading', {name: 'Delete 3 face events?'}).waitFor();
	assert.deepEqual(await facts(page), [
		['Events and their snapshots', '3', false],
		['Faces that still wait for a review', '3', true],
		['Best photo of a visit with more photos', '1', true]
	]);
	await button(page, 'Delete 3 events').click();
	await toast(page, 'Deleted 3 face events.').waitFor();
	await page.getByText('No faces to review.').waitFor();
	await page.getByRole('heading', {name: 'All caught up'}).waitFor();
	assert.equal(await bar(page).count(), 0);
	assert.equal(await page.locator('.chipline').count(), 0, 'nothing to filter');
	assert.deepEqual(posts(state, '/delete')[0].body.items.map(entry => entry.id), [1, 2, 3].map(uuid));

	// The face service is away: plain words and one way on.
	state.down = true;
	await button(page, 'Refresh').click();
	await page.getByRole('heading', {name: 'The review queue could not be loaded'}).waitFor();
	state.down = false;
	state.events = [event(8), event(9)];
	let release;
	const held = new Promise(resolve => (release = resolve));
	await page.route('**/api/face/detections?*', async route => { await held; return route.fallback(); });
	await button(page, 'Try again').click();
	const busy = page.locator('[aria-busy="true"]');
	await busy.waitFor();
	assert.equal(await busy.getAttribute('aria-label'), 'Loading the review queue');
	release();
	await what(page).getByText('2 faces to review').waitFor();

	// The page is hidden: faces and the selection go, and nothing is sent.
	await tick(page, 8).check();
	const writes = state.writes.length;
	await page.evaluate(() => {
		Object.defineProperty(document, 'hidden', {configurable: true, get: () => true});
		document.dispatchEvent(new Event('visibilitychange'));
	});
	await page.getByRole('heading', {name: 'Private view closed'}).waitFor();
	assert.equal(await cards(page).count() + await bar(page).count(), 0);
	await page.evaluate(() => { delete document.hidden; });
	await button(page, 'Check again').click();
	await what(page).getByText('2 faces to review').waitFor();
	assert.equal(await selected(page), 0);
	assert.equal(state.writes.length, writes);
});

test('needs review on a phone: Select, then ignore with the keyboard alone; every control is 44 px and nothing overflows', async t => {
	const events = Array.from({length: 4}, (_, i) => event(i + 1));
	const {page, state} = await open(t, '/people/unknowns', {events}, {width: 390, touch: true});
	await what(page).getByText('4 faces to review').waitFor();
	await card(page, 1).getByRole('button', {name: 'Review face'}).waitFor();
	assert.equal(await overflow(page), 0);
	assert.equal(await page.locator('.selectlist .pick').count(), 0);
	// The wider jobs, their panel and the filters are finger sized.
	await button(page, 'Clean up activity').tap();
	const panel = page.getByRole('region', {name: 'Clean up activity'});
	for (const control of [button(page, 'Rescan faces'), button(page, 'Clean up activity'), button(page, 'Refresh'), button(page, 'Select'),
		...await panel.locator('select, input, button').all(), ...await page.locator('.chipline .chip').all(),
		card(page, 1).getByRole('button', {name: 'Review face'}), ...await page.locator('main .sub-nav a').all()]) {
		const size = await control.boundingBox();
		assert.ok(size.width >= 44 && size.height >= 44, `${(await control.getAttribute('aria-label')) ?? (await control.innerText())} is ${size.width} by ${size.height}`);
	}
	assert.equal(await overflow(page), 0);
	await button(page, 'Clean up activity').tap();
	assert.equal(await panel.count(), 0);

	// Select starts it. From there the keyboard does the rest.
	await button(page, 'Select').tap();
	assert.equal(await page.locator('.selectlist .pick').count(), 5);
	await tick(page, 2).focus();
	await page.keyboard.press('Space');
	await card(page, 3).focus();
	await page.keyboard.press('x');
	assert.deepEqual(await picked(page), [uuid(2), uuid(3)]);
	assert.equal(await bar(page).evaluate(el => getComputedStyle(el).position), 'fixed');
	await act(page, 'Ignore').focus();
	await page.keyboard.press('Enter');
	await dialog(page).getByText('2 selected · 0 left out').waitFor();
	assert.ok(await dialog(page).evaluate(el => el.scrollWidth <= el.clientWidth));
	assert.equal(await focused(page), 'Cancel');
	await page.keyboard.press('Tab');
	assert.equal(await focused(page), 'Ignore selected');
	await page.keyboard.press('Enter');
	await dialog(page).getByRole('heading', {name: 'Ignore 2 faces?'}).waitFor();
	assert.equal(await focused(page), 'Back');
	await page.keyboard.press('Tab');
	assert.equal(await focused(page), 'Ignore 2 faces');
	const sizes = await dialog(page).getByRole('button').evaluateAll(list => list.map(el => el.getBoundingClientRect().height));
	assert.ok(sizes.every(height => height >= 44), sizes.join(' '));
	await page.keyboard.press('Enter');
	const done = toast(page, 'Ignored 2 faces.');
	await done.waitFor();
	await what(page).getByText('2 faces to review').waitFor();
	assert.deepEqual(posts(state, '/review')[0].body.items.map(entry => [entry.id, entry.command.action]), [[uuid(2), 'dismiss'], [uuid(3), 'dismiss']]);
	// The toast sits clear of where the bar floats, inside the screen.
	const box = await done.boundingBox();
	assert.ok(box.x >= 0 && box.x + box.width <= 390 && box.y + box.height <= 844);
	assert.equal(await overflow(page), 0);
	assert.equal(posts(state, '/delete').length, 0);
});
