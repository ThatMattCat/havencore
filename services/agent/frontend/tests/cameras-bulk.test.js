// Selecting camera events and acting on several at once, against an
// in-memory camera worker that records every write and runs the jobs the
// actions are sent as. Invented data only. Recently deleted, Undo, a job
// found again after a reload and a worker that keeps nothing are in
// cameras-trash.test.js.
// Rebuild before running: the pages are loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { cameraService, dashboard, ids, origin, settled, until } from './cameras-harness.js';
import { crowd, events as fixtureEvents, row as listRow } from './fixtures-cameras.js';
import { sizeWords } from '../src/lib/cameras/bulk.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

const NOW = new Date('2027-01-12T14:10:00Z');
const newest = (a, b) => (a.id < b.id ? 1 : -1);
const history = count => [...structuredClone(fixtureEvents), ...crowd(count, Date.UTC(2027, 0, 10, 18, 0))].sort(newest);
const SUNDAY = [ids.CONCERN, ids.AWAY, ids.NO_VERDICT];
const time = id => `${id.slice(9, 11)}:${id.slice(11, 13)}`;

async function open(t, {width = 1366, change, query = '', touch = false} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'Asia/Tokyo', hasTouch: touch});
	await page.clock.setFixedTime(NOW);
	const state = await cameraService(page, change);
	await page.goto(origin + '/cameras' + query);
	await page.locator('.list .list-head .what').waitFor();
	await settled(page);
	return {page, state};
}

const row = (page, id) => page.locator(`[data-event="${id}"]`);
const line = (page, id) => page.locator('li.row', {has: row(page, id)});
const tick = (page, id) => line(page, id).locator('.pick input');
const all = page => page.locator('.list .list-head .pick input');
const bar = page => page.getByRole('region', {name: 'Actions for the selected events'});
const act = (page, name) => bar(page).getByRole('button', {name, exact: true});
const selected = async page => (await bar(page).count() ? Number.parseInt((await bar(page).locator('.count').innerText()).replaceAll(',', ''), 10) : 0);
const picked = page => page.locator('li.row[data-picked] [data-event]').evaluateAll(list => list.map(el => el.dataset.event));
const day = (page, name) => page.locator('.day', {has: page.getByRole('heading', {name, exact: true})});
const notice = page => page.locator('.list .notice');
const toast = (page, text) => page.locator('.toast', {hasText: text});
const dialog = page => page.getByRole('dialog');
const facts = page => dialog(page).locator('.facts li').evaluateAll(list => list.map(el => [el.children[0].textContent, el.children[1].textContent, el.classList.contains('warn')]));
const deletes = state => state.writes.filter(write => write.method === 'DELETE').map(write => write.path.split('/')[1]);
// The jobs the page asked for, and the requests that were not a job.
const jobs = state => state.started;
const others = state => state.writes.filter(write => !write.path.startsWith('jobs'));
const meter = toast => toast.getByRole('progressbar');
const chip = (page, name) => page.locator('.chip:not(.menu)').filter({hasText: new RegExp(`^\\s*${name}\\s*[\\d,]+\\s*$`)});

test('rows, days, runs and everything that matches can be selected; a range with Shift', async t => {
	const events = history(60);
	const {page, state} = await open(t, {change: {events}});
	assert.equal(await bar(page).count(), 0, 'no bar until something is selected');
	assert.equal(await all(page).getAttribute('aria-label'), `Select all ${events.length} loaded events`);

	// One row. The checkbox is its own control: the event does not open.
	await tick(page, ids.NIGHT).check();
	assert.equal(await selected(page), 1);
	assert.equal(await line(page, ids.NIGHT).getAttribute('data-picked'), '');
	assert.equal(await page.locator('[data-open-event]').count(), 0);
	assert.equal(await all(page).evaluate(el => el.indeterminate), true);
	assert.deepEqual(await bar(page).getByRole('button').evaluateAll(list => list.map(el => el.textContent.trim() || el.getAttribute('aria-label'))),
		['Clear selection', 'Judge again', 'Right', 'Delete'], 'the destructive action is last');

	// Shift-click selects from the last one to this one, over the rows as listed.
	await tick(page, ids.ARRIVAL).click({modifiers: ['Shift']});
	assert.deepEqual(await picked(page), [ids.NIGHT, ids.YARD_NEXT, ids.YARD_FIRST, ids.ARRIVAL]);
	// And clears a range the same way.
	await tick(page, ids.YARD_NEXT).click({modifiers: ['Shift']});
	assert.deepEqual(await picked(page), [ids.NIGHT]);
	await bar(page).getByRole('button', {name: 'Clear selection'}).click();
	assert.equal(await bar(page).count(), 0);

	// A day: every event of it, folded or not. Then the day clears.
	const sunday = events.filter(event => event.id.startsWith('20270110'));
	await day(page, 'Sunday').getByRole('button', {name: /^Select day: Sunday/}).click();
	assert.equal(await selected(page), sunday.length);
	assert.ok(sunday.length > await day(page, 'Sunday').locator('li.row').count(), 'the folded events of the day are selected too');
	for (const id of SUNDAY) assert.equal(await line(page, id).getAttribute('data-picked'), '');
	// A folded run shows that its events are selected, and selects or clears them all.
	const run = day(page, 'Sunday').locator('li.run').first();
	const held = Number(await run.locator('.stack b').innerText());
	assert.equal(await run.locator('.pick input').isChecked(), true);
	await run.locator('.pick input').uncheck();
	assert.equal(await selected(page), sunday.length - held);
	await run.getByRole('button', {expanded: false}).click();
	await run.locator('~ li.row .pick input').first().check();
	assert.equal(await run.locator('.pick input').evaluate(el => el.indeterminate), true, 'a run with some of its events selected');
	assert.equal(await selected(page), sunday.length - held + 1);
	await run.locator('.pick input').check();
	assert.equal(await selected(page), sunday.length);
	await day(page, 'Sunday').getByRole('button', {name: /^Clear day: Sunday/}).click();
	assert.equal(await selected(page), 0);

	// Everything listed, which is everything stored here: the heading says so.
	await all(page).check();
	assert.equal(await selected(page), events.length);
	assert.equal(await notice(page).innerText(), `All ${events.length} events that match are selected.`);
	await tick(page, ids.NIGHT).uncheck();
	assert.equal(await notice(page).count(), 0);
	assert.equal(await all(page).evaluate(el => el.indeterminate), true);
	await all(page).check();
	await all(page).uncheck();
	assert.equal(await selected(page), 0);

	// With a filter, everything means everything that matches it. The open
	// event stays in the list when it does not match, and is not swept up.
	await row(page, ids.STREET).click();
	await page.locator(`[data-open-event="${ids.STREET}"]`).waitFor();
	await chip(page, 'Notable').click();
	await chip(page, 'Concern').click();
	await page.waitForURL(url => url.searchParams.get('level') === 'notable,concern');
	const flagged = events.filter(event => ['notable', 'concern'].includes(listRow(event).verdict?.level)).map(event => event.id);
	await until(() => all(page).getAttribute('aria-label'), `Select all ${flagged.length} loaded events`);
	await line(page, ids.STREET).waitFor();
	await all(page).check();
	assert.equal(await selected(page), flagged.length);
	assert.equal(await notice(page).innerText(), `All ${flagged.length} events that match are selected.`);
	assert.equal(await line(page, ids.STREET).getAttribute('data-picked'), null);
	assert.deepEqual((await picked(page)).toSorted(), flagged.toSorted());
	// An event that leaves the list leaves the selection: nothing is selected unseen.
	await chip(page, 'Notable').click();
	await until(() => picked(page), flagged.filter(id => listRow(events.find(event => event.id === id)).verdict.level === 'concern'));
	assert.equal(await selected(page), (await picked(page)).length);
	// Esc clears.
	await page.locator('main').focus();
	await page.keyboard.press('Escape');
	assert.equal(await bar(page).count(), 0);
	assert.deepEqual(state.writes, [], 'selecting writes nothing');
});

test('Delete asks once, with what is in the selection, and says how long the events can be brought back', async t => {
	const {page, state} = await open(t, {change: {away: new Set([ids.AWAY])}});
	const whole = await page.locator('.list .list-head .what').innerText();
	assert.match(whole, /^11 events · /);
	await row(page, ids.ARRIVAL).click();
	await page.locator(`[data-open-event="${ids.ARRIVAL}"]`).waitFor();
	await all(page).check();
	assert.equal(await selected(page), 11);
	await act(page, 'Delete').click();

	// One dialog: the number that will really go, the storage, and what the owner might not expect.
	const sheet = dialog(page);
	await sheet.getByRole('heading', {name: 'Delete 9 events?'}).waitFor();
	const rows = fixtureEvents.map(listRow).filter(event => ![ids.RECORDING, ids.AWAY].includes(event.id));
	const people = rows.filter(event => (event.clear_labels ?? event.labels)?.person > 0).length;
	assert.deepEqual(await facts(page), [
		['Video and pictures', sizeWords(rows.reduce((sum, event) => sum + event.bytes, 0)), false],
		['No concern', '5', false],
		['Notable or concern', '2', true],
		['With a person in them', String(people), true],
		['Skipped: being recorded', '1', true],
		['Skipped: on the share, which is unavailable', '1', true]
	]);
	const words = await sheet.innerText();
	assert.match(words, /They leave the list now\. Their video and pictures are removed from storage after 24 hours; until then you can bring them back from Recently deleted in Settings\./);
	assert.doesNotMatch(words, /permanent|cannot be restored/i, 'nothing is lost for a day');
	assert.equal(await page.evaluate(() => document.activeElement?.textContent), 'Cancel', 'Cancel has the focus');
	await sheet.getByRole('button', {name: 'Delete 9 events', exact: true}).waitFor();
	assert.equal(await page.getByRole('dialog').count(), 1);
	// Enter on the focused button, Esc and the Cancel button all leave everything alone.
	await page.keyboard.press('Enter');
	await sheet.waitFor({state: 'detached'});
	assert.deepEqual(state.writes, []);
	assert.equal(await selected(page), 11);
	await act(page, 'Delete').click();
	await page.keyboard.press('Escape');
	await sheet.waitFor({state: 'detached'});
	assert.equal(await selected(page), 11, 'Esc closes the dialog, not the selection');
	assert.deepEqual(state.writes, []);
	assert.deepEqual(state.selections, [], 'the page holds these rows: the worker is not asked what is in them');

	// The worker cannot move one of them, and another is in its hands just then. The rest go; these two stay, selected.
	state.jobFail[ids.STREET] = 'The event could not be moved. It is where it was.';
	state.jobSkip[ids.EMPTY] = 'busy';
	state.jobStep = 0; // the job waits for the test
	await act(page, 'Delete').click();
	await sheet.getByRole('button', {name: 'Delete 9 events', exact: true}).click();
	// One job for the nine that can go, by their ids. More than six: its progress, with Stop.
	const working = toast(page, 'Deleting 9 events');
	await working.waitFor();
	assert.deepEqual(jobs(state), [{action: 'delete', ids: jobs(state)[0].ids}]);
	assert.deepEqual(jobs(state)[0].ids.toSorted(), rows.map(event => event.id).toSorted(), 'none for the two that were skipped');
	assert.deepEqual(deletes(state), [], 'and no request per event');
	assert.equal(await meter(working).getAttribute('aria-valuemax'), '9');
	assert.equal(await meter(working).getAttribute('aria-valuenow'), '0');
	await working.getByRole('button', {name: 'Stop'}).waitFor();
	assert.equal(await act(page, 'Judge again').isDisabled(), true, 'one action at a time');
	state.jobStep = 4;
	const result = toast(page, 'moved to Recently deleted');
	await result.waitFor();
	assert.equal(await result.locator('.msg').innerText(), [
		'7 events moved to Recently deleted.',
		`1 not deleted: the event could not be moved (${time(ids.STREET)}).`,
		'1 skipped: being recorded.',
		'1 skipped: on the share, which is unavailable.',
		'1 skipped: in use by the worker just then.'
	].join(' '));
	assert.ok(await result.evaluate(el => el.classList.contains('bad')), 'a result with failures stays until dismissed');
	await working.waitFor({state: 'detached'});
	assert.equal(others(state).length, 0);
	await page.waitForFunction(() => document.querySelectorAll('[data-event]').length === 4);
	assert.deepEqual((await picked(page)).toSorted(), [ids.RECORDING, ids.STREET, ids.EMPTY, ids.AWAY].toSorted());
	assert.equal(await selected(page), 4);
	// The event that failed says why in its row. The worker names no skipped event, so those rows say nothing.
	await line(page, ids.STREET).getByText('Not deleted: the event could not be moved').waitFor();
	assert.equal(await line(page, ids.EMPTY).locator('.note.bad').count(), 0);
	assert.equal(await line(page, ids.RECORDING).locator('.note.bad').count(), 0);
	assert.equal(await page.locator('.list .list-head .what').innerText(), '4 events · 1 worth a look');
	// The open event was among them: its pane closes and the address lets go of it.
	await page.locator('[data-open-event]').waitFor({state: 'detached'});
	assert.equal(new URL(page.url()).searchParams.has('event'), false);
	await page.getByRole('heading', {name: 'Choose an event'}).waitFor();
	assert.equal(state.trash.length, 7);

	// Undo brings back what the job moved, as another job.
	await result.getByRole('button', {name: 'Undo'}).click();
	const back = toast(page, '7 events restored.');
	await back.waitFor();
	assert.deepEqual(jobs(state)[1], {action: 'restore', ids: jobs(state)[0].ids});
	await until(() => page.locator('[data-event]').count(), 11);
	assert.equal(state.trash.length, 0);
	assert.equal(await page.locator('.list .list-head .what').innerText(), whole, 'the list is as it was');
	assert.equal(await page.locator('.note.bad').count(), 0, 'what the delete could not do is no news after the restore');
	assert.equal(await selected(page), 4, 'the four that stayed are still selected');
	await back.getByRole('button', {name: 'Dismiss'}).click();

	// What is left cannot be deleted at all: no dialog, and the reason.
	delete state.jobFail[ids.STREET];
	delete state.jobSkip[ids.EMPTY];
	await tick(page, ids.STREET).uncheck();
	await tick(page, ids.EMPTY).uncheck();
	await act(page, 'Delete').click();
	await toast(page, 'None of the 2 selected events can be deleted: they are being recorded, or on the share, which is unavailable.').waitFor();
	assert.equal(await dialog(page).count(), 0);
	assert.equal(jobs(state).length, 2);
	// One selected event is asked about in the singular, and is a small job: no progress, one sentence.
	await bar(page).getByRole('button', {name: 'Clear selection'}).click();
	await tick(page, ids.STREET).check();
	await act(page, 'Delete').click();
	await dialog(page).getByRole('heading', {name: 'Delete 1 event?'}).waitFor();
	await dialog(page).getByText('It leaves the list now. Its video and pictures are removed from storage after 24 hours; until then you can bring it back from Recently deleted in Settings.').waitFor();
	await dialog(page).getByRole('button', {name: 'Delete 1 event', exact: true}).click();
	await toast(page, '1 event moved to Recently deleted.').waitFor();
	assert.equal(await page.locator('.toast.busy').count(), 0);
	assert.deepEqual(jobs(state)[2], {action: 'delete', ids: [ids.STREET]});
	await row(page, ids.STREET).waitFor({state: 'detached'});
	assert.equal(await bar(page).count(), 0, 'nothing is left of the selection');
	// The row's own delete is not offered for an event that cannot go.
	assert.equal(await line(page, ids.RECORDING).getByRole('button', {name: /^Delete the/}).isDisabled(), true);
	assert.equal(await line(page, ids.AWAY).getByRole('button', {name: /^Delete the/}).isDisabled(), true);
});

test('Judge again and Right run over the selection as jobs, show progress, and can be stopped', async t => {
	const {page, state} = await open(t);
	// Right: only verdicts that are there and not confirmed yet.
	await day(page, 'Sunday').getByRole('button', {name: /^Select day: Sunday/}).click();
	assert.deepEqual((await picked(page)).toSorted(), SUNDAY.toSorted());
	await act(page, 'Right').click();
	await toast(page, '1 event marked right. 1 skipped: already marked right. 1 skipped: no verdict to confirm.').waitFor();
	assert.deepEqual(state.writes.map(write => [write.method, write.path, write.body]), [['POST', 'jobs', {action: 'right', ids: [ids.AWAY]}]], 'one job for the one verdict there is to confirm');
	await line(page, ids.AWAY).getByText('you said right').waitFor();
	assert.equal(await selected(page), 3, 'the selection stays, for the next action');
	await act(page, 'Right').click();
	await toast(page, 'All 2 verdicts are already marked right.').waitFor();
	assert.equal(state.writes.length, 1);

	// Judge again over everything: nine can be judged, as one job with progress and Stop.
	state.writes.length = 0;
	await all(page).check();
	state.jobStep = 0;
	await act(page, 'Judge again').click();
	const working = toast(page, 'Judging 9 events again');
	await working.waitFor();
	assert.equal(await meter(working).getAttribute('aria-valuemax'), '9');
	assert.equal(await meter(working).getAttribute('aria-valuenow'), '0');
	assert.equal(await act(page, 'Delete').isDisabled(), true, 'one job at a time');
	assert.equal(await all(page).isDisabled(), true);
	const sent = jobs(state).at(-1);
	assert.deepEqual({...sent, ids: sent.ids.length}, {action: 'judge', ids: 9, force: true}, 'whatever the stored verdict rests on');
	assert.ok(!sent.ids.includes(ids.RECORDING) && !sent.ids.includes(ids.ANALYSING), 'not the two that have no report yet');
	// The worker does two of them, and the toast follows.
	state.jobHoldAt = 2;
	state.jobStep = 2;
	await until(() => meter(working).getAttribute('aria-valuenow'), '2');
	// Stop, while the worker has an event in hand: it ends after that one. The toast says so and offers no second Stop.
	state.jobStep = 0;
	await working.getByRole('button', {name: 'Stop'}).click();
	await toast(page, 'Judging 9 events again: stopping after the event in hand').waitFor();
	assert.equal(await page.locator('.toast').getByRole('button', {name: 'Stop'}).count(), 0);
	await until(() => state.writes.at(-1).path, `jobs/${state.jobs.at(-1).id}/stop`);
	state.jobStep = 2;
	const result = toast(page, 'events judged again.');
	await result.waitFor();
	assert.equal(await result.locator('.msg').innerText(), '2 events judged again. 2 skipped: being recorded or analysed, or on the share, which is unavailable. Stopped: 7 events were left as they are.');
	assert.ok(await result.evaluate(el => el.classList.contains('bad')), 'it did not do all that was asked: the result stays until dismissed');
	assert.equal(state.jobs.at(-1).done, 2, 'nothing was judged after Stop');
	state.jobHoldAt = null;
	assert.deepEqual(state.writes.map(write => write.path), ['jobs', `jobs/${state.jobs.at(-1).id}/stop`]);
	assert.equal(await selected(page), 11);
	assert.equal(await page.locator('.note.bad').count(), 0, 'an event the job did not reach has nothing wrong with it');
	assert.equal(await act(page, 'Delete').isDisabled(), false);

	// The model gives no verdict for one: that one is a failure with its reason, in the toast and in its row.
	state.jobStep = 3;
	await bar(page).getByRole('button', {name: 'Clear selection'}).click();
	state.noVerdict.add(ids.STREET);
	await tick(page, ids.STREET).check();
	await tick(page, ids.EMPTY).check();
	await tick(page, ids.ANALYSING).check();
	await act(page, 'Judge again').click();
	await toast(page, `1 event judged again. 1 not judged again: the model gave no verdict (${time(ids.STREET)}). 1 skipped: being recorded or analysed, or on the share, which is unavailable.`).waitFor();
	assert.deepEqual(jobs(state).at(-1), {action: 'judge', ids: [ids.STREET, ids.EMPTY], force: true});
	await line(page, ids.STREET).getByText('Not judged again: the model gave no verdict').waitFor();
	assert.equal(await line(page, ids.EMPTY).locator('.note.bad').count(), 0);
	const started = jobs(state).length;
	await tick(page, ids.STREET).uncheck();
	await tick(page, ids.EMPTY).uncheck();
	await act(page, 'Judge again').click();
	await toast(page, 'None of the selected events can be judged').waitFor();
	assert.equal(jobs(state).length, started, 'no job for nothing');
	// Verdicts are turned off in the worker: it does not take the job, and the page says why.
	await tick(page, ids.STREET).check();
	state.health = {...state.health, verdict: {...state.health.verdict, enabled: false}};
	await act(page, 'Judge again').click();
	await toast(page, 'Judging again did not start: verdicts are turned off (CAMERA_VERDICT).').waitFor();
	assert.equal(await act(page, 'Judge again').isDisabled(), false, 'the page is free again');
	assert.equal(state.trash.length, 0);
	assert.equal(deletes(state).length, 0);
});

test('x selects, Shift x a range, Ctrl A everything, Delete asks, Esc clears', async t => {
	const {page, state} = await open(t, {change: {events: history(60)}});
	const total = 11 + 60;
	await page.locator('main').focus();
	for (let i = 0; i < 3; i += 1) await page.keyboard.press('j');
	await page.keyboard.press('x');
	assert.deepEqual(await picked(page), [ids.NIGHT]);
	await page.keyboard.press('j');
	await page.keyboard.press('j');
	await page.keyboard.press('Shift+X');
	assert.deepEqual(await picked(page), [ids.NIGHT, ids.YARD_NEXT, ids.YARD_FIRST]);
	await page.keyboard.press('x');
	assert.deepEqual(await picked(page), [ids.NIGHT, ids.YARD_NEXT]);
	assert.equal(await page.locator('[data-open-event]').count(), 0);
	// On a folded run, x selects its events.
	const run = page.locator('li.run').first();
	await run.locator('.run-main').focus();
	await page.keyboard.press('x');
	assert.equal(await selected(page), 2 + Number(await run.locator('.stack b').innerText()));
	assert.equal(await run.getAttribute('data-picked'), '');
	// Ctrl A selects the list, not the page's text.
	await page.keyboard.press('Control+a');
	assert.equal(await selected(page), total);
	assert.equal(await page.evaluate(() => String(getSelection())), '');
	// In the search field the keys are text.
	await page.keyboard.press('/');
	await page.keyboard.type('xX');
	await page.keyboard.press('Delete');
	await page.keyboard.press('Control+a');
	assert.equal(await page.getByRole('searchbox', {name: 'Search events'}).inputValue(), 'xX');
	assert.equal(await dialog(page).count(), 0);
	await page.keyboard.press('Escape');
	await page.waitForURL(url => !url.searchParams.has('q'));
	await page.waitForFunction(count => document.querySelectorAll('li.row[data-picked]').length > 3 && document.querySelector('.bulkbar .count')?.textContent.startsWith(String(count)), total);

	// An open filter menu has the keys from the moment it opens: Esc with the focus still on
	// its chip closes the menu and leaves the selection, and no letter reaches the list.
	const chip = page.locator('.chip.menu[data-menu="cam"]');
	await chip.click();
	await page.getByRole('menu', {name: 'Camera'}).waitFor();
	await chip.focus();
	for (const key of ['x', 'j', 'Delete']) await page.keyboard.press(key);
	assert.equal(await dialog(page).count(), 0);
	await page.keyboard.press('Escape');
	await page.getByRole('menu').waitFor({state: 'detached'});
	assert.equal(await selected(page), total, 'the selection is as it was');
	assert.ok(await chip.evaluate(el => el === document.activeElement), 'the focus is on the chip');
	// The same with the focus nowhere in particular.
	await chip.click();
	await page.getByRole('menu', {name: 'Camera'}).waitFor();
	await page.evaluate(() => document.activeElement.blur());
	await page.keyboard.press('Escape');
	await page.getByRole('menu').waitFor({state: 'detached'});
	assert.equal(await selected(page), total);

	// Delete asks about the selection; in the dialog the keys are the dialog's.
	await page.locator('main').focus();
	await page.keyboard.press('Delete');
	await dialog(page).getByRole('heading', {name: `Delete ${total - 1} events?`}).waitFor();
	await page.keyboard.press('x');
	await page.keyboard.press('j');
	await page.keyboard.press('Escape');
	await dialog(page).waitFor({state: 'detached'});
	assert.equal(await selected(page), total);
	await page.keyboard.press('Escape');
	assert.equal(await bar(page).count(), 0);
	assert.deepEqual(state.writes, []);

	// With nothing selected, Delete moves the event the keys are on to Recently deleted, without a question,
	// and the keys go on from the next row.
	await row(page, ids.YARD_NEXT).focus();
	await page.keyboard.press('Delete');
	const moved = toast(page, 'Event moved to Recently deleted.');
	await moved.waitFor();
	assert.equal(await dialog(page).count(), 0);
	assert.deepEqual(deletes(state), [ids.YARD_NEXT]);
	assert.deepEqual(jobs(state), [], 'one event needs no job');
	await row(page, ids.YARD_NEXT).waitFor({state: 'detached'});
	await page.waitForFunction(id => document.activeElement?.dataset.event === id, ids.YARD_FIRST);
	// Ctrl Z is the toast's Undo.
	await moved.getByRole('button', {name: 'Undo'}).waitFor();
	await page.keyboard.press('Control+z');
	await toast(page, 'Event restored.').waitFor();
	await row(page, ids.YARD_NEXT).waitFor();
	assert.deepEqual(state.writes.map(write => `${write.method} ${write.path}`), [`DELETE events/${ids.YARD_NEXT}`, `POST trash/${ids.YARD_NEXT}/restore`]);
	// The sheet lists the keys.
	await page.keyboard.press('?');
	const sheet = page.getByRole('dialog', {name: 'Keyboard shortcuts'});
	for (const words of ['Select the event, or a folded run', 'Select from the last one to here', 'Select every listed event that matches', 'Clear the selection']) await sheet.getByText(words).waitFor();
	await sheet.getByText('Delete the selection, or the event the keys are on', {exact: true}).waitFor();
	await sheet.getByText('Undo the last delete, while its message offers it').waitFor();
});

test('on a phone, selecting starts with Select or a long press, and the bar floats above the list', async t => {
	const {page, state} = await open(t, {width: 390, touch: true, change: {events: history(60)}});
	const overflow = () => page.locator('main').evaluate(el => el.scrollWidth - el.clientWidth);
	// No checkboxes and no bar until selecting starts: rows keep their width.
	assert.equal(await page.locator('.list .pick').count(), 0);
	assert.equal(await page.getByRole('button', {name: /^Select /}).count(), 0);
	// A long press starts it, with that row selected, and does not open the event.
	await row(page, ids.NIGHT).dispatchEvent('pointerdown', {pointerType: 'touch', isPrimary: true});
	await page.clock.runFor(600);
	await row(page, ids.NIGHT).dispatchEvent('pointerup', {pointerType: 'touch', isPrimary: true});
	await row(page, ids.NIGHT).dispatchEvent('click');
	assert.deepEqual(await picked(page), [ids.NIGHT]);
	assert.equal(await page.locator('[data-open-event]').count(), 0);
	assert.ok(await page.locator('.list .pick').count() > 5);
	// While selecting, a tap on a row selects it.
	await row(page, ids.YARD_FIRST).tap();
	assert.deepEqual(await picked(page), [ids.NIGHT, ids.YARD_FIRST]);
	await row(page, ids.YARD_FIRST).tap();
	assert.deepEqual(await picked(page), [ids.NIGHT]);
	assert.equal(await page.locator('[data-open-event]').count(), 0);
	assert.equal(new URL(page.url()).search, '');
	// The bar is fixed above the bottom of the screen, with 44 px targets, inside the screen.
	const box = await bar(page).boundingBox();
	assert.equal(await bar(page).evaluate(el => getComputedStyle(el).position), 'fixed');
	assert.ok(box.x >= 0 && box.x + box.width <= 390 && box.y + box.height <= 844 && box.y > 700);
	for (const button of await bar(page).getByRole('button').all()) {
		const size = await button.boundingBox();
		assert.ok(size.width >= 44 && size.height >= 44, `${await button.getAttribute('aria-label') ?? await button.innerText()} is ${size.width} by ${size.height}`);
	}
	for (const target of [tick(page, ids.NIGHT), all(page), page.locator('li.run .pick input').first()]) {
		const size = await target.boundingBox();
		assert.ok(size.width >= 44 && size.height >= 44);
	}
	assert.equal(await overflow(), 0);
	// The heading still fits: what the list holds, Fold quiet, Done.
	const head = await page.locator('.list .list-head').boundingBox();
	assert.ok(head.height <= 64, 'the heading stays one line');
	assert.ok(await page.locator('.list .list-head .what').evaluate(el => el.scrollWidth <= el.clientWidth), 'and says what the list holds in full');
	await page.getByRole('button', {name: 'Fold quiet', exact: true}).waitFor();
	await day(page, 'Yesterday').getByRole('button', {name: /^Select day: Yesterday/}).tap();
	assert.equal(await selected(page), 6);
	assert.equal(await overflow(), 0);
	// Delete asks the same question, in a sheet that fits the screen.
	await act(page, 'Delete').tap();
	await dialog(page).getByRole('heading', {name: 'Delete 6 events?'}).waitFor();
	const sheet = await dialog(page).boundingBox();
	assert.ok(sheet.x >= 0 && sheet.x + sheet.width <= 390);
	for (const name of ['Cancel', 'Delete 6 events']) assert.ok((await dialog(page).getByRole('button', {name, exact: true}).boundingBox()).height >= 44);
	await dialog(page).getByRole('button', {name: 'Cancel'}).tap();
	// Done ends selecting: the selection, the checkboxes and the bar go.
	await page.getByRole('button', {name: 'Done', exact: true}).tap();
	assert.equal(await bar(page).count(), 0);
	assert.equal(await page.locator('.list .pick').count(), 0);
	// Select starts it with nothing selected; a row opens again once it is over.
	await page.getByRole('button', {name: 'Select', exact: true}).tap();
	assert.ok(await page.locator('.list .pick').count() > 5);
	assert.equal(await bar(page).count(), 0);
	await page.getByRole('button', {name: 'Done', exact: true}).tap();
	await row(page, ids.NIGHT).tap();
	await page.locator(`[data-open-event="${ids.NIGHT}"]`).waitFor();
	assert.deepEqual(state.writes, []);
});

test('with more events than are listed, the heading selects what is loaded and offers all that match', async t => {
	const {page, state} = await open(t, {width: 1440, change: {events: crowd(500)}});
	// One page is read: the heading's checkbox is for those rows, and says how many.
	const loaded = Number(/^Select all (\d+) loaded events$/.exec(await all(page).getAttribute('aria-label'))[1]);
	assert.ok(loaded >= 50 && loaded < 200, `${loaded} of 500 events are loaded`);
	const start = await page.evaluate(() => performance.now());
	await all(page).check();
	const took = Math.round(await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(performance.now()))))) - start);
	assert.equal(await selected(page), loaded);
	assert.equal(await notice(page).innerText().then(text => text.replace(/\s+/g, ' ')), `All ${loaded} loaded events are selected. Select all 500 that match`);
	await act(page, 'Delete').click();
	await dialog(page).getByRole('heading', {name: `Delete ${loaded} events?`}).waitFor();
	await dialog(page).getByRole('button', {name: 'Cancel'}).click();
	// All that match: the selection is the filters, so it holds the events that were never read.
	await notice(page).getByRole('button', {name: 'Select all 500 that match'}).click();
	assert.equal(await notice(page).innerText(), 'All 500 events that match are selected. Those not read yet are included.');
	assert.equal(await selected(page), 500);
	assert.equal(await all(page).isChecked(), true);
	// An action on them asks the worker what is in the selection, and reads no more of the list for it.
	const read = state.count('events/page');
	await act(page, 'Delete').click();
	await dialog(page).getByRole('heading', {name: 'Delete 500 events?'}).waitFor();
	assert.deepEqual(state.selections, [{filter: {}, except: []}], 'no filter: every stored event');
	await dialog(page).getByRole('button', {name: 'Cancel'}).click();
	assert.equal(await notice(page).innerText(), 'All 500 events that match are selected. Those not read yet are included.');
	assert.equal(await selected(page), 500);
	assert.equal(state.count('events/page'), read, 'the rest of the list was not read');
	assert.ok(await page.locator('[data-event]').count() < 150);
	console.log('500 events:', JSON.stringify({selectAll: took, loaded}));
	assert.ok(took < 1500, `selecting ${loaded} took ${took} ms`);
	assert.equal(state.count('events'), 0, 'never the whole list');
	assert.deepEqual(state.writes, []);
});
