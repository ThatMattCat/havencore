// Recently deleted and the worker's jobs as the Cameras pages show them:
// one event deleted without a question and brought back with Undo, a worker
// that keeps nothing, a job found again after a reload, a worker that
// restarts or will not take a job, Recently deleted in Settings, and the
// event view's Restore. Against an in-memory camera worker that keeps a
// trash and runs jobs a few events per look. Invented data only.
// Deleting several events, Stop, failures on rows and "all that match" are
// in cameras-bulk.test.js and cameras-paging.test.js.
// Rebuild before running: the pages are loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { cameraService, dashboard, ids, origin, poll, settled, until } from './cameras-harness.js';
import { crowd, events as fixtureEvents } from './fixtures-cameras.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

// 06:10 on 12 January at home: the harness deletes at that moment.
const NOW = new Date('2027-01-12T14:10:00Z');
const DELETED = 'Jan 12, 06:10', GOES = 'Jan 13, 06:10';
const newest = (a, b) => (a.id < b.id ? 1 : -1);
const history = count => [...structuredClone(fixtureEvents), ...crowd(count, Date.UTC(2027, 0, 10, 18, 0))].sort(newest);
const time = id => `${id.slice(9, 11)}:${id.slice(11, 13)}`;

async function open(t, {width = 1366, change, path = '/cameras', prepare, list = true} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'Asia/Tokyo'});
	await page.clock.setFixedTime(NOW);
	const state = await cameraService(page, change);
	prepare?.(state);
	await page.goto(origin + path);
	if (list) {
		await page.locator('.list .list-head .what').waitFor();
		await settled(page);
	}
	return {page, state};
}

const row = (page, id) => page.locator(`[data-event="${id}"]`);
const line = (page, id) => page.locator('li.row', {has: row(page, id)});
const tick = (page, id) => line(page, id).locator('.pick input');
const bar = page => page.getByRole('region', {name: 'Actions for the selected events'});
const act = (page, name) => bar(page).getByRole('button', {name, exact: true});
const day = (page, name) => page.locator('.day', {has: page.getByRole('heading', {name, exact: true})});
const head = page => page.locator('.list .list-head .what').innerText();
const toast = (page, text) => page.locator('.toast', {hasText: text});
const dialog = page => page.getByRole('dialog');
const meter = item => item.getByRole('progressbar');
const view = (page, id) => page.locator(`[data-open-event="${id}"]`);
const writes = state => state.writes.map(write => `${write.method} ${write.path}`);
const binned = state => state.trash.map(item => item.event.id);
const remove = (page, id, camera = 'Front porch') => line(page, id).getByRole('button', {name: `Delete the ${time(id)} ${camera} event`});

test('one event is deleted from its row without a question; Undo brings it back; a refusal says why', async t => {
	const {page, state} = await open(t);
	const whole = await head(page);
	await line(page, ids.STREET).hover();
	await remove(page, ids.STREET).click();
	const moved = toast(page, 'Event moved to Recently deleted.');
	await moved.waitFor();
	assert.equal(await dialog(page).count(), 0, 'nothing is asked: the event can be brought back');
	await row(page, ids.STREET).waitFor({state: 'detached'});
	assert.deepEqual(writes(state), [`DELETE events/${ids.STREET}`]);
	assert.deepEqual(binned(state), [ids.STREET]);
	assert.equal(await head(page), whole.replace('11 events', '10 events'));
	// Undo is in the toast.
	await moved.getByRole('button', {name: 'Undo'}).click();
	await toast(page, 'Event restored.').waitFor();
	await row(page, ids.STREET).waitFor();
	assert.deepEqual(writes(state), [`DELETE events/${ids.STREET}`, `POST trash/${ids.STREET}/restore`]);
	assert.equal(await head(page), whole);
	assert.deepEqual(binned(state), []);
	assert.deepEqual(state.started, [], 'one event needs no job');

	// The worker refuses: the event stays, and the toast and the row say why in the worker's words.
	state.refuse[`DELETE events/${ids.STREET}`] = {status: 409, detail: 'This event is being re-tagged or judged. Try again shortly.'};
	await line(page, ids.STREET).hover();
	await remove(page, ids.STREET).click();
	await toast(page, 'Not deleted: This event is being re-tagged or judged. Try again shortly.').waitFor();
	await line(page, ids.STREET).getByText('Not deleted: this event is being re-tagged or judged').waitFor();
	assert.equal(await page.locator('.toast').getByRole('button', {name: 'Undo'}).count(), 0);
	// It was deleted somewhere else meanwhile: that is as good, and there is nothing to undo here.
	delete state.refuse[`DELETE events/${ids.STREET}`];
	state.bin(ids.STREET);
	await line(page, ids.STREET).hover();
	await remove(page, ids.STREET).click();
	await toast(page, 'This event was already deleted.').waitFor();
	await row(page, ids.STREET).waitFor({state: 'detached'});
	assert.equal(await page.locator('.note.bad').count(), 0);

	// An Undo that comes too late says so: the event was removed for good meanwhile.
	await line(page, ids.EMPTY).hover();
	await remove(page, ids.EMPTY).click();
	const late = toast(page, 'Event moved to Recently deleted.');
	await late.waitFor();
	state.trash = [];
	await late.getByRole('button', {name: 'Undo'}).click();
	await toast(page, 'Not restored: the event is no longer in Recently deleted.').waitFor();
	assert.equal(await row(page, ids.EMPTY).count(), 0);
});

test('a worker that keeps nothing: every delete asks, says it is permanent, and offers no Undo', async t => {
	// Its hours are 0, or it is a worker from before Recently deleted.
	for (const hours of [0, null]) {
		const {page, state} = await open(t, {change: {trashHours: hours}});
		// One event, from its row: it asks.
		await line(page, ids.STREET).hover();
		await remove(page, ids.STREET).click();
		const sheet = dialog(page);
		await sheet.getByRole('heading', {name: 'Delete 1 event?'}).waitFor();
		const words = await sheet.innerText();
		assert.match(words, /Its video, pictures and report are removed from storage\./);
		assert.match(words, /This is permanent\. A deleted event cannot be restored\./);
		assert.doesNotMatch(words, /Recently deleted|bring/i);
		await sheet.getByRole('button', {name: 'Cancel'}).click();
		assert.deepEqual(state.writes, []);
		// And from the keyboard.
		await row(page, ids.STREET).focus();
		await page.keyboard.press('Delete');
		await sheet.getByRole('heading', {name: 'Delete 1 event?'}).waitFor();
		await sheet.getByRole('button', {name: 'Delete 1 event', exact: true}).click();
		const gone = toast(page, '1 event deleted.');
		await gone.waitFor();
		await row(page, ids.STREET).waitFor({state: 'detached'});
		assert.deepEqual(state.started, [{action: 'delete', ids: [ids.STREET]}]);
		// Several.
		for (const id of [ids.ARRIVAL, ids.YARD_FIRST, ids.YARD_NEXT]) await tick(page, id).check();
		await act(page, 'Delete').click();
		await sheet.getByRole('heading', {name: 'Delete 3 events?'}).waitFor();
		const several = await sheet.innerText();
		assert.match(several, /Their video, pictures and reports are removed from storage\./);
		assert.match(several, /This is permanent\. A deleted event cannot be restored\./);
		assert.doesNotMatch(several, /Recently deleted|24 hours/);
		await sheet.getByRole('button', {name: 'Delete 3 events', exact: true}).click();
		await toast(page, '3 events deleted.').waitFor();
		await until(() => page.locator('[data-event]').count(), 7);
		// No Undo anywhere, and Ctrl Z has nothing to answer.
		assert.equal(await page.locator('.toast').getByRole('button', {name: 'Undo'}).count(), 0);
		await page.locator('main').focus();
		await page.keyboard.press('Control+z');
		await page.waitForTimeout(150);
		assert.deepEqual(writes(state), ['POST jobs', 'POST jobs'], 'two deletes, and nothing after them');
		assert.deepEqual(binned(state), []);
		assert.equal(state.events.length, 7);
		await page.close();
	}
});

test('a job that was running before a reload is found again, with its progress, Stop, its result and Undo', async t => {
	const {page, state} = await open(t, {change: {events: history(60), jobStep: 0}});
	await day(page, 'Sunday').getByRole('button', {name: /^Select day: Sunday/}).click();
	const count = Number.parseInt(await bar(page).locator('.count').innerText(), 10);
	assert.ok(count > 20, `${count} events on Sunday`);
	await act(page, 'Delete').click();
	await dialog(page).getByRole('button', {name: `Delete ${count} events`, exact: true}).click();
	const working = toast(page, `Deleting ${count} events`);
	await working.waitFor();
	// The worker's state names the job too: the page that started it shows it once.
	await poll(page);
	await poll(page);
	assert.equal(await page.locator('.toast').count(), 1);

	// The page is loaded again while the job runs. The worker says a job is running: here it is.
	await page.reload();
	await page.locator('.list .list-head .what').waitFor();
	await working.waitFor();
	assert.equal(await meter(working).getAttribute('aria-valuemax'), String(count));
	await working.getByRole('button', {name: 'Stop'}).waitFor();
	assert.equal(await page.locator('.toast').count(), 1);
	// It goes on in the worker, and the toast follows it.
	state.jobHoldAt = 5;
	state.jobStep = 5;
	await until(() => meter(working).getAttribute('aria-valuenow'), '5');
	// One action at a time, while a job is followed.
	await tick(page, ids.NIGHT).check();
	assert.equal(await act(page, 'Delete').isDisabled(), true);
	state.jobHoldAt = null;
	state.jobStep = 40;
	const result = toast(page, `${count} events moved to Recently deleted.`);
	await result.waitFor({timeout: 15000});
	assert.equal(binned(state).length, count);
	await until(() => act(page, 'Delete').isDisabled(), false);
	await until(() => day(page, 'Sunday').count(), 0, 'the list was read again when the job ended');
	// Undo: the page no longer knows which events these were, the worker's job does.
	await result.getByRole('button', {name: 'Undo'}).click();
	await toast(page, `${count} events restored.`).waitFor({timeout: 15000});
	assert.deepEqual(state.started, [{action: 'delete', ids: state.started[0].ids}, {action: 'restore', job: state.jobs[0].id}]);
	assert.deepEqual(binned(state), []);
	await until(() => day(page, 'Sunday').count(), 1);
	assert.equal(await page.locator('.toast.busy').count(), 0);
});

test('a job the worker will not take, and a worker that restarts in the middle of one', async t => {
	const {page, state} = await open(t, {change: {jobLimit: 0}});
	// Too many jobs wait: the worker says so, and the page with it.
	await day(page, 'Yesterday').getByRole('button', {name: /^Select day: Yesterday/}).click();
	const picked = await bar(page).locator('.count').innerText();
	await act(page, 'Right').click();
	await toast(page, 'Marking right did not start: too many jobs are waiting. Try again when one has finished.').waitFor();
	assert.equal(await act(page, 'Right').isDisabled(), false, 'the page is free to try again');
	assert.equal(await bar(page).locator('.count').innerText(), picked, 'with its selection');
	await page.locator('.toast').getByRole('button', {name: 'Dismiss'}).click();
	state.jobLimit = 4;

	// A delete of ten: every event but the one that is being recorded. After four, the worker restarts: it has forgotten the job.
	await page.locator('.list .list-head .pick input').check();
	await act(page, 'Delete').click();
	state.jobHoldAt = 4;
	state.jobStep = 4;
	await dialog(page).getByRole('button', {name: 'Delete 10 events', exact: true}).click();
	const working = toast(page, 'Deleting 10 events');
	await until(() => meter(working).getAttribute('aria-valuenow'), '4');
	state.forget();
	const result = toast(page, 'The camera worker restarted before the job ended.');
	await result.waitFor();
	assert.equal(await result.locator('.msg').innerText(),
		'At least 4 events moved to Recently deleted. 1 skipped: being recorded. The camera worker restarted before the job ended. Up to 6 events were left as they are.');
	assert.ok(await result.evaluate(el => el.classList.contains('bad')));
	await working.waitFor({state: 'detached'});
	// What it did stays done, and the list shows it.
	assert.equal(binned(state).length, 4);
	await until(() => page.locator('[data-event]').count(), 7);
	// The page still holds the ids it sent, so Undo works without the job.
	await result.getByRole('button', {name: 'Undo'}).click();
	await toast(page, '4 events restored.').waitFor();
	assert.deepEqual(state.started.at(-1), {action: 'restore', ids: state.started.at(-2).ids});
	await until(() => page.locator('[data-event]').count(), 11);
	assert.deepEqual(binned(state), []);
});

test('Recently deleted in Settings: what waits there, restore one, remove one for good, all of them, and a share that is away', async t => {
	const events = structuredClone(fixtureEvents);
	// Two of them were never moved to the share.
	for (const event of events) if ([ids.STREET, ids.ARRIVAL].includes(event.id)) event.stored = 'local';
	const {page, state} = await open(t, {path: '/cameras/settings#storage', list: false, change: {events}});
	const storage = page.getByRole('region', {name: 'Storage'});
	const bin = storage.locator('#recently-deleted');
	const rows = bin.getByRole('list', {name: 'Recently deleted events'}).getByRole('listitem');
	const words = () => bin.locator('.what').first().innerText().then(text => text.replace(/\s+/g, ' ').trim());
	// Nothing was deleted yet.
	await bin.getByText('Recently deleted', {exact: true}).waitFor();
	assert.equal(await words(), 'Recently deleted Nothing is waiting here. A deleted event is kept for 24 hours, then removed for good.');
	assert.equal(await bin.getByRole('button').count(), 0);

	// One small event: its size is too little to give in GB.
	state.bin(ids.EMPTY);
	await poll(page);
	await bin.getByRole('button', {name: 'Show 1 event'}).waitFor();
	assert.equal(await words(), `Recently deleted 1 event, under 1 MB. It still counts toward the storage above until it is removed; the next goes ${GOES}. A deleted event is kept for 24 hours, then removed for good.`);
	// Three more, the last deleted first.
	for (const id of [ids.STREET, ids.ARRIVAL, ids.NIGHT]) state.bin(id);
	await poll(page);
	const show = bin.getByRole('button', {name: 'Show 4 events'});
	await show.waitFor();
	// Three clips of 24 MB. The worker gives each store's size to a thousandth of a GiB, so the sum is "about".
	assert.equal(await words(), `Recently deleted 4 events, about 73 MB. They still count toward the storage above until they are removed; the next goes ${GOES}. A deleted event is kept for 24 hours, then removed for good.`);
	assert.equal(await show.getAttribute('aria-expanded'), 'false');
	await show.click();
	await until(() => rows.count(), 4);
	assert.deepEqual(await rows.locator('strong').allInnerTexts(), [
		`Jan 12, ${time(ids.NIGHT)} · Front porch`, `Jan 11, ${time(ids.ARRIVAL)} · Front porch`, `Jan 11, ${time(ids.STREET)} · Front porch`, `Jan 11, ${time(ids.EMPTY)} · Front porch`
	]);
	const street = rows.filter({hasText: `Jan 11, ${time(ids.STREET)}`});
	await street.getByText('Only vehicles passing on the street.').waitFor();
	await street.getByText(`Deleted ${DELETED}. Removed for good ${GOES}. About 24 MB.`).waitFor();
	await rows.filter({hasText: `Jan 11, ${time(ids.EMPTY)}`}).getByText(`Deleted ${DELETED}. Removed for good ${GOES}.`, {exact: true}).waitFor();
	assert.equal(await bin.getByRole('button', {name: 'Hide'}).getAttribute('aria-expanded'), 'true');

	// Restore one: it is back in the list of events.
	await street.getByRole('button', {name: `Restore the ${time(ids.STREET)} Front porch event of Jan 11`}).click();
	await toast(page, `The ${time(ids.STREET)} Front porch event of Jan 11 is back in the list.`).waitFor();
	await until(() => rows.count(), 3);
	assert.ok(state.events.some(event => event.id === ids.STREET));
	assert.deepEqual(writes(state), [`POST trash/${ids.STREET}/restore`]);
	await bin.getByRole('button', {name: 'Hide'}).waitFor();

	// Delete now asks, because this one cannot be undone.
	const arrival = rows.filter({hasText: `Jan 11, ${time(ids.ARRIVAL)}`});
	await arrival.getByRole('button', {name: `Delete the ${time(ids.ARRIVAL)} Front porch event of Jan 11 now`}).click();
	const sheet = dialog(page);
	await sheet.getByRole('heading', {name: `Remove the ${time(ids.ARRIVAL)} Front porch event of Jan 11 for good?`}).waitFor();
	const asked = await sheet.innerText();
	assert.match(asked, /Its video, pictures and report are removed from storage now\./);
	assert.match(asked, /This is permanent\. It cannot be undone\./);
	assert.equal(await page.evaluate(() => document.activeElement?.textContent), 'Cancel');
	await sheet.getByRole('button', {name: 'Cancel'}).click();
	assert.equal(binned(state).length, 3);
	await arrival.getByRole('button', {name: /^Delete the .* now$/}).click();
	await sheet.getByRole('button', {name: 'Remove for good', exact: true}).click();
	await toast(page, `The ${time(ids.ARRIVAL)} Front porch event of Jan 11 was removed for good.`).waitFor();
	await until(() => rows.count(), 2);
	assert.deepEqual(binned(state).toSorted(), [ids.EMPTY, ids.NIGHT].toSorted());
	assert.ok(!state.events.some(event => event.id === ids.ARRIVAL), 'it is in neither place');
	assert.equal(await toast(page, 'removed for good').getByRole('button', {name: 'Undo'}).count(), 0);

	// The share is away. Both that are left are on it: nothing can be done with them until it returns.
	state.health = {...state.health, archive: {...state.health.archive, available: false, mounted: false}};
	await poll(page);
	await bin.getByText('They are on the share, which is unavailable: they can be brought back or removed when the share returns.').waitFor();
	for (const item of await rows.all()) {
		await item.getByText('It is on the share, which is unavailable.').waitFor();
		assert.equal(await item.getByRole('button', {name: /^Restore/}).isDisabled(), true);
		assert.equal(await item.getByRole('button', {name: /^Delete .* now$/}).isDisabled(), true);
	}
	assert.equal(await bin.getByRole('button', {name: 'Restore all'}).isDisabled(), true);
	assert.equal(await bin.getByRole('button', {name: 'Delete all now'}).isDisabled(), true);
	// One on this computer joins them: that one can be brought back, and "all" does what it can.
	state.bin(ids.STREET);
	await poll(page);
	await until(() => rows.count(), 3);
	await bin.getByText('2 of them are on the share, which is unavailable: they can be brought back or removed when the share returns.').waitFor();
	const local = rows.filter({hasText: `Jan 11, ${time(ids.STREET)}`});
	assert.equal(await local.getByRole('button', {name: /^Restore/}).isDisabled(), false);
	assert.equal(await local.getByText('It is on the share, which is unavailable.').count(), 0);
	await bin.getByRole('button', {name: 'Restore all'}).click();
	await toast(page, '1 event restored. 2 skipped: on the share, which is unavailable.').waitFor();
	assert.deepEqual(state.started.at(-1), {action: 'restore', all: true});
	await until(() => rows.count(), 2);

	// The share is back: all of them, as one job.
	state.health = {...state.health, archive: {...state.health.archive, available: true, mounted: true}};
	await poll(page);
	await until(() => bin.getByRole('button', {name: 'Restore all'}).isDisabled(), false);
	await bin.getByRole('button', {name: 'Restore all'}).click();
	await toast(page, '2 events restored.').waitFor();
	await until(() => words(), 'Recently deleted Nothing is waiting here. A deleted event is kept for 24 hours, then removed for good.');
	assert.equal(await bin.getByRole('button').count(), 0, 'nothing to show, nothing to press');
	assert.equal(state.events.length, 10);

	// Delete all now: one question, then a job with its progress.
	for (const event of [...state.events]) state.bin(event.id); // all but the one that is being recorded
	await poll(page);
	await bin.getByRole('button', {name: 'Show 9 events'}).click();
	await until(() => rows.count(), 9);
	state.jobStep = 0;
	await bin.getByRole('button', {name: 'Delete all now'}).click();
	await sheet.getByRole('heading', {name: 'Remove 9 deleted events for good?'}).waitFor();
	await sheet.getByText('Their video, pictures and reports are removed from storage now.').waitFor();
	await sheet.getByText('This is permanent. It cannot be undone.').waitFor();
	await sheet.getByRole('button', {name: 'Remove 9 events for good', exact: true}).click();
	const working = toast(page, 'Removing 9 deleted events for good');
	await working.waitFor();
	assert.equal(await meter(working).getAttribute('aria-valuemax'), '9');
	assert.equal(await bin.getByRole('button', {name: 'Restore all'}).isDisabled(), true, 'one thing at a time');
	state.jobStep = 5;
	const result = toast(page, '9 events removed for good.');
	await result.waitFor();
	assert.equal(await result.getByRole('button', {name: 'Undo'}).count(), 0);
	assert.deepEqual(state.started.at(-1), {action: 'purge', all: true});
	assert.deepEqual(binned(state), []);
	await until(() => bin.getByRole('button').count(), 0);

	// A worker that keeps nothing says so here.
	state.trashHours = 0;
	await poll(page);
	await bin.getByText("Off: a deleted event is removed at once and cannot be brought back. The worker's CAMERA_TRASH_HOURS is 0.").waitFor();
	// A worker from before Recently deleted has no such row.
	state.trashHours = null;
	await poll(page);
	await bin.waitFor({state: 'detached'});
	await storage.getByText('Local buffer', {exact: true}).waitFor();
});

test('Recently deleted fits a phone, and a long one is shown a part at a time', async t => {
	const {page, state} = await open(t, {width: 390, path: '/cameras/settings#storage', list: false, change: {events: history(80)}, prepare: state => {
		for (const event of [...state.events]) state.bin(event.id);
	}});
	const bin = page.locator('#recently-deleted');
	const rows = bin.getByRole('list', {name: 'Recently deleted events'}).getByRole('listitem');
	const total = binned(state).length;
	assert.equal(total, 90, 'all but the one that is being recorded');
	await bin.getByRole('button', {name: 'Show 90 events'}).click();
	await until(() => rows.count(), 50);
	await bin.getByText('50 of 90 shown, the last deleted first. Restore all and Delete all now act on every one.').waitFor();
	await bin.getByRole('button', {name: 'Show 40 more'}).click();
	await until(() => rows.count(), 90);
	assert.equal(await bin.getByRole('button', {name: /^Show \d+ more$/}).count(), 0);
	assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0, 'nothing runs off the screen');
	assert.equal(await page.locator('main').evaluate(el => el.scrollWidth - el.clientWidth), 0);
	for (const name of ['Restore all', 'Delete all now', 'Hide']) {
		const box = await bin.getByRole('button', {name, exact: true}).boundingBox();
		assert.ok(box.x >= 0 && box.x + box.width <= 390, `${name} is on the screen`);
	}
	const first = await rows.first().getByRole('button', {name: /^Restore/}).boundingBox();
	assert.ok(first.x >= 0 && first.x + first.width <= 390);
});

test('an open event that was deleted says until when it can be brought back, and Restore opens it again', async t => {
	const {page, state} = await open(t, {path: `/cameras?event=${ids.STREET}`});
	const event = view(page, ids.STREET);
	await event.getByText('Only vehicles passing on the street.').waitFor();
	// It is deleted somewhere else while it is open: the next action finds out.
	state.bin(ids.STREET);
	await event.getByRole('button', {name: 'Right', exact: true}).click();
	await toast(page, 'Could not save: No such event').waitFor();
	await event.getByRole('heading', {name: 'This event was deleted'}).waitFor();
	await event.getByText(`It was deleted ${DELETED} and can be brought back until ${GOES}. After that its video and pictures are removed from storage.`).waitFor();
	assert.equal(await event.locator('video').count(), 0);
	assert.equal(await event.getByRole('button', {name: 'Delete'}).count(), 0);
	await event.getByRole('button', {name: 'Open the next event'}).waitFor();
	// Its share is away: it cannot be brought back just now, and the view says why.
	state.health = {...state.health, archive: {...state.health.archive, available: false}};
	await poll(page);
	await event.getByText('It is on the share, which is unavailable. It can be brought back when the share returns.').waitFor();
	assert.equal(await event.getByRole('button', {name: 'Restore'}).isDisabled(), true);
	state.health = {...state.health, archive: {...state.health.archive, available: true}};
	await poll(page);
	await until(() => event.getByRole('button', {name: 'Restore'}).isDisabled(), false);
	// Restore: it is an event again, open as before, and back in the list.
	await event.getByRole('button', {name: 'Restore'}).click();
	await toast(page, 'Event restored.').waitFor();
	await event.getByText('Only vehicles passing on the street.').waitFor();
	await event.locator('video').waitFor();
	await row(page, ids.STREET).waitFor();
	assert.deepEqual(writes(state).slice(-1), [`POST trash/${ids.STREET}/restore`]);
	assert.ok(page.url().includes(`event=${ids.STREET}`));
	assert.deepEqual(binned(state), []);

	// A link to a deleted event says the same.
	state.bin(ids.NIGHT);
	await page.goto(`${origin}/cameras?event=${ids.NIGHT}`);
	const night = view(page, ids.NIGHT);
	await night.getByRole('heading', {name: 'This event was deleted'}).waitFor();
	// It is removed for good before Restore is pressed: the view says how things stand now.
	state.trash = [];
	await night.getByRole('button', {name: 'Restore'}).click();
	await toast(page, 'Not restored: the event is no longer in Recently deleted.').waitFor();
	await night.getByText('This event no longer exists', {exact: true}).waitFor();
	await night.getByText('It was deleted, or removed to make room for newer ones.').waitFor();
	assert.equal(await night.getByRole('button', {name: 'Restore'}).count(), 0);

	// An event that was never in Recently deleted, and a worker that keeps nothing: the text as before.
	await page.goto(`${origin}/cameras?event=20270101-010101-porch`);
	const never = view(page, '20270101-010101-porch');
	await never.getByText('This event no longer exists', {exact: true}).waitFor();
	assert.equal(await never.getByRole('button', {name: 'Restore'}).count(), 0);
	await never.getByRole('button', {name: /^(Back to the events|Open the next event)$/}).waitFor();
});
