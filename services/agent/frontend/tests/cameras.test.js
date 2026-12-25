// The Cameras pages against an in-memory camera worker. Invented data only.
// Rebuild before running: the pages are loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { cameraService, dashboard, ids, origin } from './cameras-harness.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

const button = (page, name) => page.getByRole('button', {name, exact: true});
const row = (page, id) => page.locator(`[data-event="${id}"]`);
const rows = page => page.locator('[data-event]');
// The page reads again at once when its tab comes back to the front.
async function poll(page) {
	const answered = page.waitForResponse(response => response.url().includes('/camera-events/events?'));
	await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
	await answered;
}
const posts = (state, path) => state.writes.filter(write => write.path === path);

// Where things are. A browser far from the home's time zone, so that a page
// which uses the browser's clock shows it.
async function open(t, view = 'events', {width, change} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'Asia/Tokyo'});
	const state = await cameraService(page, change);
	await page.goto(origin + '/cameras');
	if (view === 'zones') await button(page, 'Zones').click();
	if (view === 'notes') await button(page, 'Household notes').click();
	return {page, state};
}

async function show(page, id) {
	await row(page, id).click();
	await page.locator(`[data-open-event="${id}"]`).waitFor();
}

const painted = page => page.locator('.stage canvas').evaluate(canvas =>
	canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data.some((value, i) => i % 4 === 3 && value > 0));

test('the list opens an event with its clip, overlays, subjects and verdict', async t => {
	const {page} = await open(t);
	await row(page, ids.NIGHT).waitFor();
	assert.equal(await rows(page).count(), 10);
	await page.getByText('1 of 11 hidden').waitFor();
	await show(page, ids.ARRIVAL);
	const event = page.locator(`[data-open-event="${ids.ARRIVAL}"]`);
	await event.getByText('Resident A came home by car.').waitFor();
	await event.getByText('No concern', {exact: true}).waitFor();
	await event.getByText(/in 3 joined pieces/).waitFor();
	assert.equal(await button(event, 'Gap').count(), 2);
	assert.equal(await button(event, 'Who is this?').count(), 2);
	await event.getByText('On the driveway until 0:02, at the door (Porch) from 0:03.').waitFor();
	// The clip plays, and the boxes, paths and zones are drawn over it.
	const video = event.locator('video');
	await video.evaluate(el => new Promise(done => (el.readyState >= 2 ? done() : el.addEventListener('loadeddata', done, {once: true}))));
	await video.evaluate(async el => { el.muted = true; await el.play(); });
	await page.waitForFunction(() => document.querySelector('video').currentTime > 0.3);
	await video.evaluate(el => { el.pause(); el.currentTime = 3.2; });
	await page.waitForFunction(() => !document.querySelector('video').seeking);
	await page.waitForTimeout(100);
	assert.ok(await painted(page), 'overlay drawn');
	for (const label of [/boxes/, /Paths/, 'Zones']) await event.getByLabel(label).first().uncheck();
	await page.waitForTimeout(100);
	assert.equal(await painted(page), false, 'overlay cleared when every layer is off');
	await event.getByLabel('Zones').check();
	await page.waitForTimeout(100);
	assert.ok(await painted(page), 'zones drawn');
	await button(event, 'Jump').last().click();
	assert.equal(await video.evaluate(el => el.currentTime), 1);
});

test('camera, verdict and nothing-moving filters narrow the list', async t => {
	const {page} = await open(t);
	await row(page, ids.NIGHT).waitFor();
	await page.getByLabel('Camera', {exact: true}).selectOption({label: 'Back yard'});
	assert.equal(await rows(page).count(), 5);
	await page.getByLabel('Verdict', {exact: true}).selectOption({label: 'Concern'});
	assert.deepEqual(await rows(page).evaluateAll(list => list.map(el => el.dataset.event)), [ids.CONCERN]);
	await page.getByLabel('Camera', {exact: true}).selectOption({label: 'All cameras'});
	await page.getByLabel('Verdict', {exact: true}).selectOption({label: 'No verdict'});
	assert.deepEqual(await rows(page).evaluateAll(list => list.map(el => el.dataset.event)), [ids.RECORDING, ids.ANALYSING, ids.NO_VERDICT]);
	await page.getByLabel('Verdict', {exact: true}).selectOption({label: 'Any verdict'});
	await page.getByLabel('Hide events with nothing moving').uncheck();
	assert.equal(await rows(page).count(), 11);
	await page.getByText('1 of 11 have nothing moving').waitFor();
});

test('a delete the worker refuses says why and leaves the event open', async t => {
	const {page, state} = await open(t);
	page.on('dialog', dialog => dialog.accept());
	await show(page, ids.STREET);
	const event = page.locator(`[data-open-event="${ids.STREET}"]`);
	state.refuse['DELETE events/' + ids.STREET] = {status: 409, detail: 'The event is being moved to the share'};
	await button(event, 'Delete').click();
	await page.getByRole('status').getByText('Not deleted: The event is being moved to the share').waitFor();
	state.refuse['DELETE events/' + ids.STREET] = {status: 503, detail: 'The share is unavailable'};
	await button(event, 'Delete').click();
	await page.getByRole('status').getByText('Not deleted: The share is unavailable').waitFor();
	await event.getByText('Only vehicles passing on the street.').waitFor();
	assert.equal(await row(page, ids.STREET).count(), 1);
	delete state.refuse['DELETE events/' + ids.STREET];
	await button(event, 'Delete').click();
	await event.waitFor({state: 'detached'});
	await row(page, ids.STREET).waitFor({state: 'detached'});
	assert.equal(posts(state, 'events/' + ids.STREET).length, 3);
});

test('an event on an unavailable share, or one that is gone, says so instead of opening to nothing', async t => {
	const {page, state} = await open(t, 'events', {change: {away: new Set([ids.AWAY])}});
	await row(page, ids.AWAY).getByText(/share unavailable/).waitFor();
	await row(page, ids.AWAY).click();
	const gone = page.locator(`[data-open-event="${ids.AWAY}"]`);
	await gone.getByText(/stored on the share, which is unavailable/).waitFor();
	assert.equal(await gone.locator('video').count(), 0);
	await button(gone, 'Close').click();
	await gone.waitFor({state: 'detached'});

	// A link to an event that was deleted keeps the open event and says why.
	await show(page, ids.YARD_FIRST);
	state.events = state.events.filter(event => event.id !== ids.YARD_NEXT);
	await button(page, 'the event at 17:44:00').click();
	await page.getByRole('status').getByText(/The event at 17:44:00 no longer exists/).waitFor();
	await page.locator(`[data-open-event="${ids.YARD_FIRST}"]`).getByText('Resident A was in the back yard.').waitFor();

	// A row that was deleted elsewhere since the list was read.
	state.events = state.events.filter(event => event.id !== ids.CONCERN);
	await row(page, ids.CONCERN).click();
	await page.locator(`[data-open-event="${ids.CONCERN}"]`).getByText(/no longer exists/).waitFor();
});

test('a refresh keeps a note that is being typed', async t => {
	const {page, state} = await open(t);
	await show(page, ids.NIGHT);
	const field = page.getByLabel('Note on this verdict');
	await field.fill('half a thou');
	// The event is analysed again in the background: its state changes twice.
	state.events.find(event => event.id === ids.NIGHT).state = 'recorded';
	await poll(page);
	await page.locator(`[data-open-event="${ids.NIGHT}"]`).getByText('Analysing Clear').waitFor();
	state.events.find(event => event.id === ids.NIGHT).state = 'analysed';
	await poll(page);
	await page.locator(`[data-open-event="${ids.NIGHT}"]`).getByText('Clear analysed').waitFor();
	assert.equal(await field.inputValue(), 'half a thou');

	await button(page, 'Household notes').click();
	const notes = page.getByLabel('For every camera');
	await notes.fill('Deliveries come before noon');
	const before = state.count('events');
	await poll(page);
	assert.ok(state.count('events') > before);
	assert.equal(await notes.inputValue(), 'Deliveries come before noon');
	assert.deepEqual(state.writes, []);
});

test('the verdict takes an answer with a note, and can be asked for again', async t => {
	const {page, state} = await open(t);
	await show(page, ids.NIGHT);
	const event = page.locator(`[data-open-event="${ids.NIGHT}"]`);
	await event.getByText('Notable', {exact: true}).waitFor();
	await event.getByText(/In the pictures: A person in a courier jacket/).waitFor();
	await event.getByText(/From the facts alone it was concern/).waitFor();
	await page.getByLabel('Note on this verdict').fill('The usual courier');
	await button(event, 'No').click();
	await event.getByText(/^Saved /).waitFor();
	assert.deepEqual(posts(state, `events/${ids.NIGHT}/feedback`)[0].body, {right: false, note: 'The usual courier'});
	assert.equal(await button(event, 'No').getAttribute('aria-pressed'), 'true');
	await row(page, ids.NIGHT).getByText(/you said wrong/).waitFor();
	await button(event, 'Judge again').click();
	await page.getByRole('status').getByText('Judged again.').waitFor();
	assert.equal(posts(state, `events/${ids.NIGHT}/verdict`)[0].query, '?force=true');
});

test('a saved face is added to a person, and stale zones can be applied again', async t => {
	const {page, state} = await open(t);
	await show(page, ids.NIGHT);
	await button(page, 'Who is this?').click();
	await page.getByRole('combobox', {name: 'Who is this?'}).selectOption({label: 'Resident B'});
	await button(page, 'Add to gallery').click();
	await page.getByRole('status').getByText(/Added this face to Resident B's gallery/).waitFor();
	assert.deepEqual(state.writes.map(write => write.method + ' ' + write.path + write.query),
		[`POST events/${ids.NIGHT}/faces/p1-a/enrol?person=person-b`]);

	await show(page, ids.STREET);
	await page.getByText(/zones changed after this event was tagged \(revision 2, now 3\)/).waitFor();
	await button(page, 'Re-tag this event').click();
	await page.getByRole('status').getByText('Tagged with the current shapes.').waitFor();
	assert.equal(posts(state, `events/${ids.STREET}/retag`).length, 1);
	await button(page, 'Re-analyse').click();
	await page.getByRole('status').getByText(/Re-analysis queued/).waitFor();
});

test('a failed recording or camera removal is reported', async t => {
	const {page, state} = await open(t);
	page.on('dialog', dialog => dialog.accept());
	await row(page, ids.NIGHT).waitFor();
	state.refuse['POST record'] = {status: 503, detail: 'The camera is not connected'};
	await button(page, 'Record 15 s now').click();
	await page.getByRole('status').getByText('Not recording: The camera is not connected').waitFor();
	await button(page, 'Add or remove a camera').click();
	state.refuse['DELETE cameras/yard'] = {status: 409, detail: 'The camera is recording'};
	await button(page.getByRole('listitem').filter({hasText: 'Back yard'}), 'Remove').click();
	await page.getByRole('status').getByText('Back yard was not removed: The camera is recording').waitFor();
	delete state.refuse['DELETE cameras/yard'];
	await button(page.getByRole('listitem').filter({hasText: 'Side gate'}), 'Add').click();
	await page.getByRole('status').getByText(/Added Side gate/).waitFor();
});

test('household notes are saved with their revision and stored events judged again', async t => {
	const {page, state} = await open(t, 'notes');
	await page.getByLabel('Only for Back yard').fill('The dog is out here a lot.');
	await button(page, 'Save notes').click();
	await page.getByRole('status').getByText(/^Saved\./).waitFor();
	assert.deepEqual(posts(state, 'notes')[0].body, {revision: 2, global: state.notes.global, cameras: {porch: '', yard: 'The dog is out here a lot.'}});
	await page.getByText('Revision 3').waitFor();
	await button(page, 'Judge stored events again').click();
	await page.getByRole('status').getByText('Judging stored events in the background.').waitFor();
	assert.equal(posts(state, 'verdict').length, 1);
});

test('before the first answer and without the worker the page does not claim there are no events', async t => {
	const {page, state} = await open(t, 'events', {change: {down: true}});
	await page.getByText('Camera worker unavailable.').waitFor();
	assert.equal(await page.getByText(/No events yet/).count(), 0);
	assert.equal(await page.getByText('0 watched').count(), 0);
	state.down = false;
	await poll(page);
	await row(page, ids.NIGHT).waitFor();
	await page.getByText('Camera worker unavailable.').waitFor({state: 'detached'});
	state.events = [];
	await poll(page);
	await page.getByText(/No events yet/).waitFor();
});

test('a hidden tab stops asking the worker and catches up when it is shown again', async t => {
	const {page, state} = await open(t);
	await row(page, ids.NIGHT).waitFor();
	await page.evaluate(() => {
		Object.defineProperty(document, 'hidden', {configurable: true, get: () => window.__hidden ?? false});
		Object.defineProperty(document, 'visibilityState', {configurable: true, get: () => (window.__hidden ? 'hidden' : 'visible')});
		window.__hidden = true;
		document.dispatchEvent(new Event('visibilitychange'));
	});
	await page.waitForTimeout(300);
	const quiet = state.reads.length;
	await page.waitForTimeout(4600);
	assert.equal(state.reads.length, quiet, 'no request while hidden');
	await page.evaluate(() => { window.__hidden = false; });
	await poll(page);
	assert.ok(state.reads.length > quiet);
});

test('small buttons look like buttons', async t => {
	for (const view of ['events', 'zones']) {
		const {page} = await open(t, view, {width: 390});
		const control = button(page, view === 'events' ? 'Record 15 s now' : 'Add area');
		await control.waitFor();
		const style = await control.evaluate(el => {
			const {borderTopWidth, borderTopStyle, backgroundColor, height} = getComputedStyle(el);
			return {borderTopWidth, borderTopStyle, backgroundColor, height: parseFloat(height)};
		});
		assert.equal(style.borderTopStyle, 'solid');
		assert.ok(parseFloat(style.borderTopWidth) >= 1);
		assert.notEqual(style.backgroundColor, 'rgba(0, 0, 0, 0)');
		assert.ok(style.height >= 36, 'tall enough to press on a phone');
	}
});

test('two quick camera choices in Zones never show one camera\'s shapes under another', async t => {
	const {page, state} = await open(t, 'zones');
	await page.getByLabel('Area name').first().waitFor();
	assert.equal(await page.getByLabel('Area name').count(), 4);
	await button(page, 'Back yard').click();
	await page.getByText(/No shapes on this camera yet/).waitFor();
	// The front camera's answer is slow, and the owner goes back to the yard meanwhile.
	const release = state.hold('GET cameras/porch/zones');
	await button(page, 'Front porch').click();
	await button(page, 'Back yard').click();
	await page.getByText(/No shapes on this camera yet/).waitFor();
	release();
	await page.waitForTimeout(300);
	assert.equal(await button(page, 'Back yard').getAttribute('aria-pressed'), 'true');
	assert.equal(await page.getByLabel('Area name').count(), 0, 'the late answer for the other camera is dropped');
	await page.getByText(/No shapes on this camera yet/).waitFor();
	assert.deepEqual(state.writes, []);
});

test('the Zones editor loads a camera\'s shapes and writes them only on Save', async t => {
	const {page, state} = await open(t, 'zones');
	const name = page.getByLabel('Area name').first();
	await name.waitFor();
	assert.equal(await name.inputValue(), 'Street');
	assert.equal(await page.getByLabel('Line name').inputValue(), 'Property line');
	assert.ok(await button(page, 'Save').isDisabled());
	await name.fill('Road');
	await page.getByText('Unsaved changes').waitFor();
	assert.deepEqual(state.writes, []);
	await button(page, 'Save').click();
	await page.getByRole('status').getByText(/Saved \(revision 4\)/).waitFor();
	const [write] = posts(state, 'cameras/porch/zones');
	assert.equal(write.body.revision, 3);
	assert.equal(write.body.areas[0].name, 'Road');
	await button(page, 'Re-tag 7 events').click();
	await page.getByText(/Re-tagged in 0.2 s: 1 changed/).waitFor();
});
