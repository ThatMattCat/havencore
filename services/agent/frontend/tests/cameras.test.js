// The Cameras pages against an in-memory camera worker. Invented data only.
// Rebuild before running: the pages are loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { cameraService, dashboard, ids, origin, until } from './cameras-harness.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

const button = (page, name) => page.getByRole('button', {name, exact: true});
const row = (page, id) => page.locator(`[data-event="${id}"]`);
const rows = page => page.locator('[data-event]');
// The page reads again at once when its tab comes back to the front.
async function poll(page) {
	const answered = page.waitForResponse(response => /camera-events\/events\/(changes|page)\?/.test(response.url()));
	await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
	await answered;
}
const posts = (state, path) => state.writes.filter(write => write.path === path);
// One choice in the Who, Where or Camera menu.
async function choose(page, menu, option) {
	await page.locator(`.chip.menu[data-menu="${menu}"]`).click();
	await page.getByRole('menuitemcheckbox', {name: option}).click();
	await page.keyboard.press('Escape');
}

// Where things are. A browser far from the home's time zone, so that a page
// which uses the browser's clock shows it.
const PATHS = {events: '/cameras', live: '/cameras/live', zones: '/cameras/zones', settings: '/cameras/settings'};
async function open(t, view = 'events', {width, change, query = ''} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'Asia/Tokyo'});
	const state = await cameraService(page, change);
	await page.goto(origin + PATHS[view] + query);
	return {page, state};
}
// The four views are links of one navigation; going between them loads no new page.
const view = (page, name) => page.getByRole('navigation', {name: 'Camera views'}).getByRole('link', {name, exact: true});
const current = (page, name) => page.locator('nav[aria-label="Camera views"] a[aria-current="page"]').getByText(name, {exact: true}).waitFor();
const toast = (page, text) => page.locator('.toast').getByText(text);
// The confirmation is a dialog of the page, not the browser's.
const confirm = (page, name) => button(page.getByRole('dialog'), name).click();

async function show(page, id) {
	await row(page, id).click();
	await page.locator(`[data-open-event="${id}"]`).waitFor();
}

const painted = page => page.locator('.stage canvas').evaluate(canvas =>
	canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data.some((value, i) => i % 4 === 3 && value > 0));

test('the list opens an event with its clip, overlays, subjects and verdict', async t => {
	const {page} = await open(t);
	await row(page, ids.NIGHT).waitFor();
	await until(() => rows(page).count(), 11);
	await page.getByText('11 events', {exact: true}).waitFor();
	// The home's clock, though this browser is seventeen hours ahead of it.
	await row(page, ids.NIGHT).getByText('03:21', {exact: true}).waitFor();
	await row(page, ids.NIGHT).getByText('Front porch').waitFor();
	await page.getByRole('status').getByText('2 cameras watching').waitFor();
	await page.getByRole('link', {name: 'Front porch is recording'}).waitFor();
	await show(page, ids.ARRIVAL);
	const event = page.locator(`[data-open-event="${ids.ARRIVAL}"]`);
	await event.getByText('Resident A came home by car.').waitFor();
	await event.getByText('No concern', {exact: true}).waitFor();
	await event.getByText('Seen in 3 parts, joined into one person. Weakest link: fair.').waitFor();
	// One button per join plays its gap; one "Who is this?" per subject, not per saved face.
	assert.equal(await event.getByRole('button', {name: /^Play the gap at /}).count(), 2);
	assert.equal(await button(event, 'Who is this?').count(), 1);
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
	// The layers are pressed buttons, all on to begin with.
	for (const name of ['Boxes', 'Paths', 'Zones']) {
		assert.equal(await button(event, name).getAttribute('aria-pressed'), 'true', name + ' is on');
		await button(event, name).click();
	}
	await page.waitForTimeout(100);
	assert.equal(await painted(page), false, 'overlay cleared when every layer is off');
	await button(event, 'Zones').click();
	await page.waitForTimeout(100);
	assert.ok(await painted(page), 'zones drawn');
	// A join's button takes the clip to just before its gap and plays through it.
	await button(event, 'Play the gap at 0:02').click();
	await page.waitForFunction(() => { const el = document.querySelector('video'); return el.currentTime >= 0.5 && el.currentTime < 1.6; });
});

test('a delete the worker refuses says why and leaves the event open', async t => {
	const {page, state} = await open(t);
	await show(page, ids.STREET);
	const event = page.locator(`[data-open-event="${ids.STREET}"]`);
	// The event goes to Recently deleted, so nothing is asked. The worker's refusal is said as it is.
	state.refuse['DELETE events/' + ids.STREET] = {status: 409, detail: 'This event is being moved to the share. Try again shortly.'};
	await button(event, 'Delete').click();
	await toast(page, 'Not deleted: This event is being moved to the share. Try again shortly.').waitFor();
	assert.equal(await page.getByRole('dialog').count(), 0);
	// Its row in the list says so too.
	await page.locator('li.row', {has: row(page, ids.STREET)}).getByText('Not deleted: this event is being moved to the share').waitFor();
	state.refuse['DELETE events/' + ids.STREET] = {status: 503, detail: 'The recordings share is unavailable.'};
	await button(event, 'Delete').click();
	await toast(page, 'Not deleted: The recordings share is unavailable.').waitFor();
	await event.getByText('Only vehicles passing on the street.').waitFor();
	assert.equal(await row(page, ids.STREET).count(), 1);
	assert.ok(page.url().includes('event=' + ids.STREET), 'the refused event stays in the address');
	delete state.refuse['DELETE events/' + ids.STREET];
	await button(event, 'Delete').click();
	await event.waitFor({state: 'detached'});
	await row(page, ids.STREET).waitFor({state: 'detached'});
	await toast(page, 'Event moved to Recently deleted.').waitFor();
	assert.equal(posts(state, 'events/' + ids.STREET).length, 3);
	assert.equal(new URL(page.url()).search, '');
	assert.deepEqual(state.trash.map(item => item.event.id), [ids.STREET]);
});

test('an event on an unavailable share, or one that is gone, says so instead of opening to nothing', async t => {
	const {page, state} = await open(t, 'events', {change: {away: new Set([ids.AWAY])}});
	await row(page, ids.AWAY).getByText(/share, which is unavailable/).waitFor();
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
	await toast(page, /The event at 17:44:00 no longer exists/).waitFor();
	await page.locator(`[data-open-event="${ids.YARD_FIRST}"]`).getByText('Resident A was in the back yard.').waitFor();
	assert.ok(page.url().includes('event=' + ids.YARD_FIRST));

	// A row that was deleted elsewhere since the list was read.
	state.events = state.events.filter(event => event.id !== ids.CONCERN);
	await row(page, ids.CONCERN).click();
	await page.locator(`[data-open-event="${ids.CONCERN}"]`).getByText(/no longer exists/).waitFor();
});

test('a refresh keeps a note that is being typed', async t => {
	const {page, state} = await open(t);
	// The note field is there once the verdict has an answer: this event has one.
	await show(page, ids.CONCERN);
	const field = page.getByLabel('Note on this verdict');
	await field.fill('half a thou');
	// The event is analysed again in the background: its state changes twice.
	state.events.find(event => event.id === ids.CONCERN).state = 'recorded';
	await poll(page);
	await page.locator(`[data-open-event="${ids.CONCERN}"]`).getByText('Being analysed.').waitFor();
	state.events.find(event => event.id === ids.CONCERN).state = 'analysed';
	await poll(page);
	await page.locator(`[data-open-event="${ids.CONCERN}"]`).getByRole('heading', {name: /walked through the back yard at 23:14/}).waitFor();
	assert.equal(await field.inputValue(), 'half a thou');

	await view(page, 'Settings').click();
	const notes = page.getByLabel('For every camera');
	await notes.fill('Deliveries come before noon');
	// The list is not read again: the worker is asked what changed in it.
	const before = state.count('events/changes');
	await poll(page);
	assert.ok(state.count('events/changes') > before);
	assert.equal(state.count('events'), 0);
	assert.equal(await notes.inputValue(), 'Deliveries come before noon');
	assert.deepEqual(state.writes, []);
});

test('the verdict takes an answer with a note, and can be asked for again', async t => {
	const {page, state} = await open(t);
	await show(page, ids.NIGHT);
	const event = page.locator(`[data-open-event="${ids.NIGHT}"]`);
	await event.getByText('Notable', {exact: true}).waitFor();
	// What the verdict rests on is behind "Why?".
	await button(event, 'Why?').click();
	await event.getByText('A person in a courier jacket puts a parcel down at the door and leaves.').waitFor();
	await event.getByText('Concern. An unknown person was at the door in the dark.').waitFor();
	// The answer is saved at once; the note with Enter or Save.
	await button(event, 'Wrong').click();
	await event.getByText(/^Saved at /).waitFor();
	assert.deepEqual(posts(state, `events/${ids.NIGHT}/feedback`)[0].body, {right: false, note: ''});
	await page.getByLabel('Note on this verdict').fill('The usual courier');
	await page.getByLabel('Note on this verdict').press('Enter');
	await toast(page, 'Note saved.').waitFor();
	assert.deepEqual(posts(state, `events/${ids.NIGHT}/feedback`).at(-1).body, {right: false, note: 'The usual courier'});
	assert.equal(await button(event, 'Wrong').getAttribute('aria-pressed'), 'true');
	await row(page, ids.NIGHT).getByText(/you said wrong/).waitFor();
	await button(event, 'Judge again').click();
	await toast(page, 'Judged again.').waitFor();
	assert.equal(posts(state, `events/${ids.NIGHT}/verdict`)[0].query, '?force=true');
});

test('a saved face is added to a person, and stale zones can be applied again', async t => {
	const {page, state} = await open(t);
	await show(page, ids.NIGHT);
	await button(page, 'Who is this?').click();
	await page.getByRole('combobox', {name: 'Who is this?'}).selectOption({label: 'Resident B'});
	await button(page, 'Add to gallery').click();
	await toast(page, /Added this face to Resident B's gallery/).waitFor();
	assert.deepEqual(state.writes.map(write => write.method + ' ' + write.path + write.query),
		[`POST events/${ids.NIGHT}/faces/p1-a/enrol?person=person-b`]);

	await show(page, ids.STREET);
	await page.getByText(/zones changed after this event was tagged \(revision 2, now 3\)/).waitFor();
	await button(page, 'Apply the current zones').click();
	await toast(page, 'The current zones were applied.').waitFor();
	assert.equal(posts(state, `events/${ids.STREET}/retag`).length, 1);
	await button(page, 'More actions').click();
	await page.getByRole('menuitem', {name: 'Analyse the video again'}).click();
	await toast(page, /The video will be analysed again/).waitFor();
	assert.equal(posts(state, `events/${ids.STREET}/analyse`).length, 1);
});

test('a failed recording or camera removal is reported', async t => {
	const {page, state} = await open(t, 'live', {query: '?cam=yard'});
	state.refuse['POST record'] = {status: 503, detail: 'The camera is not connected'};
	await button(page, 'Record 15 s now').click();
	await toast(page, 'Not recording: The camera is not connected').waitFor();
	assert.equal(posts(state, 'record')[0].query, '?seconds=15&camera=yard');
	delete state.refuse['POST record'];
	await button(page, 'Record 15 s now').click();
	await toast(page, /Recording 15 s on Back yard/).waitFor();

	await view(page, 'Settings').click();
	const watched = page.getByRole('list', {name: 'Watched cameras'}).getByRole('listitem');
	state.refuse['DELETE cameras/yard'] = {status: 409, detail: 'The camera is recording'};
	await button(watched.filter({hasText: 'Back yard'}), 'Remove').click();
	await page.getByRole('dialog').getByText('Stop watching Back yard?').waitFor();
	await confirm(page, 'Remove camera');
	await toast(page, 'Back yard was not removed: The camera is recording').waitFor();
	assert.equal(await watched.count(), 2);
	delete state.refuse['DELETE cameras/yard'];
	await button(page, 'Add a camera').click();
	const offered = page.getByRole('list', {name: 'Cameras in Home Assistant'}).getByRole('listitem');
	assert.equal(await button(offered.filter({hasText: 'Shed'}), 'Add').count(), 0, 'a camera without sensors cannot be added');
	await button(offered.filter({hasText: 'Side gate'}), 'Add').click();
	await toast(page, /Added Side gate/).waitFor();
	assert.equal(posts(state, 'cameras')[0].query, '?device=dev-side');
});

test('household notes are saved with their revision and stored events judged again', async t => {
	const {page, state} = await open(t, 'settings');
	await page.getByLabel('Only for Back yard').fill('The dog is out here a lot.');
	await button(page, 'Save notes').click();
	await toast(page, /^Saved\./).waitFor();
	assert.deepEqual(posts(state, 'notes')[0].body, {revision: 2, global: state.notes.global, cameras: {porch: '', yard: 'The dog is out here a lot.'}});
	await page.getByText('Revision 3').waitFor();
	// Judging runs in the worker: one toast follows it, on every view, to its result.
	await page.getByText('Last run: 9 of 9 in 4.2 s').waitFor();
	await button(page, 'Judge stored events again').click();
	await toast(page, `Judging stored events again: 0 of ${state.events.length}`).waitFor();
	assert.equal(posts(state, 'verdict').length, 1);
	assert.ok(await button(page, 'Judge stored events again').isDisabled(), 'one run at a time');
	const job = state.health.verdict.job;
	state.health = {...state.health, verdict: {...state.health.verdict, job: {...job, done: 4, seconds: 1.9}}};
	await view(page, 'Live').click();
	await poll(page);
	await toast(page, `Judging stored events again: 4 of ${job.total}`).waitFor();
	assert.equal(await page.locator('.toast [role=progressbar]').getAttribute('aria-valuenow'), '4');
	state.health = {...state.health, verdict: {...state.health.verdict, job: {...job, running: false, done: job.total, seconds: 4.4, finished_at: new Date().toISOString()}}};
	await poll(page);
	await toast(page, `Judged ${job.total} of ${job.total} stored events in 4.4 s.`).waitFor();
	assert.equal(await page.locator('.toast.busy').count(), 0);
	assert.equal(posts(state, 'verdict').length, 1);
});

test('before the first answer and without the worker the page does not claim there are no events', async t => {
	const {page, state} = await open(t, 'events', {change: {down: true}});
	await page.getByText('The camera worker is not answering.').waitFor();
	assert.equal(await page.getByText(/No events yet/).count(), 0);
	assert.equal(await page.getByText(/0 cameras/).count(), 0);
	for (const name of ['Live', 'Zones', 'Settings']) {
		await view(page, name).click();
		await page.getByText('The camera worker is not answering.').waitFor();
		assert.equal(await page.getByText(/No camera|0 watched|No network share/).count(), 0, name + ' claims nothing it has not read');
	}
	await view(page, 'Events').click();
	state.down = false;
	await button(page, 'Try now').click();
	await row(page, ids.NIGHT).waitFor();
	await page.getByText('The camera worker is not answering.').waitFor({state: 'detached'});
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
	for (const where of ['live', 'zones']) {
		const {page} = await open(t, where, {width: 390});
		const control = button(page, where === 'live' ? 'Record 15 s now' : 'Add area').first();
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
	await page.getByText('No zones on Back yard yet').waitFor();
	// The front camera's answer is slow, and the owner goes back to the yard meanwhile.
	const release = state.hold('GET cameras/porch/zones');
	await button(page, 'Front porch').click();
	await button(page, 'Back yard').click();
	await page.getByText('No zones on Back yard yet').waitFor();
	release();
	await page.waitForTimeout(300);
	assert.equal(await button(page, 'Back yard').getAttribute('aria-pressed'), 'true');
	assert.equal(await page.getByLabel('Area name').count(), 0, 'the late answer for the other camera is dropped');
	await page.getByText('No zones on Back yard yet').waitFor();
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
	await toast(page, /Saved as revision 4\./).waitFor();
	const [write] = posts(state, 'cameras/porch/zones');
	assert.equal(write.body.revision, 3);
	assert.equal(write.body.areas[0].name, 'Road');
	// The offer to apply the shapes to stored events is the page's dialog, its result a toast.
	await confirm(page, 'Apply to 7 events');
	await toast(page, /The zones were applied to 1 stored event in 0.2 s: 1 changed/).waitFor();
});

test('the open event and the filters are in the address: reload, Back and a pasted link all work', async t => {
	const {page} = await open(t);
	await row(page, ids.NIGHT).waitFor();
	await choose(page, 'cam', 'Back yard');
	await button(page, 'Fold quiet').click();
	await page.waitForURL(url => url.search === '?cam=yard&fold=0');
	await show(page, ids.YARD_FIRST);
	await page.waitForURL(url => url.searchParams.get('event') === ids.YARD_FIRST);
	assert.equal(await row(page, ids.YARD_FIRST).getAttribute('aria-current'), 'true');
	// A linked event is one more step, and Back returns through both.
	await button(page, 'the event at 17:44:00').click();
	await page.locator(`[data-open-event="${ids.YARD_NEXT}"]`).getByText(/Probably Resident A, carried over from 17:42\./).first().waitFor();
	await page.reload();
	await page.locator(`[data-open-event="${ids.YARD_NEXT}"]`).getByText(/Probably Resident A/).first().waitFor();
	assert.match(await page.locator('.chip.menu[data-menu="cam"]').innerText(), /^Camera\s*Back yard$/);
	assert.equal(await button(page, 'Fold quiet').getAttribute('aria-pressed'), 'false');
	assert.equal(await rows(page).count(), 5);
	await page.goBack();
	await page.locator(`[data-open-event="${ids.YARD_FIRST}"]`).getByText('Resident A was in the back yard.').waitFor();
	await page.goBack();
	await page.locator('[data-open-event]').waitFor({state: 'detached'});
	assert.equal(new URL(page.url()).search, '?cam=yard&fold=0');
	await page.goForward();
	await page.locator(`[data-open-event="${ids.YARD_FIRST}"]`).waitFor();
	// Close puts the focus back on the event's row.
	await button(page, 'Close').click();
	await page.locator('[data-open-event]').waitFor({state: 'detached'});
	assert.equal(await page.evaluate(() => document.activeElement?.dataset.event), ids.YARD_FIRST);

	// A link from elsewhere, with a filter that would hide the event it opens.
	await page.goto(`${origin}/cameras?event=${ids.EMPTY}&level=concern`);
	await page.locator(`[data-open-event="${ids.EMPTY}"]`).getByText(/found nothing moving, so the video was not kept/).waitFor();
	assert.equal(await page.getByRole('button', {name: /^Concern/}).getAttribute('aria-pressed'), 'true');
	assert.deepEqual(await rows(page).evaluateAll(list => list.map(el => el.dataset.event)), [ids.EMPTY, ids.CONCERN], 'the open event stays in the list');
	// An address this page cannot read is ignored, not shown as an error.
	await page.goto(`${origin}/cameras?event=../../x&level=loud&cam=`);
	await row(page, ids.NIGHT).waitFor();
	assert.equal(await page.locator('[data-open-event]').count(), 0);
	assert.equal(await rows(page).count(), 11);
});

test('Events, Live, Zones and Settings are pages of their own with one header', async t => {
	const {page, state} = await open(t, 'live', {query: '?cam=yard'});
	await current(page, 'Live');
	assert.equal(await page.locator('nav[aria-label="Camera views"] [aria-current]').count(), 1);
	// The address names one camera: it is shown alone, enlarged.
	const camera = name => page.getByRole('region', {name, exact: true});
	const picture = page.getByRole('img', {name: 'Latest picture from Back yard'});
	await picture.waitFor();
	assert.equal(await camera('Front porch').count(), 0);
	assert.ok(state.asked.includes('live.jpg?camera=yard'), 'the picture is asked for at one address');
	await page.getByText('Events close after 15 s of quiet.').waitFor();
	await page.getByRole('link', {name: 'All cameras'}).click();
	await page.waitForURL(url => url.pathname === '/cameras/live' && !url.search);
	await camera('Front porch').getByText('Recording', {exact: true}).waitFor();
	await camera('Back yard').getByText('Watching', {exact: true}).waitFor();
	await page.getByRole('link', {name: 'Enlarge Front porch'}).click();
	await page.waitForURL(url => url.search === '?cam=porch');
	assert.equal(await page.getByRole('link', {name: /all cameras/i}).count(), 1, 'one way back');
	await page.getByText(/1 of 2 line and area rules on/).waitFor();
	await page.reload();
	await page.getByRole('img', {name: 'Latest picture from Front porch'}).waitFor();
	assert.equal(await camera('Back yard').count(), 0);
	// Pictures can be paused: the one on screen stays, and no more are asked for.
	await button(page, 'Pause pictures').click();
	await camera('Front porch').getByText('Paused').waitFor();
	await page.waitForTimeout(300);
	const asked = state.pictures.length;
	await page.waitForTimeout(1300);
	assert.equal(state.pictures.length, asked);
	assert.equal(await page.getByRole('img', {name: /Latest picture/}).count(), 1);

	// The recording camera's line in the header goes to its live picture.
	await view(page, 'Events').click();
	await row(page, ids.NIGHT).waitFor();
	assert.equal(new URL(page.url()).pathname, '/cameras');
	await page.getByRole('link', {name: 'Front porch is recording'}).click();
	await page.waitForURL(url => url.pathname === '/cameras/live' && url.search === '?cam=porch');

	await view(page, 'Zones').click();
	await page.getByLabel('Area name').first().waitFor();
	await button(page, 'Back yard').click();
	await page.waitForURL(url => url.search === '?cam=yard');
	await page.getByText('No zones on Back yard yet').waitFor();
	await page.reload();
	await page.getByText('No zones on Back yard yet').waitFor();
	assert.equal(await button(page, 'Back yard').getAttribute('aria-pressed'), 'true');
	// The pictures to draw on are named by the home's clock.
	assert.ok((await page.getByLabel('Picture to draw on').locator('option').allTextContents()).some(text => text.startsWith('Jan 11, 5:44:00 PM')));

	await view(page, 'Settings').click();
	await current(page, 'Settings');
	for (const name of ['Watched cameras', 'Household notes', 'Storage', 'Stills and locations']) await page.getByRole('heading', {name, exact: true}).waitFor();
	const watched = page.getByRole('list', {name: 'Watched cameras'}).getByRole('listitem');
	await watched.filter({hasText: 'Front porch'}).getByText('Recording', {exact: true}).waitFor();
	await watched.filter({hasText: 'Back yard'}).getByText('Watching', {exact: true}).waitFor();
	// Stream sizes and memory are behind "Details".
	assert.equal(await watched.locator('dl').count(), 0);
	const details = button(watched.filter({hasText: 'Back yard'}), 'Details');
	await details.click();
	assert.equal(await details.getAttribute('aria-expanded'), 'true');
	const fact = term => watched.filter({hasText: 'Back yard'}).locator('dl div').filter({hasText: term}).locator('dd').textContent();
	assert.equal(await fact('Live picture'), '640×180');
	assert.equal(await fact('Recording'), '3840×1080');
	assert.equal(await fact('Held in memory'), '58.2 s (61.3 MiB)');
	assert.equal(await fact('Reconnects'), '0');
	const storage = page.getByRole('region', {name: 'Storage'});
	await storage.getByText('Share connected').waitFor();
	await storage.getByText('9 events · 0.9 GB of 400 GB').waitFor();
	// Every camera Home Assistant knows is read when it is asked for.
	assert.equal(await page.getByRole('region', {name: 'Home Assistant cameras'}).count(), 0);
	await button(page, 'Manage cameras').click();
	await page.getByRole('region', {name: 'Home Assistant cameras'}).waitFor();
	// That the list is open is in the address: a reload keeps it open.
	assert.equal(new URL(page.url()).hash, '#stills');
	await page.reload();
	await page.getByRole('region', {name: 'Home Assistant cameras'}).waitFor();
	await button(page, 'Hide the cameras').click();
	await page.getByRole('region', {name: 'Home Assistant cameras'}).waitFor({state: 'detached'});
	assert.equal(new URL(page.url()).hash, '');
	state.health = {...state.health, archive: {...state.health.archive, available: false, waiting: 2}};
	await poll(page);
	await storage.getByText('Share unavailable').waitFor();
	await storage.getByText(/New events stay on this computer until it is back/).waitFor();
	await page.getByRole('link', {name: 'Share unavailable'}).waitFor();
	assert.deepEqual(state.writes, []);
});

test('the event view and the view links can be used from the keyboard and fit a phone', async t => {
	// A worker that keeps no deleted events: Delete asks first, in a dialog that must fit the phone and give the focus back.
	const {page} = await open(t, 'events', {width: 390, change: {trashHours: 0}});
	await row(page, ids.NIGHT).waitFor();
	for (const name of ['Events', 'Live', 'Zones', 'Settings']) {
		const box = await view(page, name).boundingBox();
		assert.ok(box.height >= 44, name + ' is a 44 px target');
	}
	await row(page, ids.ARRIVAL).focus();
	await page.keyboard.press('Enter');
	const event = page.locator(`[data-open-event="${ids.ARRIVAL}"]`);
	await event.waitFor();
	// The opened event takes the focus and is brought into sight.
	await page.waitForFunction(() => document.activeElement?.tagName === 'H2');
	assert.ok((await event.boundingBox()).y < 400, 'the event is in sight');
	for (const name of ['Delete', 'Events', 'Previous event', 'Next event', 'More actions', 'Play', 'Play the gap at 0:01', 'Who is this?', 'Right', 'Wrong', 'Why?']) {
		const box = await button(event, name).first().boundingBox();
		assert.ok(box.height >= 44, name + ' is a 44 px target');
	}
	// Judging and analysing again moved into the menu, with rows as tall.
	await button(event, 'More actions').click();
	for (const name of ['Judge again', 'Analyse the video again', 'Delete this event…']) { // with "…": this worker keeps nothing, so it asks
		const box = await page.getByRole('menuitem', {name, exact: true}).boundingBox();
		assert.ok(box.height >= 44, name + ' is a 44 px row');
	}
	await page.keyboard.press('Escape');
	await page.getByRole('menu').waitFor({state: 'detached'});
	assert.equal(await page.evaluate(() => document.activeElement?.getAttribute('aria-label')), 'More actions');
	assert.equal(await page.evaluate(() => document.querySelector('main').scrollWidth > document.querySelector('main').clientWidth), false);
	await button(event, 'Delete').focus();
	await page.keyboard.press('Enter');
	await page.getByRole('dialog').getByText('Resident A').waitFor();
	await page.keyboard.press('Escape');
	await page.waitForFunction(() => document.activeElement?.textContent?.trim() === 'Delete');
	// The note field comes with an answer: on an event that has one it is a 44 px target too.
	await page.goto(`${origin}/cameras?event=${ids.CONCERN}`);
	assert.ok((await page.getByLabel('Note on this verdict').boundingBox()).height >= 44);
	assert.equal(await page.evaluate(() => document.querySelector('main').scrollWidth > document.querySelector('main').clientWidth), false);
});
