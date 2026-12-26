// The event view against an in-memory camera worker: its header and "Why?",
// the owner's answer, the visit chain, every state, the subject cards,
// "Who is this?", and the panoramic player with its overlays, keys, full
// screen and phone layout. Invented data only (fixtures-event-view.js).
// Rebuild before running: the pages are loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { cameraService, dashboard, origin } from './cameras-harness.js';
import { events, ids, service } from './fixtures-event-view.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

const button = (scope, name) => scope.getByRole('button', {name, exact: true});
const toast = (page, text) => page.locator('.toast').getByText(text);
const view = (page, id) => page.locator(`[data-open-event="${id}"]`);
const player = page => page.locator('[data-player]');
const writes = (state, path) => state.writes.filter(write => write.path === path);
const track = (id, name) => events.find(event => event.id === id).analysis.tracks.find(item => item.id === name).points;
const frames = page => page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
const VIOLET = [153, 125, 255], MINT = [87, 220, 176];

// One event, opened by its address. A browser far from the home's time zone.
async function open(t, id, {width = 1366, height = 900, change = {}, prepare, options = {}, script} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'Asia/Tokyo', viewport: {width, height}, ...options});
	if (script) await page.addInitScript(script);
	const state = await cameraService(page, {...service(), ...change});
	prepare?.(state);
	await page.goto(`${origin}/cameras?event=${id}`);
	await view(page, id).waitFor();
	return {page, state, event: view(page, id)};
}

// The clip is loaded and the first overlay is drawn.
async function ready(page) {
	// A clip that never loads fails the test here; it does not leave it waiting for good.
	await page.locator('[data-player] video').evaluate(el => new Promise((done, fail) => {
		if (el.readyState >= 2) return done();
		el.addEventListener('loadeddata', done, {once: true});
		setTimeout(() => fail(new Error('the clip did not load')), 4000);
	}));
	await page.waitForFunction(() => !document.querySelector('[data-player] video').seeking && document.querySelector('[data-player] .stage canvas').width > 0);
	await frames(page);
}

async function seek(page, seconds) {
	await page.locator('[data-player] video').evaluate((el, to) => { el.pause(); el.currentTime = to; }, seconds);
	await page.waitForFunction(to => { const el = document.querySelector('[data-player] video'); return !el.seeking && Math.abs(el.currentTime - to) < 0.05; }, seconds);
	await frames(page);
}

const now = page => page.locator('[data-player] video').evaluate(el => el.currentTime);
const painted = page => page.locator('[data-player] .stage canvas').evaluate(canvas =>
	canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data.some((value, i) => i % 4 === 3 && value > 0));
const pressed = async (scope, name) => (await button(scope, name).getAttribute('aria-pressed')) === 'true';
const rect = locator => locator.evaluate(el => { const r = el.getBoundingClientRect(); return {left: r.left, top: r.top, width: r.width, height: r.height, right: r.right, bottom: r.bottom}; });

/**
 * Is the subject's box drawn where the subject is in the video? Where it
 * must be is worked out here from the fixture's track and the rectangle of
 * the <video> element itself, not from the player's own numbers. The canvas
 * is then read at the middle of each edge of that box, and just outside it.
 */
async function aligned(page, points, rgb) {
	const found = await page.evaluate(({points, rgb}) => {
		const root = document.querySelector('[data-player]');
		const video = root.querySelector('video'), canvas = root.querySelector('.stage canvas');
		const t = video.currentTime * 1000;
		let a = null, b = null;
		for (const point of points) { if (point.t <= t) a = point; else { b = point; break; } }
		const box = a && b ? a.box.map((v, i) => v + (b.box[i] - v) * ((t - a.t) / (b.t - a.t))) : (a ?? b).box;
		const v = video.getBoundingClientRect(), c = canvas.getBoundingClientRect(), k = canvas.width / c.width;
		const [left, top, right, bottom] = [v.left + box[0] * v.width, v.top + box[1] * v.height, v.left + box[2] * v.width, v.top + box[3] * v.height];
		const ctx = canvas.getContext('2d');
		const hit = ([x, y]) => {
			const data = ctx.getImageData(Math.round((x - c.left) * k) - 2, Math.round((y - c.top) * k) - 2, 5, 5).data;
			for (let i = 0; i < data.length; i += 4) if (data[i + 3] > 180 && rgb.every((value, n) => Math.abs(data[i + n] - value) < 45)) return true;
			return false;
		};
		const seen = ([x, y]) => x > c.left + 4 && x < c.right - 4 && y > c.top + 4 && y < c.bottom - 4;
		const middle = (top + bottom) / 2;
		const edges = [[left, middle], [right, middle], [(left + right) / 2, bottom], [left + (right - left) * 0.8, top]].filter(seen);
		// The name is written above the box, or under it when its top is out of the viewport.
		const beside = [[left - 10, middle], [right + 10, middle], ...(top > c.top + 26 ? [[(left + right) / 2, bottom + 10]] : [])].filter(seen);
		return {
			edges: edges.length, on: edges.filter(hit).length, off: beside.filter(hit).length, t,
			inCanvas: v.left <= c.left + 1 && v.right >= c.right - 1 || v.width <= c.width + 1,
			centre: [(left + right) / 2 - c.left, c.width]
		};
	}, {points, rgb});
	return found;
}

async function mustAlign(page, points, rgb, where) {
	const found = await aligned(page, points, rgb);
	assert.ok(found.edges >= 2, `${where}: the subject is in the viewport (${found.edges} edges at ${found.t} ms)`);
	assert.equal(found.on, found.edges, `${where}: every edge of the box is drawn on the subject (at ${found.t} ms)`);
	assert.equal(found.off, 0, `${where}: nothing of the box is drawn beside the subject`);
	return found;
}

test('the header says what happened, when and who decided, and Why? opens the facts', async t => {
	const {page, event} = await open(t, ids.NIGHT);
	const heading = event.getByRole('heading', {level: 2});
	await event.getByText('Judged by the chat model at 03:25 · the pictures lowered it from Concern').waitFor();
	assert.equal(await heading.textContent(), 'A delivery was left at the door at 03:21 in the dark by a person who was not recognised.');
	await event.locator('.headline').getByText('Notable', {exact: true}).waitFor();
	const subline = await event.locator('.subline').innerText();
	// The home's clock, though this browser is seventeen hours ahead of it.
	assert.match(subline.replace(/\s+/g, ' '), /^Front porch Tue 12 Jan( 2027)? 03:21:10 44 s opened by the person sensor$/);
	await event.getByText('Judged by the chat model at 03:25 · the pictures lowered it from Concern').waitFor();

	// The facts are closed until asked for.
	const why = button(event, 'Why?');
	assert.equal(await why.getAttribute('aria-expanded'), 'false');
	assert.equal(await event.getByText('In the pictures').count(), 0);
	await why.click();
	assert.equal(await why.getAttribute('aria-expanded'), 'true');
	const facts = event.locator('#verdict-why');
	const rows = await facts.locator('dt').allTextContents();
	assert.deepEqual(rows, ['In the pictures', 'Pictures checked', 'From the facts alone', 'Decided by', 'When', 'Zones', 'Unknown person', 'Household notes']);
	await facts.getByText('A person in a courier jacket puts a parcel down at the door and leaves.').waitFor();
	await facts.getByText('One wide picture and one close-up of Unknown person at 0:02, looked at by the chat model.').waitFor();
	await facts.getByText('Concern. An unknown person was at the door in the dark.').waitFor();
	await facts.getByText('03:21:10, dark').waitFor();
	await facts.getByText('Street, Front lawn, Driveway, Porch (revision 3)').waitFor();
	await facts.getByText(/^unknown, 3 s in view\. Crossed onto the property/).waitFor();
	await facts.getByText(/Revision 2/).waitFor();
	assert.equal(await facts.getByRole('link', {name: 'Edit the notes'}).getAttribute('href'), '/cameras/settings');
	await button(facts, 'Judge again').waitFor();
	await why.click();
	assert.equal(await facts.count(), 0);

	// A rule's verdict says so. Previous and next walk the list.
	await button(event, 'Next event').click();
	const next = view(page, ids.YARD_LAST);
	await next.waitFor();
	await page.waitForURL(url => url.searchParams.get('event') === ids.YARD_LAST);
	await button(next, 'Previous event').click();
	await view(page, ids.NIGHT).waitFor();
	await page.goto(`${origin}/cameras?event=${ids.ARRIVAL}`);
	await view(page, ids.ARRIVAL).getByText('Decided by a rule at 16:30').waitFor();
	await button(view(page, ids.ARRIVAL), 'Why?').click();
	await view(page, ids.ARRIVAL).getByText('A fixed rule (resident), without asking the chat model.').waitFor();
	// The newest event has none before it.
	await page.goto(`${origin}/cameras?event=${ids.RECORDING}`);
	assert.equal(await button(view(page, ids.RECORDING), 'Previous event').isDisabled(), true);
});

test('"Was this right?" takes Right or Wrong, a note, and can be taken back', async t => {
	const {page, state, event} = await open(t, ids.NIGHT);
	const path = `events/${ids.NIGHT}/feedback`;
	await event.getByText('Was this right?').waitFor();
	assert.equal(await page.getByLabel('Note on this verdict').count(), 0, 'no note box before an answer');
	assert.equal(await event.getByText('It should have been').count(), 0, 'nothing that the worker cannot store yet');

	await button(event, 'Wrong').click();
	await event.getByText('You said wrong').waitFor();
	assert.deepEqual(writes(state, path)[0].body, {right: false, note: ''});
	assert.equal(await pressed(event, 'Wrong'), true);
	assert.equal(await pressed(event, 'Right'), false);
	const note = page.getByLabel('Note on this verdict');
	await note.fill('The usual courier');
	await note.press('Enter');
	await toast(page, 'Note saved.').waitFor();
	assert.deepEqual(writes(state, path)[1].body, {right: false, note: 'The usual courier'});
	await event.getByText(/^Saved at 05:21\./).waitFor();
	assert.equal(await note.inputValue(), 'The usual courier');

	// Changing the answer keeps the note.
	await button(event, 'Right').click();
	await event.getByText('You said right').waitFor();
	assert.deepEqual(writes(state, path)[2].body, {right: true, note: 'The usual courier'});

	await button(event, 'Remove my answer').click();
	await toast(page, 'Your answer was removed.').waitFor();
	assert.deepEqual(writes(state, path)[3].body, {right: null, note: ''});
	await event.getByText('Was this right?').waitFor();
	assert.equal(await page.getByLabel('Note on this verdict').count(), 0);

	// r and w answer from the keyboard, but never while typing.
	await page.keyboard.press('w');
	await event.getByText('You said wrong').waitFor();
	assert.deepEqual(writes(state, path)[4].body, {right: false, note: ''});
	await page.getByLabel('Note on this verdict').pressSequentially('really wrong');
	await page.waitForTimeout(150);
	assert.equal(writes(state, path).length, 5, 'typing r and w in the note is typing');

	// An answer that was stored with the event is shown when it opens.
	await page.goto(`${origin}/cameras?event=${ids.WRONG}`);
	const wrong = view(page, ids.WRONG);
	await wrong.getByText('You said wrong').waitFor();
	assert.equal(await page.getByLabel('Note on this verdict').inputValue(), 'Only the cat from next door.');
	// An event without a verdict is not asked about; it offers to judge again.
	await page.goto(`${origin}/cameras?event=${ids.NO_VERDICT}`);
	const none = view(page, ids.NO_VERDICT);
	await none.getByText('The chat model gave no verdict').waitFor();
	assert.equal(await button(none, 'Right').count(), 0);
	await button(none, 'Judge again').click();
	await toast(page, 'Judged again.').waitFor();
	assert.equal(writes(state, `events/${ids.NO_VERDICT}/verdict`)[0].query, '?force=true');
});

test('corrections the worker cannot store yet are not shown, and drop in when it says it can', async t => {
	const {page, event} = await open(t, ids.YARD_NEXT);
	await event.locator('[data-subject="s2"]').getByText(/Almost certainly a dog/).waitFor();
	for (const name of [/^Not /, /^Yes, /]) assert.equal(await event.getByRole('button', {name}).count(), 0);
	await page.close();

	// Step 11: the worker lists what it accepts in its health answer.
	const later = await open(t, ids.YARD_NEXT, {prepare: state => (state.health.corrections = ['should', 'identity', 'species'])});
	const person = later.event.locator('[data-subject="s1"]'), dog = later.event.locator('[data-subject="s2"]');
	await button(person, 'Yes, Resident A').waitFor();
	await button(person, 'Not Resident A').waitFor();
	await button(dog, 'Not a dog').click();
	// The route is the worker's to add: the request is the contract.
	await toast(later.page, /^Not corrected: /).waitFor();
	assert.deepEqual(later.state.writes.map(write => [write.method, write.path, write.body]), [['PUT', `events/${ids.YARD_NEXT}/subjects/s2/species`, {wrong: true}]]);
	await button(later.event, 'Wrong').click();
	await later.event.getByText('It should have been').waitFor();
	await button(later.event.getByRole('group', {name: 'It should have been'}), 'Notable').click();
	await later.page.waitForFunction(() => document.querySelector('[aria-labelledby="verdict-should"] [aria-pressed="true"]')?.textContent === 'Notable');
	assert.deepEqual(writes(later.state, `events/${ids.YARD_NEXT}/feedback`).at(-1).body, {right: false, note: '', should: 'notable'});
});

test('linked events are the steps of one visit, with the open one marked', async t => {
	const {page, event} = await open(t, ids.YARD_NEXT);
	const chain = event.getByRole('navigation', {name: 'Linked events'});
	await chain.getByText('One visit, 3 events').waitFor();
	assert.deepEqual(await chain.locator('.hop').allTextContents(), ['17:42', '17:44', '17:45']);
	assert.deepEqual(await chain.locator('.gap').allTextContents(), ['60 s later', '54 s later']);
	assert.equal(await chain.locator('[aria-current]').textContent(), '17:44');
	assert.equal(await chain.locator('button.hop').count(), 2, 'the open event is not a link to itself');

	await button(chain, 'the event at 17:45:30').click();
	const last = view(page, ids.YARD_LAST);
	await last.getByText('Probably Resident A went back indoors from the back yard.').waitFor();
	await page.waitForURL(url => url.searchParams.get('event') === ids.YARD_LAST);
	const there = last.getByRole('navigation', {name: 'Linked events'});
	await there.getByText('One visit, 3 events').waitFor();
	assert.equal(await there.locator('[aria-current]').textContent(), '17:45');
	// The name came over two links, and the card says from where.
	await last.getByText(/Probably Resident A, carried over from 17:42\./).waitFor();
	await button(last, 'Open the event at 17:42').click();
	await view(page, ids.YARD_FIRST).getByText('Resident A was in the back yard.').waitFor();
	assert.equal(await view(page, ids.YARD_FIRST).locator('.chain [aria-current]').textContent(), '17:42');
	await page.goBack();
	await last.waitFor();
	// An event that is linked to nothing has no chain.
	await page.goto(`${origin}/cameras?event=${ids.ARRIVAL}`);
	await view(page, ids.ARRIVAL).getByText('Resident A came home by car.').waitFor();
	assert.equal(await page.getByRole('navigation', {name: 'Linked events'}).count(), 0);
});

test('a visit whose next event was deleted ends where it can be shown, and says why on a press', async t => {
	const {page, event} = await open(t, ids.YARD_NEXT, {prepare: state => (state.events = state.events.filter(item => item.id !== ids.YARD_LAST))});
	const chain = event.getByRole('navigation', {name: 'Linked events'});
	await chain.getByText('One visit, 3 events').waitFor();
	await button(chain, 'the event at 17:45:30').click();
	await toast(page, /The event at 17:45:30 no longer exists/).waitFor();
	await event.getByText('Probably Resident A with the dog in the back yard.').waitFor();
});

test('while it loads, records or is analysed the view says so in plain words', async t => {
	let release;
	const {page, event} = await open(t, ids.ARRIVAL, {prepare: state => (release = state.hold(`GET events/${ids.ARRIVAL}`))});
	assert.equal(await event.getAttribute('aria-busy'), 'true');
	await event.getByRole('status', {name: 'Loading the event'}).waitFor();
	assert.ok(await event.locator('.sk').count() >= 4, 'a skeleton, not an empty pane');
	release();
	await event.getByText('Resident A came home by car.').waitFor();
	assert.equal(await event.getAttribute('aria-busy'), 'false');

	await page.goto(`${origin}/cameras?event=${ids.RECORDING}`);
	const recording = view(page, ids.RECORDING);
	await recording.locator('.headline').getByText('Recording', {exact: true}).waitFor();
	assert.equal(await recording.getByRole('heading', {level: 2}).textContent(), 'Recording now.');
	await recording.locator('.notice').getByText('Recording now').waitFor();
	await recording.locator('.notice').getByText(/so far\. The event closes 15 s after the last sensor goes quiet, and is analysed after that\./).waitFor();
	assert.equal(await recording.getByRole('link', {name: 'Watch live'}).getAttribute('href'), '/cameras/live?cam=porch');
	assert.equal(await recording.locator('video').count(), 0);
	assert.equal(await button(recording, 'Delete').isDisabled(), true);
	assert.equal(await button(recording, 'Right').count(), 0);

	await page.goto(`${origin}/cameras?event=${ids.ANALYSING}`);
	const analysing = view(page, ids.ANALYSING);
	await analysing.locator('.headline').getByText('Analysing', {exact: true}).waitFor();
	await analysing.locator('.notice').getByText('Being analysed now').waitFor();
	await analysing.locator('.notice').getByText('This takes about a minute. This is the picture at the trigger.').waitFor();
	assert.equal(await analysing.locator('.controls').count(), 0, 'no player controls without a clip');

	await page.goto(`${origin}/cameras?event=${ids.EMPTY}`);
	const empty = view(page, ids.EMPTY);
	await empty.locator('.notice').getByText('Video not kept').waitFor();
	await empty.getByText(/found nothing moving, so the video was not kept/).waitFor();
	await empty.getByText('Nothing moved in this event, so there is nobody to name and nothing to place.').waitFor();
});

test('a failed analysis and a missing recording say what happened and what can be done', async t => {
	const {page, state, event} = await open(t, ids.CONCERN, {prepare: state => {
		Object.assign(state.events.find(item => item.id === ids.CONCERN), {state: 'analysis_failed', has_video: false, analysis: undefined, verdict: undefined, feedback: undefined, analysis_error: 'the video file could not be read'});
		Object.assign(state.events.find(item => item.id === ids.AWAY), {state: 'fluent_only', has_video: false, clear: undefined, video: undefined, analysis: undefined, verdict: undefined, recording_error: 'the camera sent no video'});
	}});
	await event.locator('.headline').getByText('Analysis failed', {exact: true}).waitFor();
	const notice = event.locator('.notice');
	await notice.getByText('The video could not be analysed').waitFor();
	await notice.getByText('the video file could not be read').waitFor();
	await button(notice, 'Analyse the video again').click();
	await toast(page, 'The video will be analysed again. This takes a minute or two.').waitFor();
	assert.equal(writes(state, `events/${ids.CONCERN}/analyse`).length, 1);

	await page.goto(`${origin}/cameras?event=${ids.AWAY}`);
	const bare = view(page, ids.AWAY);
	await bare.locator('.headline').getByText('No recording', {exact: true}).waitFor();
	await bare.locator('.notice').getByText('No recording for this event').waitFor();
	await bare.locator('.notice').getByText('the camera sent no video').waitFor();
});

test('an unavailable share, a deleted event and a silent worker each say so, with a way on', async t => {
	const {page, state, event} = await open(t, ids.AWAY, {change: {away: new Set([ids.AWAY])}});
	// The report cannot be read: what the list knows is shown, with the reason.
	await event.getByText('The share is unavailable', {exact: true}).waitFor();
	await event.getByText(/stored on the share, which is unavailable/).waitFor();
	assert.equal(await event.getByRole('heading', {level: 2}).textContent(), 'A person who was not recognised was in the back yard at 23:12 in the dark.');
	assert.equal(await event.locator('video').count(), 0);
	state.away.clear();
	await button(event, 'Try again').click();
	await event.locator('video').waitFor();
	await event.getByText('Judged by the chat model at 23:13').waitFor();

	// The event was deleted elsewhere while it is open: the next action finds out.
	state.events = state.events.filter(item => item.id !== ids.AWAY);
	await button(event, 'Right').click();
	await toast(page, 'Could not save: No such event').waitFor();
	await event.getByText('This event no longer exists', {exact: true}).waitFor();
	assert.equal(await event.locator('video').count(), 0);
	assert.equal(await button(event, 'Delete').count(), 0);
	await button(event, 'Open the next event').click();
	await view(page, ids.WRONG).waitFor();

	// A link to an event that is gone.
	await page.goto(`${origin}/cameras?event=20270101-010101-porch`);
	const gone = view(page, '20270101-010101-porch');
	await gone.getByText('This event no longer exists', {exact: true}).waitFor();
	await button(gone, 'Back to the events').click();
	await gone.waitFor({state: 'detached'});

	// The worker does not answer.
	state.down = true;
	await page.goto(`${origin}/cameras?event=${ids.ARRIVAL}`);
	const silent = view(page, ids.ARRIVAL);
	await silent.getByText('The camera worker is not answering', {exact: true}).waitFor();
	state.down = false;
	await button(silent, 'Try again').click();
	await silent.getByText('Resident A came home by car.').waitFor();
});

test('a clip that is away, gone or unreadable is explained over the still, and can be tried again', async t => {
	const clip = `GET events/${ids.ARRIVAL}/video.mp4`;
	const {page, state, event} = await open(t, ids.ARRIVAL, {prepare: state => (state.refuse[clip] = {status: 503, detail: 'The share is unavailable'})});
	const notice = event.locator('.notice');
	await notice.getByText('The share is unavailable').waitFor();
	await notice.getByText('This event’s video is stored there. Its report is shown from the copy that was read.').waitFor();
	assert.equal(await event.locator('.controls').count(), 0);
	// The report is still there to read.
	await event.locator('[data-subject="s3"]').getByText('Recognised by face in this event.').waitFor();
	delete state.refuse[clip];
	await button(notice, 'Try again').click();
	await ready(page);
	assert.equal(await notice.count(), 0);

	// A file this browser cannot play.
	state.refuse[clip] = {status: 200, detail: 'not a video'};
	await page.reload();
	await notice.getByText('This clip cannot be played here').waitFor();
	assert.equal(await notice.getByRole('link', {name: 'Original file'}).getAttribute('href'), `/api/camera-events/events/${ids.ARRIVAL}/clear/0.mp4`);

	// The video was removed and the report kept.
	state.refuse[clip] = {status: 404, detail: 'No such file'};
	await page.reload();
	await notice.getByText('The video is no longer stored').waitFor();
	await event.getByText('Resident A came home by car.').waitFor();
});

test('no state of any event shows an internal name to the owner', async t => {
	const {page} = await open(t, ids.NIGHT);
	for (const {id} of events) {
		await page.goto(`${origin}/cameras?event=${id}`);
		const event = view(page, id);
		await event.getByRole('heading', {level: 2}).waitFor();
		await event.locator('.stage').waitFor();
		if (await button(event, 'Why?').count()) await button(event, 'Why?').click();
		await event.evaluate(el => el.querySelectorAll('details').forEach(item => (item.open = true)));
		const text = await event.innerText();
		assert.doesNotMatch(text, /\b(Clear|Fluent|fluent_only|analysis_failed|undefined|NaN|null)\b/, id);
	}
});

test('subjects are cards in the order that matters, with the internals behind Details', async t => {
	const {page, event} = await open(t, ids.ARRIVAL);
	await ready(page);
	await event.getByRole('heading', {name: '2 subjects'}).waitFor();
	const cards = event.locator('.subjects [data-subject]');
	assert.deepEqual(await cards.evaluateAll(list => list.map(card => card.dataset.subject)), ['s3', 's2']);
	const resident = event.locator('[data-subject="s3"]');
	await resident.getByRole('heading', {name: /^Resident A/}).getByText('Recognised', {exact: true}).waitFor();
	await resident.getByText('first seen 0:01 · 2 s in view').waitFor();
	await resident.getByText('Recognised by face in this event.').waitFor();
	await resident.getByText('Best 2 of 22 usable views.').waitFor();
	assert.equal(await resident.getByRole('img', {name: /Saved face picture/}).count(), 2);
	assert.equal(await button(resident, 'Who is this?').count(), 1);
	await resident.getByText('On the driveway until 0:02, at the door (Porch) from 0:03.').waitFor();
	assert.equal(await resident.getByRole('link', {name: 'Wrong? Fix the zones'}).getAttribute('href'), `/cameras/zones?cam=porch&from=${ids.ARRIVAL}`);
	await resident.getByText('Seen in 3 parts, joined into one person. Weakest link: fair.').waitFor();
	// Scores and counts are not on the card until asked for.
	assert.doesNotMatch(await resident.innerText(), /0\.99|80 frames|strength/);
	await resident.getByText('Details', {exact: true}).click();
	await resident.getByText('0.991 of 1').waitFor();
	await resident.getByText('2 saved of 22 usable views, from 80 frames with a face').waitFor();

	// A car that only passed is one line under the cards.
	await event.getByRole('heading', {name: /Also in view/}).waitFor();
	const passing = event.locator('.also [data-subject="s1"]');
	await passing.getByText('on the street').waitFor();

	// A gap between two parts can be played from just before it.
	await button(resident, 'Play the gap at 0:02').click();
	await page.waitForFunction(() => { const el = document.querySelector('[data-player] video'); return !el.paused && el.currentTime >= 0.5 && el.currentTime < 1.6; });
	await page.locator('[data-player] video').evaluate(el => el.pause());
	// "Show from" follows another subject from where it comes into view.
	const car = event.locator('[data-subject="s2"]');
	await button(car, 'Show from 0:00').click();
	await page.waitForFunction(() => document.querySelector('[data-subject="s2"]').hasAttribute('data-sel'));
	await page.locator('[data-player] video').evaluate(el => el.pause());
	assert.equal(await player(page).locator('.lane-label[aria-pressed="true"]').count(), 1);
	assert.equal(await resident.getAttribute('data-sel'), null);
	await button(passing, 'Show the car from 0:00').click();
	await page.waitForFunction(() => document.querySelector('.also [data-subject="s1"]').hasAttribute('data-sel'));
	await page.locator('[data-player] video').evaluate(el => el.pause());

	// Pointing at a card, or moving the focus into it, lights its lane and its box.
	const picture = () => page.locator('[data-player] .stage canvas').evaluate(canvas => canvas.toDataURL());
	await seek(page, 3.4);
	await page.mouse.move(5, 5);
	await frames(page);
	const plain = await picture();
	await resident.hover();
	await player(page).locator('.tl[data-lane="s3"][data-lit]').waitFor();
	await frames(page);
	assert.notEqual(await picture(), plain, 'the box is drawn stronger');
	await page.mouse.move(5, 5);
	await player(page).locator('.tl[data-lane="s3"]:not([data-lit])').waitFor();
	await button(resident, 'Who is this?').focus();
	await player(page).locator('.tl[data-lane="s3"][data-lit]').waitFor();
});

test('identity and species are said in words, and still or ignored subjects are folded away', async t => {
	const {page, event} = await open(t, ids.YARD_NEXT);
	const person = event.locator('[data-subject="s1"]'), dog = event.locator('[data-subject="s2"]');
	await person.getByRole('heading', {name: /^Probably Resident A/}).getByText('Carried over', {exact: true}).waitFor();
	await person.getByText('Probably Resident A, carried over from 17:42. Not recognised here: the name comes from the event at 17:42, where this person was recognised, and was carried on into this one.').waitFor();
	await person.getByText('Not known. Back yard has no zones drawn yet.').waitFor();
	await person.getByRole('link', {name: 'Draw zones for this camera'}).waitFor();
	assert.equal(await button(person, 'Who is this?').count(), 0, 'no face picture to name');
	await dog.getByRole('heading', {name: 'Dog'}).waitFor();
	await dog.getByText('Almost certainly a dog, decided by the detector and the chat model. The detector said bear.').waitFor();
	await dog.getByText('Seen in 2 parts, joined into one animal. Weakest link: weak.').waitFor();
	assert.equal(await player(page).getByRole('button', {name: 'Zones'}).isDisabled(), true, 'no zones on this camera');

	await page.goto(`${origin}/cameras?event=${ids.NIGHT}`);
	const night = view(page, ids.NIGHT);
	const unknown = night.locator('[data-subject="s1"]');
	await unknown.getByRole('heading', {name: /^Unknown person/}).getByText('Unknown', {exact: true}).waitFor();
	await unknown.getByText('Decided the verdict · first seen 0:00 · 3 s in view').waitFor();
	await unknown.getByText('A usable face that matches nobody enrolled.').waitFor();
	// The parked car is not a card. It is folded away, and drawn on request.
	assert.equal(await night.locator('.subjects [data-subject]').count(), 1);
	const folded = night.locator('details').filter({has: page.locator('summary', {hasText: '1 still'})});
	assert.equal(await folded.evaluate(el => el.open), false);
	await folded.locator('summary').click();
	await folded.getByText('never moved · on the driveway the whole time').waitFor();

	await page.goto(`${origin}/cameras?event=${ids.TALL}`);
	const tall = view(page, ids.TALL);
	await tall.locator('[data-subject="s1"]').getByText('No usable face', {exact: true}).waitFor();
	assert.deepEqual(await tall.locator('.subjects [data-subject]').evaluateAll(list => list.map(card => card.dataset.subject)), ['s1', 's2']);
	await tall.locator('[data-subject="s1"]').getByText('No usable face', {exact: true}).waitFor();
	await tall.locator('[data-subject="s1"]').getByText('Too small or too far away for a face.').waitFor();
	await tall.locator('[data-subject="s2"]').getByText('Possibly a cat, decided by the chat model from one picture. The detector said dog.').waitFor();
	const rest = tall.locator('details').filter({has: page.locator('summary', {hasText: '1 still, 1 in an ignore area'})});
	assert.equal(await rest.evaluate(el => el.open), false);
	await rest.locator('summary').click();
	await rest.getByText('stayed inside an ignore area · in the Hedge the whole time').waitFor();
	assert.equal(await pressed(player(page), 'Still 1'), false);
	assert.equal(await pressed(player(page), 'Ignored 1'), false);
});

test('"Who is this?" adds a saved face to a person, and a refused face creates nobody', async t => {
	const {page, state, event} = await open(t, ids.ARRIVAL);
	await button(event, 'Who is this?').click();
	const dialog = page.getByRole('dialog', {name: 'Who is this?'});
	// Two saved faces: the owner picks the better one.
	assert.equal(await dialog.getByRole('radio').count(), 2);
	assert.equal(await button(dialog, 'Add to gallery').isDisabled(), true);
	await dialog.getByRole('radio', {name: 'Picture 2'}).check({force: true});
	await dialog.getByRole('combobox', {name: 'Who is this?'}).selectOption({label: 'Resident B'});
	await button(dialog, 'Add to gallery').click();
	await toast(page, /Added this face to Resident B's gallery/).waitFor();
	await dialog.waitFor({state: 'detached'});
	assert.deepEqual(state.writes.map(write => write.method + ' ' + write.path + write.query), [`POST events/${ids.ARRIVAL}/faces/p3-b/enrol?person=person-b`]);

	// A new person: the picture is checked first, and a refusal says why.
	state.writes.length = 0;
	const enrol = `POST events/${ids.ARRIVAL}/faces/p3-a/enrol`;
	state.refuse[enrol] = {status: 422, detail: 'the face is too blurred to compare'};
	await button(event, 'Who is this?').click();
	await dialog.getByRole('combobox', {name: 'Who is this?'}).selectOption({label: 'New person…'});
	assert.equal(await button(dialog, 'Add to gallery').isDisabled(), true, 'a new person needs a name');
	await dialog.getByLabel('Name of the new person').fill('Visitor C');
	await button(dialog, 'Add to gallery').click();
	await dialog.getByRole('alert').getByText('Not added: the face is too blurred to compare').waitFor();
	assert.deepEqual(state.writes.map(write => write.method + ' ' + write.path + write.query), [`${enrol}?check=true`], 'nobody was created');
	assert.equal(state.people.length, 2);
	// The dialog stays open with what was typed, and works once the picture passes.
	delete state.refuse[enrol];
	assert.equal(await dialog.getByLabel('Name of the new person').inputValue(), 'Visitor C');
	await button(dialog, 'Add to gallery').click();
	await toast(page, /Added this face to Visitor C's gallery/).waitFor();
	assert.deepEqual(state.writes.slice(1).map(write => write.method + ' ' + write.path + (write.query ?? '')),
		[`${enrol}?check=true`, 'POST face/people', `${enrol}?person=person-3`]);
	// Esc closes it without writing.
	state.writes.length = 0;
	await button(event, 'Who is this?').click();
	await dialog.waitFor();
	await page.keyboard.press('Escape');
	await dialog.waitFor({state: 'detached'});
	assert.deepEqual(state.writes, []);
});

test('the other actions are in one menu, and deleting moves the event to Recently deleted, with Undo', async t => {
	const {page, state, event} = await open(t, ids.STREET);
	await event.getByText(/zones changed after this event was tagged \(revision 2, now 3\)/).waitFor();
	const more = button(event, 'More actions');
	assert.equal(await more.getAttribute('aria-expanded'), 'false');
	await more.click();
	const menu = page.getByRole('menu', {name: 'More actions'});
	assert.deepEqual(await menu.getByRole('menuitem').allTextContents(), ['Judge again', 'Analyse the video again', 'Apply the current zones', 'Download the original file', 'Delete this event']);
	// The first item has the focus; arrows move, Esc closes and gives the focus back.
	await page.waitForFunction(() => document.activeElement?.textContent === 'Judge again');
	await page.keyboard.press('ArrowDown');
	await page.waitForFunction(() => document.activeElement?.textContent === 'Analyse the video again');
	await page.keyboard.press('Escape');
	await menu.waitFor({state: 'detached'});
	await page.waitForFunction(() => document.activeElement?.getAttribute('aria-label') === 'More actions');
	await more.click();
	await menu.getByRole('menuitem', {name: 'Apply the current zones'}).click();
	await toast(page, 'The current zones were applied.').waitFor();
	assert.equal(writes(state, `events/${ids.STREET}/retag`).length, 1);
	assert.equal(await event.getByText(/zones changed after/).count(), 0);
	await more.click();
	await menu.getByRole('menuitem', {name: 'Analyse the video again'}).click();
	await toast(page, 'The video will be analysed again. This takes a minute or two.').waitFor();
	await more.click();
	await menu.getByRole('menuitem', {name: 'Judge again'}).click();
	await toast(page, 'Judged again.').waitFor();
	// A press elsewhere closes the menu.
	await more.click();
	await event.getByRole('heading', {level: 2}).click();
	await menu.waitFor({state: 'detached'});

	// Delete, from the menu or the bin: the event goes to Recently deleted at once, and the toast can bring it back.
	await more.click();
	await menu.getByRole('menuitem', {name: 'Delete this event'}).click();
	const moved = page.locator('.toast', {hasText: 'Event moved to Recently deleted.'});
	await moved.waitFor();
	assert.equal(await page.getByRole('dialog').count(), 0, 'nothing is asked: nothing is lost');
	await event.waitFor({state: 'detached'});
	await page.locator(`[data-event="${ids.STREET}"]`).waitFor({state: 'detached'});
	assert.equal(new URL(page.url()).searchParams.has('event'), false);
	await moved.getByRole('button', {name: 'Undo'}).click();
	await toast(page, 'Event restored.').waitFor();
	await page.locator(`[data-event="${ids.STREET}"]`).click();
	await event.getByText('Only vehicles passing on the street.').waitFor();
	await button(event, 'Delete').click();
	await toast(page, 'Event moved to Recently deleted.').waitFor();
	await event.waitFor({state: 'detached'});
	assert.deepEqual(state.writes.filter(write => /^(events|trash)\/[\w-]+(\/restore)?$/.test(write.path)).map(write => `${write.method} ${write.path}`),
		[`DELETE events/${ids.STREET}`, `POST trash/${ids.STREET}/restore`, `DELETE events/${ids.STREET}`]);
	assert.deepEqual(state.trash.map(item => item.event.id), [ids.STREET]);
});

test('with a worker that keeps no deleted events, deleting asks first and says it cannot be undone', async t => {
	const {page, state, event} = await open(t, ids.STREET, {change: {trashHours: 0}});
	await event.getByText('Only vehicles passing on the street.').waitFor();
	const more = button(event, 'More actions');
	await more.click();
	const menu = page.getByRole('menu', {name: 'More actions'});
	// The "…" says that a question follows.
	await menu.getByRole('menuitem', {name: 'Delete this event…'}).click();
	const dialog = page.getByRole('dialog', {name: 'Delete this event?'});
	await dialog.getByText('Its video and pictures are removed from storage. This cannot be undone.').waitFor();
	assert.doesNotMatch(await dialog.innerText(), /Recently deleted/);
	await button(dialog, 'Cancel').click();
	assert.equal(writes(state, `events/${ids.STREET}`).length, 0);
	await button(event, 'Delete').click();
	await page.keyboard.press('Escape');
	await dialog.waitFor({state: 'detached'});
	assert.equal(writes(state, `events/${ids.STREET}`).length, 0);
	await button(event, 'Delete').click();
	await button(dialog, 'Delete event').click();
	const gone = page.locator('.toast', {hasText: 'Event deleted.'});
	await gone.waitFor();
	assert.equal(await gone.getByRole('button', {name: 'Undo'}).count(), 0, 'no Undo: the delete is for good');
	await event.waitFor({state: 'detached'});
	assert.deepEqual(writes(state, `events/${ids.STREET}`).map(write => write.method), ['DELETE']);
	assert.equal(state.trash.length, 0);
});

test('the player has its own controls: play, scrub, speed, layers, Whole and Fill, Follow, zoom and the corner picture', async t => {
	const {page, event} = await open(t, ids.ARRIVAL);
	await ready(page);
	const own = player(page), video = own.locator('video'), stage = own.locator('.stage');
	// The browser's own controls would offer a full screen of the bare video.
	assert.deepEqual(await video.evaluate(el => [el.controls, el.hasAttribute('playsinline'), el.disablePictureInPicture]), [false, true, true]);
	assert.equal(await stage.locator('canvas').count(), 1);
	// It opens where the followed subject comes into view.
	assert.ok(Math.abs(await now(page) - 1.5) < 0.05);
	assert.equal(await pressed(own, 'Resident A'), true);
	assert.deepEqual(await own.locator('.lane-label').allTextContents(), ['Resident A', 'Car', 'Car'], 'the lanes follow the cards');

	await button(own, 'Play').click();
	await page.waitForFunction(() => document.querySelector('[data-player] video').currentTime > 1.8);
	await button(own, 'Pause').click();
	assert.equal(await video.evaluate(el => el.paused), true);
	await button(own, 'Play').waitFor();

	// The scrub bar is a slider: a press moves there, and so do its arrow keys.
	const length = await video.evaluate(el => el.duration);
	const slider = own.getByRole('slider', {name: 'Position in the recording'});
	const bar = await rect(slider);
	await page.mouse.click(bar.left + bar.width * 0.25, bar.top + bar.height / 2);
	await page.waitForFunction(to => Math.abs(document.querySelector('[data-player] video').currentTime - to) < 0.08, length * 0.25);
	assert.equal(await slider.getAttribute('aria-valuetext'), `0:0${Math.floor(length * 0.25)} of 0:0${Math.floor(length)}`);
	await slider.focus();
	await page.keyboard.press('ArrowRight');
	await page.waitForFunction(to => Math.abs(document.querySelector('[data-player] video').currentTime - to) < 0.08, length * 0.25 + 1);
	// A press on a lane goes there and follows that subject.
	const lane = await rect(own.locator('.tl[data-lane="s2"]'));
	await page.mouse.click(lane.left + lane.width * 0.5, lane.top + lane.height / 2);
	await page.waitForFunction(to => Math.abs(document.querySelector('[data-player] video').currentTime - to) < 0.08, length * 0.5);
	assert.equal(await own.locator('.lane-label[aria-pressed="true"]').count(), 1);
	assert.equal(await event.locator('.subjects [data-subject="s2"]').getAttribute('data-sel'), 'true');

	await button(own, 'Playback speed, 1×').click();
	assert.equal(await video.evaluate(el => el.playbackRate), 2);
	await button(own, 'Playback speed, 2×').waitFor();

	// Layers: each can be switched off, and with all off nothing is drawn.
	await seek(page, 3.2);
	assert.ok(await painted(page), 'overlay drawn');
	for (const name of ['Boxes', 'Paths', 'Zones']) {
		assert.equal(await pressed(own, name), true);
		await button(own, name).click();
	}
	await frames(page);
	assert.equal(await painted(page), false, 'overlay cleared when every layer is off');
	await button(own, 'Zones').click();
	await frames(page);
	assert.ok(await painted(page), 'zones drawn');

	// Fill is a window onto the picture, with the whole picture in the corner.
	assert.equal(await pressed(own, 'Fill'), true);
	assert.equal(await pressed(own, 'Follow'), true);
	const navi = own.locator('.navi');
	await navi.waitFor();
	const frame = await rect(stage), wide = await rect(video);
	assert.ok(wide.width > frame.width + 50, 'the picture is wider than its viewport');
	assert.ok(Math.abs(wide.height - frame.height) < 1);
	assert.ok(Math.abs(wide.width / wide.height - 32 / 9) < 0.01);
	// A press in the corner picture looks there, and stops following for this event.
	const corner = await rect(navi);
	await page.mouse.click(corner.left + 4, corner.top + corner.height / 2);
	await frames(page);
	assert.ok(Math.abs((await rect(video)).left - frame.left) < 1, 'the left end of the picture');
	assert.ok((await rect(navi.locator('.win'))).left - corner.left < 2);
	assert.equal(await pressed(own, 'Follow'), false);
	await page.mouse.click(corner.right - 4, corner.top + corner.height / 2);
	await frames(page);
	assert.ok(Math.abs((await rect(video)).right - frame.right) < 1, 'the right end of the picture');
	// Dragging the picture moves it.
	await page.mouse.move(frame.left + 300, frame.top + 100);
	await page.mouse.down();
	await page.mouse.move(frame.left + 420, frame.top + 110, {steps: 4});
	await page.mouse.up();
	await frames(page);
	assert.ok(Math.abs((await rect(video)).right - frame.right - 120) < 2, 'moved by the drag');

	// Zoom, by its buttons, enlarges the picture and never the viewport.
	await button(own, 'Zoom in').click();
	await button(own, 'Zoom in').click();
	await own.locator('.zoom').getByText('2×').waitFor();
	await frames(page);
	assert.ok(Math.abs((await rect(video)).height - frame.height * 2) < 1);
	assert.ok(Math.abs((await rect(stage)).height - frame.height) < 1);
	assert.equal(await button(own, 'Zoom out').isDisabled(), false);
	await button(own, 'Zoom out').click();
	await button(own, 'Zoom out').click();
	assert.equal(await button(own, 'Zoom out').isDisabled(), true);

	// Whole shows all of it: no corner picture, and the viewport takes the picture's shape.
	await button(own, 'Whole').click();
	await frames(page);
	assert.equal(await navi.count(), 0);
	const all = await rect(video), around = await rect(stage);
	assert.ok(Math.abs(all.width - around.width) < 1 && Math.abs(all.height - around.height) < 1);
	assert.ok(Math.abs(around.width / around.height - 32 / 9) < 0.02);

	// What the owner chose is remembered: layers, the view and the speed. Follow is back on for a new event.
	await page.reload();
	await ready(page);
	assert.deepEqual([await pressed(own, 'Boxes'), await pressed(own, 'Paths'), await pressed(own, 'Zones')], [false, false, true]);
	assert.deepEqual([await pressed(own, 'Whole'), await pressed(own, 'Fill'), await pressed(own, 'Follow')], [true, false, true]);
	assert.equal(await video.evaluate(el => el.playbackRate), 2);
	await button(own, 'Follow').click();
	await page.reload();
	await ready(page);
	assert.equal(await pressed(own, 'Follow'), false, 'the Follow button itself is remembered');
});

test('the keyboard drives the player, and never while typing', async t => {
	const {page, event} = await open(t, ids.CONCERN);
	await ready(page);
	const own = player(page), video = own.locator('video');
	const start = await now(page);
	await page.keyboard.press('Space');
	await button(own, 'Pause').waitFor();
	await page.keyboard.press('Space');
	await button(own, 'Play').waitFor();
	await seek(page, 1);
	await page.keyboard.press('ArrowRight');
	await page.waitForFunction(() => Math.abs(document.querySelector('[data-player] video').currentTime - 2) < 0.08);
	await page.keyboard.press('ArrowLeft');
	await page.waitForFunction(() => Math.abs(document.querySelector('[data-player] video').currentTime - 1) < 0.08);
	await page.keyboard.press('Shift+ArrowRight');
	await page.waitForFunction(() => document.querySelector('[data-player] video').currentTime > 3);
	await seek(page, 1);

	for (const [key, name] of [['b', 'Boxes'], ['p', 'Paths'], ['c', 'Follow']]) {
		assert.equal(await pressed(own, name), true);
		await page.keyboard.press(key);
		assert.equal(await pressed(own, name), false, key);
	}
	await page.keyboard.press('z');
	assert.equal(await pressed(own, 'Whole'), true);
	await page.keyboard.press('z');
	assert.equal(await pressed(own, 'Fill'), true);

	// Zoomed in with Follow off, the arrows move the picture and not the time.
	await page.keyboard.press('+');
	await page.keyboard.press('+');
	await own.locator('.zoom').getByText('2×').waitFor();
	await frames(page);
	const before = await rect(video);
	await page.keyboard.press('ArrowLeft');
	await frames(page);
	const moved = await rect(video);
	assert.ok(Math.abs(moved.left - before.left - 60) < 1 || moved.left === (await rect(own.locator('.stage'))).left, 'the picture moved right');
	await page.keyboard.press('ArrowDown');
	await frames(page);
	assert.ok((await rect(video)).top < moved.top - 1, 'and up');
	assert.ok(Math.abs(await now(page) - 1) < 0.05, 'the time stayed');
	await page.keyboard.press('Shift+ArrowLeft');
	await page.waitForFunction(() => document.querySelector('[data-player] video').currentTime < 0.05);
	await page.keyboard.press('-');
	await page.keyboard.press('-');
	await own.locator('.zoom').getByText('1×').waitFor();

	// f is full screen, of the player and not of the video.
	await page.keyboard.press('f');
	await page.waitForFunction(() => document.fullscreenElement?.matches('[data-player]'));
	await page.keyboard.press('f');
	await page.waitForFunction(() => !document.fullscreenElement);

	// While typing, every one of these keys is a letter.
	const state = () => page.evaluate(() => [...document.querySelectorAll('[data-player] [aria-pressed]')].map(el => el.getAttribute('aria-pressed')).join() + '|' + document.querySelector('[data-player] video').paused + '|' + !!document.fullscreenElement + '|' + document.querySelector('[data-player] .zoom .num').textContent);
	const was = await state(), at = await now(page);
	const note = page.getByLabel('Note on this verdict');
	await note.fill('');
	await note.pressSequentially('b p z c f m + 1 w r');
	await note.press('ArrowRight');
	await page.waitForTimeout(150);
	assert.equal(await note.inputValue(), 'b p z c f m + 1 w r');
	assert.equal(await state(), was);
	assert.equal(await now(page), at);
	// On a button Space presses that button; it does not also play.
	await button(own, 'Boxes').focus();
	await page.keyboard.press('Space');
	assert.equal(await pressed(own, 'Boxes'), true);
	assert.equal(await video.evaluate(el => el.paused), true);
	// In the menu the keys belong to the menu.
	await button(event, 'More actions').click();
	await page.getByRole('menu').waitFor();
	await page.keyboard.press('b');
	assert.equal(await pressed(own, 'Boxes'), true);
	await page.keyboard.press('Escape');
	// Under a dialog nothing reaches the player. The list's "?" opens one.
	await page.locator('main').focus();
	await page.keyboard.press('?');
	await page.getByRole('dialog').waitFor();
	await page.keyboard.press('p');
	await page.keyboard.press('Escape');
	await page.getByRole('dialog').waitFor({state: 'detached'});
	assert.equal(await pressed(own, 'Paths'), false);
	assert.ok(start >= 0);
});

// The layers that would touch the box's edges are switched off, so that
// only the subject's own box is read from the canvas.
async function boxesOnly(page) {
	for (const name of ['Paths', 'Zones']) if (await pressed(player(page), name)) await button(player(page), name).click();
	await frames(page);
}

test('f pressed again before the browser has said that the player has the screen still leaves full screen', async t => {
	// The browser sets the full screen element first and tells the page a moment later. A second f in
	// that moment is pressed here by a listener that hears the news before the player does.
	const {page} = await open(t, ids.CONCERN, {script: () => {
		document.addEventListener('fullscreenchange', () => {
			if (!window.pressAgain || !document.fullscreenElement) return;
			window.pressAgain = false;
			document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'f', bubbles: true}));
		});
	}});
	await ready(page);
	const own = player(page);
	await page.evaluate(() => { window.pressAgain = true; });
	await page.keyboard.press('f');
	await page.waitForFunction(() => window.pressAgain === false);
	await page.waitForFunction(() => !document.fullscreenElement);
	await own.locator('button[aria-label="Full screen"][aria-pressed="false"]').waitFor();
	// And once more, the usual way: in, then out.
	await page.keyboard.press('f');
	await own.locator('button[aria-label="Full screen"][aria-pressed="true"]').waitFor();
	await page.keyboard.press('f');
	await page.waitForFunction(() => !document.fullscreenElement);
	await own.locator('button[aria-label="Full screen"][aria-pressed="false"]').waitFor();
});

test('boxes stay on their subjects under follow, zoom, pan, both views and a resize (32:9)', async t => {
	const {page} = await open(t, ids.ARRIVAL);
	await ready(page);
	await boxesOnly(page);
	const own = player(page);
	const parts = {1.2: track(ids.ARRIVAL, 'p1'), 2.3: track(ids.ARRIVAL, 'p2'), 3.4: track(ids.ARRIVAL, 'p3')};
	const everywhere = async where => {
		for (const [seconds, points] of Object.entries(parts)) {
			await seek(page, +seconds);
			await mustAlign(page, points, VIOLET, `${where} at ${seconds} s`);
		}
	};
	// Fill and Follow: the subject is kept in the middle where the picture allows.
	await everywhere('fill, follow');
	await seek(page, 2.3);
	const followed = await aligned(page, parts[2.3], VIOLET);
	assert.ok(Math.abs(followed.centre[0] - followed.centre[1] / 2) < 2, 'the followed subject is in the middle of the viewport');
	// Zoomed in, still following.
	await button(own, 'Zoom in').click();
	await button(own, 'Zoom in').click();
	await button(own, 'Zoom in').click();
	await everywhere('fill, follow, 2.5×');
	// Panned by hand: Follow is off and the picture stays where it was put.
	await seek(page, 3.4);
	const stage = await rect(own.locator('.stage'));
	await page.mouse.move(stage.left + 300, stage.top + 120);
	await page.mouse.down();
	await page.mouse.move(stage.left + 255, stage.top + 100, {steps: 3});
	await page.mouse.up();
	// Away from the page, so that no card comes under the pointer when the layout moves.
	await page.mouse.move(5, 5);
	await frames(page);
	assert.equal(await pressed(own, 'Follow'), false);
	await mustAlign(page, parts[3.4], VIOLET, 'fill, panned by hand, 2.5×');
	// The window is resized: the viewport changes and the boxes move with the picture.
	await page.setViewportSize({width: 1010, height: 700});
	await frames(page);
	await mustAlign(page, parts[3.4], VIOLET, 'after a resize');
	await button(own, 'Follow').click();
	await everywhere('after a resize, follow');
	// The whole picture, plain and zoomed.
	await button(own, 'Zoom out').click();
	await button(own, 'Zoom out').click();
	await button(own, 'Zoom out').click();
	await button(own, 'Whole').click();
	await everywhere('whole');
	await button(own, 'Zoom in').click();
	await everywhere('whole, 1.5×');
	// And it is the same while the video plays: read mid-flight.
	await button(own, 'Zoom out').click();
	await seek(page, 3.0);
	await button(own, 'Play').click();
	await page.waitForFunction(() => document.querySelector('[data-player] video').currentTime > 3.3);
	await button(own, 'Pause').click();
	await frames(page);
	await mustAlign(page, parts[3.4], VIOLET, 'paused after playing');
});

test('boxes stay on their subjects on the taller 8:3 picture too', async t => {
	const {page} = await open(t, ids.TALL, {width: 1440});
	await ready(page);
	await boxesOnly(page);
	const own = player(page), person = track(ids.TALL, 'p1'), cat = track(ids.TALL, 'a1');
	let stage = await rect(own.locator('.stage')), video = await rect(own.locator('video'));
	assert.ok(Math.abs(video.width / video.height - 8 / 3) < 0.01, 'the picture keeps its own shape');
	assert.ok(video.width >= stage.width - 1 && video.height >= stage.height - 1, 'and fills the viewport');
	// Beside the list the picture is small, and from 1.4 to 3 s the cat's name
	// lies on the person's box: the person is read before and after that.
	for (const seconds of [0.8, 3.3]) {
		await seek(page, seconds);
		await mustAlign(page, person, VIOLET, `8:3 fill beside the list at ${seconds} s`);
	}
	await seek(page, 2.9);
	await mustAlign(page, cat, MINT, '8:3 beside the list, the cat');
	// The wide player puts the list away: the same picture, larger.
	await button(own, 'Wide player').click();
	await page.locator('section.list').waitFor({state: 'hidden'});
	await frames(page);
	const larger = await rect(own.locator('video'));
	assert.ok(larger.width > video.width * 1.4, `the picture grew (${video.width} to ${larger.width})`);
	stage = await rect(own.locator('.stage'));
	video = larger;
	assert.ok(Math.abs(video.width / video.height - 8 / 3) < 0.01, 'the picture keeps its own shape');
	assert.ok(video.width >= stage.width - 1 && video.height >= stage.height - 1, 'and fills the viewport');
	for (const seconds of [1, 2.2, 3.3]) {
		await seek(page, seconds);
		await mustAlign(page, person, VIOLET, `8:3 fill at ${seconds} s`);
	}
	await seek(page, 2);
	await mustAlign(page, cat, MINT, '8:3, the cat');
	await button(own, 'Zoom in').click();
	await button(own, 'Zoom in').click();
	await button(own, 'Zoom in').click();
	await button(own, 'Zoom in').click();
	await seek(page, 2.6);
	await mustAlign(page, person, VIOLET, '8:3 fill, 3×');
	await button(own, 'Whole').click();
	await seek(page, 1.4);
	await mustAlign(page, person, VIOLET, '8:3 whole, 3×');
	for (let i = 0; i < 4; i++) await button(own, 'Zoom out').click();
	await frames(page);
	const all = await rect(own.locator('video')), around = await rect(own.locator('.stage'));
	assert.ok(Math.abs(all.width / all.height - 8 / 3) < 0.01);
	assert.ok(all.width <= around.width + 1 && all.height <= around.height + 1, 'the whole picture is in view');
	await mustAlign(page, person, VIOLET, '8:3 whole');
	await mustAlign(page, cat, MINT, '8:3 whole, the cat');
	// Still and ignored subjects are drawn only on request.
	const picture = () => page.locator('[data-player] .stage canvas').evaluate(canvas => canvas.toDataURL());
	const without = await picture();
	await button(own, 'Still 1').click();
	await frames(page);
	const still = await picture();
	assert.notEqual(still, without);
	await button(own, 'Ignored 1').click();
	await frames(page);
	assert.notEqual(await picture(), still);
});

test('the wide player puts the list away and brings it back, by its button and by t', async t => {
	const {page, state} = await open(t, ids.CONCERN, {width: 1440});
	await ready(page);
	const own = player(page), list = page.locator('section.list');
	const wide = button(own, 'Wide player');
	assert.equal(await wide.getAttribute('aria-pressed'), 'false');
	assert.equal(await list.isVisible(), true);
	const beside = await rect(page.locator('[data-open-event]'));
	await wide.click();
	await list.waitFor({state: 'hidden'});
	assert.equal(await wide.getAttribute('aria-pressed'), 'true');
	await frames(page);
	const alone = await rect(page.locator('[data-open-event]'));
	assert.ok(alone.width > beside.width + 300, `the event took the list's width (${beside.width} to ${alone.width})`);
	assert.equal(await page.locator('.filters').isVisible(), true, 'the filters stay');
	// j and k still walk the events, as on a phone; the list's other keys rest.
	await page.keyboard.press('j');
	await page.waitForFunction(id => { const at = document.querySelector('[data-open-event]')?.dataset.openEvent; return at && at !== id; }, ids.CONCERN);
	const walked = await page.locator('[data-open-event]').getAttribute('data-open-event');
	assert.notEqual(walked, ids.CONCERN);
	assert.equal(await list.isVisible(), false, 'the list stays away from one event to the next');
	await page.keyboard.press('x');
	await page.keyboard.press('Delete');
	assert.equal(await page.getByRole('dialog').count(), 0);
	await page.waitForTimeout(100);
	assert.equal(state.writes.filter(write => write.method === 'DELETE').length, 0, 'Delete is a key of the list, and the list is away');
	assert.equal(await page.locator('[data-open-event]').getAttribute('data-open-event'), walked);
	// t brings the list back, whether or not this event has a clip to play.
	await page.keyboard.press('t');
	await list.waitFor({state: 'visible'});
	assert.equal(await page.locator('.bulkbar').count(), 0, 'x selected nothing while the list was away');
	// The open event's row is in sight again.
	const rowBox = await rect(page.locator(`[data-event="${walked}"]`)), pane = await rect(list);
	assert.ok(rowBox.top >= pane.top && rowBox.bottom <= pane.bottom + 1, 'its row is in sight');
	// Closing the event ends the wide player, so the next event opens beside the list.
	await page.keyboard.press('t');
	await list.waitFor({state: 'hidden'});
	await button(page.locator('[data-open-event]'), 'Close').click();
	await page.locator('[data-open-event]').waitFor({state: 'detached'});
	assert.equal(await list.isVisible(), true);
	// On one pane there is no list to put away.
	await page.setViewportSize({width: 800, height: 900});
	await page.locator(`[data-event="${ids.CONCERN}"]`).click();
	await ready(page);
	assert.equal(await button(player(page), 'Wide player').count(), 0);
});

test('Esc steps back once per press: a menu or dialog, full screen, the wide player, the selection, then the event', async t => {
	const {page, state, event} = await open(t, ids.CONCERN, {width: 1440});
	await ready(page);
	const own = player(page), list = page.locator('section.list'), bar = page.locator('.bulkbar');
	const where = () => page.evaluate(() => ({
		menu: !!document.querySelector('[data-open-event] [role=menu]'), dialog: !!document.querySelector('dialog[open]'),
		full: !!document.fullscreenElement, wide: !document.querySelector('section.list')?.offsetParent,
		selected: !!document.querySelector('.bulkbar'), open: !!document.querySelector('[data-open-event]')
	}));
	// Two events are selected, the list is put away, the player has the screen.
	await page.locator('li.row .pick input').nth(0).check();
	await page.locator('li.row .pick input').nth(1).check();
	await bar.waitFor();
	await page.locator('main').focus();
	await page.keyboard.press('t');
	await list.waitFor({state: 'hidden'});
	await page.keyboard.press('f');
	await page.waitForFunction(() => document.fullscreenElement?.matches('[data-player]'));
	// With the screen taken, the list's keys rest: the event stays as it is.
	await page.keyboard.press('j');
	await page.keyboard.press('Delete');
	await page.waitForTimeout(100);
	assert.equal(await page.locator('[data-open-event]').getAttribute('data-open-event'), ids.CONCERN);
	assert.equal(await page.getByRole('dialog').count(), 0);
	assert.equal(state.writes.filter(write => write.method === 'DELETE').length, 0, 'nothing was deleted behind the player');

	// 1. Full screen goes first, and nothing else with it.
	await page.keyboard.press('Escape');
	await page.waitForFunction(() => !document.fullscreenElement);
	assert.deepEqual(await where(), {menu: false, dialog: false, full: false, wide: true, selected: true, open: true});
	// A menu takes the next press for itself.
	await button(event, 'More actions').click();
	await page.getByRole('menu').waitFor();
	await page.keyboard.press('Escape');
	await page.getByRole('menu').waitFor({state: 'detached'});
	assert.equal((await where()).wide, true, 'the menu closed and nothing behind it moved');
	// And so does a dialog: the list's "?" opens one.
	await page.locator('main').focus();
	await page.keyboard.press('?');
	await page.getByRole('dialog').waitFor();
	await page.keyboard.press('Escape');
	await page.getByRole('dialog').waitFor({state: 'detached'});
	assert.equal((await where()).wide, true, 'the dialog closed and nothing behind it moved');
	// 2. The wide player: the list comes back, with its selection.
	await page.locator('main').focus();
	await page.keyboard.press('Escape');
	await list.waitFor({state: 'visible'});
	assert.deepEqual(await where(), {menu: false, dialog: false, full: false, wide: false, selected: true, open: true});
	assert.match(await bar.locator('.count').innerText(), /^2/);
	// 3. The selection.
	await page.keyboard.press('Escape');
	await bar.waitFor({state: 'detached'});
	assert.deepEqual(await where(), {menu: false, dialog: false, full: false, wide: false, selected: false, open: true});
	// In a field Esc is the field's.
	const note = page.getByLabel('Note on this verdict');
	await note.focus();
	await page.keyboard.press('Escape');
	assert.equal((await where()).open, true);
	// 4. The open event, and the focus returns to its row.
	await page.locator('main').focus();
	await page.keyboard.press('Escape');
	await page.locator('[data-open-event]').waitFor({state: 'detached'});
	assert.equal(await page.evaluate(() => document.activeElement?.dataset.event), ids.CONCERN);
	assert.equal(new URL(page.url()).searchParams.has('event'), false);
	// Nothing left: Esc does nothing, and Back still returns to the event.
	await page.keyboard.press('Escape');
	await page.goBack();
	await page.locator(`[data-open-event="${ids.CONCERN}"]`).waitFor();
	assert.deepEqual(state.writes, []);
});

test('where the player is expanded over the page, Esc puts it back before it clears a selection', async t => {
	const {page} = await open(t, ids.CONCERN, {width: 1440, script: NO_FULL_SCREEN});
	await ready(page);
	const own = player(page), bar = page.locator('.bulkbar');
	await page.locator('li.row .pick input').nth(0).check();
	await bar.waitFor();
	await button(own, 'Full screen').click();
	await page.waitForFunction(() => document.querySelector('[data-player]').dataset.full === 'page');
	await page.keyboard.press('Escape');
	await page.waitForFunction(() => !document.querySelector('[data-player]').dataset.full);
	assert.equal(await bar.count(), 1, 'the selection is still there');
	assert.equal(await page.locator('[data-open-event]').count(), 1);
	await page.keyboard.press('Escape');
	await bar.waitFor({state: 'detached'});
	assert.equal(await page.locator('[data-open-event]').count(), 1);
});

test("the list's keys and the view's keys keep out of each other's way", async t => {
	const {page, state, event} = await open(t, ids.CONCERN, {width: 1440});
	await ready(page);
	const own = player(page), video = own.locator('video');
	const row = page.locator(`[data-event="${ids.CONCERN}"]`);
	const openId = () => page.locator('[data-open-event]').getAttribute('data-open-event');
	// With the focus on a row, the player's letters still reach the player, once.
	await row.focus();
	await page.keyboard.press('b');
	assert.equal(await pressed(own, 'Boxes'), false);
	await page.keyboard.press('b');
	assert.equal(await pressed(own, 'Boxes'), true);
	// Space on a row or a checkbox is that control's, and does not play.
	await page.keyboard.press('Space');
	await page.waitForTimeout(80);
	assert.equal(await video.evaluate(el => el.paused), true);
	const box = page.locator('li.row', {has: row}).locator('.pick input');
	await box.focus();
	await page.keyboard.press('Space');
	assert.equal(await box.isChecked(), true);
	assert.equal(await video.evaluate(el => el.paused), true);
	// A letter of the view pressed on a checkbox still acts, as x does: a checkbox takes no text.
	await page.keyboard.press('p');
	assert.equal(await pressed(own, 'Paths'), false);
	await page.keyboard.press('p');
	await page.keyboard.press('x');
	assert.equal(await box.isChecked(), false, 'x clears the row the keys are on');
	// The list's letters do nothing to the player, and the player's nothing to the list.
	const before = await page.evaluate(() => [...document.querySelectorAll('[data-player] [aria-pressed]')].map(el => el.getAttribute('aria-pressed')).join());
	await row.focus();
	await page.keyboard.press('x');
	await page.keyboard.press('x');
	assert.equal(await page.evaluate(() => [...document.querySelectorAll('[data-player] [aria-pressed]')].map(el => el.getAttribute('aria-pressed')).join()), before);
	assert.equal(await openId(), ids.CONCERN);
	for (const key of ['c', 'c', 'z', 'z', '1']) await page.keyboard.press(key);
	assert.equal(await openId(), ids.CONCERN);
	assert.equal(await page.locator('.bulkbar').count(), 0);
	// Zoomed in with Follow off, up and down move the picture; with the focus in the list they are the list's.
	await page.keyboard.press('c');
	await page.keyboard.press('+');
	await page.keyboard.press('+');
	await frames(page);
	await page.locator('main').focus();
	const top = (await rect(video)).top;
	await page.keyboard.press('ArrowDown');
	await frames(page);
	const moved = (await rect(video)).top;
	assert.ok(moved < top - 1, 'the picture moved');
	await row.focus();
	await page.keyboard.press('ArrowDown');
	await frames(page);
	assert.equal((await rect(video)).top, moved, 'from the list, the picture stays');
	// r answers the verdict once; in the search field it is a letter.
	await page.locator('main').focus();
	await page.keyboard.press('r');
	const answers = () => writes(state, `events/${ids.CONCERN}/feedback`).length;
	for (let i = 0; i < 40 && !answers(); i++) await page.waitForTimeout(25);
	await page.waitForTimeout(150);
	assert.equal(answers(), 1, 'one press, one answer');
	await page.keyboard.press('/');
	await page.keyboard.type('rw');
	await page.waitForTimeout(100);
	assert.equal(answers(), 1);
	assert.equal(await page.getByRole('searchbox', {name: 'Search events'}).inputValue(), 'rw');
	await page.keyboard.press('Escape');
	assert.equal(await openId(), ids.CONCERN, 'Esc cleared the search, not the event');
	// "?" lists the view's keys with the list's.
	await page.locator('main').focus();
	await page.keyboard.press('?');
	const sheet = page.getByRole('dialog', {name: 'Keyboard shortcuts'});
	for (const text of ['The player', 'Play and pause', 'The whole picture, or fill and pan', 'Follow the chosen subject', 'Boxes and paths', 'Choose a subject', 'It was right, or wrong', 'Wide player: put the list away, and back', 'Full screen, and back']) await sheet.getByText(text, {exact: true}).waitFor();
	assert.equal(await page.evaluate(() => document.activeElement?.textContent), 'Done');
	// Under the sheet no key reaches the player or the verdict.
	await page.keyboard.press('b');
	await page.keyboard.press('w');
	await page.keyboard.press('Escape');
	await sheet.waitFor({state: 'detached'});
	assert.equal(await pressed(own, 'Boxes'), true);
	assert.equal(answers(), 1);
	assert.equal(await openId(), ids.CONCERN, 'Esc closed the sheet, not the event');
});

// What must hold in any full screen: the player is what fills the screen,
// with the video, its overlay canvas and the controls inside, and the boxes
// are still on their subjects.
async function fullScreenHolds(page, points, where) {
	const state = await page.evaluate(() => {
		const root = document.querySelector('[data-player]'), box = root.getBoundingClientRect();
		const canvas = root.querySelector('.stage canvas'), video = root.querySelector('.stage video');
		return {
			covers: box.left <= 0 && box.top <= 0 && box.right >= innerWidth && box.bottom >= innerHeight,
			canvas: !!canvas && root.contains(canvas), video: !!video && !video.controls, controls: !!root.querySelector('.controls .playbtn'),
			stage: root.querySelector('.stage').getBoundingClientRect().height, screen: innerHeight,
			controlsVisible: root.querySelector('.controls').getBoundingClientRect().bottom <= innerHeight + 1
		};
	});
	assert.deepEqual([state.covers, state.canvas, state.video, state.controls, state.controlsVisible], [true, true, true, true, true], where);
	assert.ok(state.stage > state.screen * 0.4, `${where}: the picture has most of the screen`);
	assert.ok(await painted(page), `${where}: the overlay is drawn`);
	await mustAlign(page, points, VIOLET, where);
}

test('full screen takes the whole player along: the overlay and the controls stay', async t => {
	const {page} = await open(t, ids.ARRIVAL);
	await ready(page);
	await boxesOnly(page);
	const own = player(page), points = track(ids.ARRIVAL, 'p3');
	await seek(page, 3.4);
	await button(own, 'Full screen').click();
	await page.waitForFunction(() => !!document.fullscreenElement);
	// The player is the full-screen element, never the bare video.
	assert.deepEqual(await page.evaluate(() => {
		const element = document.fullscreenElement;
		return [element.matches('[data-player]'), element.tagName, element.dataset.full, element.contains(document.querySelector('.stage canvas')), !!element.querySelector('video')];
	}), [true, 'DIV', 'screen', true, true]);
	await frames(page);
	await fullScreenHolds(page, points, 'full screen');
	assert.equal(await pressed(own, 'Full screen'), true);
	// The controls work in full screen: a layer off and on, another moment, zoom.
	await button(own, 'Boxes').click();
	await frames(page);
	assert.equal(await painted(page), false);
	await button(own, 'Boxes').click();
	await seek(page, 3.8);
	await fullScreenHolds(page, points, 'full screen, another moment');
	await button(own, 'Zoom in').click();
	await button(own, 'Zoom in').click();
	await frames(page);
	await fullScreenHolds(page, points, 'full screen, 2×');
	await button(own, 'Whole').click();
	await button(own, 'Zoom out').click();
	await button(own, 'Zoom out').click();
	await frames(page);
	await fullScreenHolds(page, points, 'full screen, the whole picture');
	// Leaving it by the button, and by the browser's own way out (Esc).
	await button(own, 'Full screen').click();
	await page.waitForFunction(() => !document.fullscreenElement && !document.querySelector('[data-player]').dataset.full);
	await frames(page);
	await mustAlign(page, points, VIOLET, 'back in the page');
	await button(own, 'Full screen').click();
	await page.waitForFunction(() => !!document.fullscreenElement);
	await page.evaluate(() => document.exitFullscreen());
	await page.waitForFunction(() => !document.querySelector('[data-player]').dataset.full);
	assert.equal(await pressed(own, 'Full screen'), false);
});

// A browser that can only put a bare video in full screen (an iPhone), and
// one that refuses the request.
const NO_FULL_SCREEN = () => {
	delete Element.prototype.requestFullscreen;
	delete Element.prototype.webkitRequestFullscreen;
	Object.defineProperty(Document.prototype, 'fullscreenEnabled', {get: () => false});
};
const REFUSED_FULL_SCREEN = () => { Element.prototype.requestFullscreen = () => Promise.reject(new TypeError('not allowed')); };

for (const [name, script] of [['cannot put an element in full screen', NO_FULL_SCREEN], ['refuses full screen', REFUSED_FULL_SCREEN]]) {
	test(`where the browser ${name}, the player expands over the page with its overlay`, async t => {
		const {page, event} = await open(t, ids.ARRIVAL, {width: 390, height: 844, options: {hasTouch: true}, script});
		await ready(page);
		await boxesOnly(page);
		const own = player(page), points = track(ids.ARRIVAL, 'p3');
		await seek(page, 3.4);
		await button(own, 'Full screen').click();
		await page.waitForFunction(() => document.querySelector('[data-player]').dataset.full === 'page');
		// Never the video's own full screen.
		assert.equal(await page.evaluate(() => !!document.fullscreenElement || !!document.querySelector('video').webkitDisplayingFullscreen), false);
		assert.equal(await page.evaluate(() => document.querySelector('[data-player]').parentElement === document.body), true, 'above everything in the page');
		await frames(page);
		await fullScreenHolds(page, points, 'expanded over the page');
		// The moment is kept, and the player can be used as before.
		assert.ok(Math.abs(await now(page) - 3.4) < 0.05);
		await button(own, 'Play').click();
		await button(own, 'Pause').click();
		await seek(page, 3.6);
		// The phone is turned on its side.
		await page.setViewportSize({width: 844, height: 390});
		await frames(page);
		await fullScreenHolds(page, points, 'expanded, on its side');
		await button(own, 'Zoom in').click();
		await frames(page);
		await fullScreenHolds(page, points, 'expanded, on its side, 1.5×');
		await page.setViewportSize({width: 390, height: 844});
		// Esc, or the same button, puts it back where it was.
		await page.keyboard.press('Escape');
		await page.waitForFunction(() => !document.querySelector('[data-player]').dataset.full);
		assert.equal(await page.evaluate(() => document.querySelector('[data-player]').parentElement.className.includes('slot') && !!document.querySelector('[data-open-event] [data-player]')), true);
		await frames(page);
		await mustAlign(page, points, VIOLET, 'back in the page');
		await button(own, 'Full screen').click();
		await page.waitForFunction(() => document.querySelector('[data-player]').dataset.full === 'page');
		await button(own, 'Full screen').click();
		await page.waitForFunction(() => !document.querySelector('[data-player]').dataset.full);
		// Closing the event while expanded leaves nothing behind.
		await button(own, 'Full screen').click();
		await page.waitForFunction(() => document.querySelector('[data-player]').dataset.full === 'page');
		await page.goBack().catch(() => {});
		await page.goto(`${origin}/cameras`);
		await event.waitFor({state: 'detached'});
		assert.equal(await page.locator('[data-player]').count(), 0);
	});
}

test('on a phone the event is one pane with the player first, and it can be watched with a finger', async t => {
	const {page, event} = await open(t, ids.ARRIVAL, {width: 390, height: 844, options: {hasTouch: true}});
	await ready(page);
	const own = player(page), stage = own.locator('.stage'), video = own.locator('video');
	assert.equal(await page.evaluate(() => { const main = document.querySelector('main'); return main.scrollWidth > main.clientWidth; }), false, 'nothing is wider than the phone');
	assert.equal(await own.getAttribute('data-player'), '');
	// The picture is on the first screen, filled to its height and following the subject.
	const frame = await rect(stage);
	assert.ok(frame.bottom <= 844 && frame.height >= 200, `the picture is on the first screen (${frame.top} to ${frame.bottom})`);
	assert.deepEqual([await pressed(own, 'Fill'), await pressed(own, 'Follow')], [true, true]);
	await own.locator('.navi').waitFor();
	await boxesOnly(page);
	await seek(page, 3.4);
	const found = await mustAlign(page, track(ids.ARRIVAL, 'p3'), VIOLET, 'phone, fill and follow');
	assert.ok(found.centre[0] > 20 && found.centre[0] < found.centre[1] - 20, 'the subject is in the viewport');

	// Everything that is pressed is 44 px high.
	const tall = async (locator, name) => {
		const box = await locator.first().boundingBox();
		assert.ok(box && box.height >= 44, `${name} is a 44 px target (${box?.height})`);
	};
	for (const name of ['Events', 'Previous event', 'Next event', 'More actions', 'Delete', 'Why?', 'Right', 'Wrong']) await tall(button(event, name), name);
	for (const name of ['Play', 'Full screen', 'Follow', 'Whole', 'Fill', 'Boxes', 'Paths', 'Zones', 'Playback speed, 1×', 'Zoom in', 'Zoom out', 'Resident A']) await tall(button(own, name), name);
	await tall(own.getByRole('slider'), 'the scrub bar');
	for (const name of ['Show from 0:01', 'Who is this?', 'Play the gap at 0:01']) await tall(button(event, name), name);
	await tall(event.getByRole('link', {name: 'Wrong? Fix the zones'}), 'Fix the zones');
	await tall(event.locator('summary'), 'Details');
	await button(event, 'Wrong').click();
	await tall(page.getByLabel('Note on this verdict'), 'the note');
	await tall(button(event, 'Remove my answer'), 'Remove my answer');
	// The event's own bar stays at the top while its cards are read.
	assert.equal(await event.locator('> .bar').evaluate(el => getComputedStyle(el).position), 'sticky');
	await event.locator('[data-subject="s2"]').scrollIntoViewIfNeeded();
	await event.locator('.more-info').last().scrollIntoViewIfNeeded();
	const bar = await rect(event.locator('> .bar'));
	assert.ok(bar.top >= 0 && bar.top < 120, `the bar is still in sight (${bar.top})`);
	// The way back is named by what it shows, and there is one of it.
	await button(event, 'Events').scrollIntoViewIfNeeded();
	assert.equal((await button(event, 'Events').innerText()).trim(), 'Events');
	assert.equal(await button(event, 'Close').count(), 0);
	assert.equal(await page.getByRole('link', {name: 'Events', exact: true}).filter({visible: true}).count(), 0, 'no second back control above the view');

	// One finger moves the picture; two fingers zoom it.
	await stage.scrollIntoViewIfNeeded();
	await page.evaluate(() => document.querySelector('[data-open-event]').scrollIntoView({block: 'start'}));
	await frames(page);
	const touch = await page.context().newCDPSession(page);
	const at = await rect(stage), y = at.top + at.height * 0.3;
	const was = await rect(video);
	const fingers = (type, points) => touch.send('Input.dispatchTouchEvent', {type, touchPoints: points.map(([x, py], id) => ({x, y: py, id}))});
	await fingers('touchStart', [[at.left + 200, y]]);
	for (const dx of [10, 30, 50, 70]) await fingers('touchMove', [[at.left + 200 - dx, y]]);
	await fingers('touchEnd', []);
	await frames(page);
	const dragged = await rect(video);
	assert.ok(Math.abs(dragged.left - (was.left - 70)) < 2, `the picture followed the finger (${was.left} to ${dragged.left})`);
	assert.equal(await pressed(own, 'Follow'), false);
	await fingers('touchStart', [[at.left + 150, y], [at.left + 210, y]]);
	for (const spread of [20, 40, 60]) await fingers('touchMove', [[at.left + 150 - spread, y], [at.left + 210 + spread, y]]);
	await fingers('touchEnd', []);
	await frames(page);
	const zoom = parseFloat(await own.locator('.zoom .num').textContent());
	assert.ok(zoom >= 2, `two fingers zoomed in (${zoom}×)`);
	assert.ok(Math.abs((await rect(video)).height - at.height * zoom) < 1.5);
	assert.ok(Math.abs((await rect(stage)).height - at.height) < 1, 'the viewport kept its size');
	await seek(page, 3.4);
	await button(own, 'Follow').click();
	await frames(page);
	await mustAlign(page, track(ids.ARRIVAL, 'p3'), VIOLET, 'phone, pinched and following');
	// The visit chain scrolls sideways rather than wrapping.
	await page.goto(`${origin}/cameras?event=${ids.YARD_NEXT}`);
	const chain = view(page, ids.YARD_NEXT).getByRole('navigation', {name: 'Linked events'});
	await chain.getByText('One visit, 3 events').waitFor();
	assert.deepEqual(await chain.evaluate(el => [getComputedStyle(el).overflowX, getComputedStyle(el).flexWrap]), ['auto', 'nowrap']);
	await tall(chain.locator('.hop'), 'a step of the visit');
});
