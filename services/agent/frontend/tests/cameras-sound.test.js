// Audio Test against an in-memory camera worker with a sound test. Invented
// cameras, sounds and captures only. Rebuild before running: the page is
// loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { cameraService, dashboard, origin, until } from './cameras-harness.js';
import * as data from './fixtures-cameras.js';

const {BARK, KNOCK, GLASS, LOUD, SHOUT, HORN} = data.heard;
const NEWEST_FIRST = [BARK, KNOCK, GLASS, LOUD, SHOUT, HORN];

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

const button = (scope, name) => scope.getByRole('button', {name, exact: true});
const toast = (page, text) => page.locator('.toast').getByText(text);
const capture = (page, id) => page.locator(`[data-capture="${id}"]`);
const shown = page => page.locator('[data-capture]').evaluateAll(list => list.map(el => el.dataset.capture));
/** A sound's line of the tally: captures, right, wrong, unmarked, right of marked. */
const tally = (page, name) => page.locator(`.tally [data-sound="${name}"] [role=cell]`).allTextContents();
const posts = (state, path) => state.writes.filter(write => write.path === path);
const lists = state => state.asked.filter(path => path.startsWith('sound/captures?') || path === 'sound/captures');
const overflow = page => page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
// The page looks at the worker again at once, as when its tab comes back to the front.
async function poll(page) {
	const answered = page.waitForResponse(response => /camera-events\/sound$/.test(response.url()));
	await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
	await answered;
}
const off = () => ({
	sound: {...structuredClone(data.sound), enabled: false, model: {loaded: false, path: '/models/yamnet.onnx', error: null},
		cameras: data.sound.cameras.map(({id, name}) => ({id, name, state: 'off', audio: null}))}
});
async function open(t, path = '/cameras/audio-test', {width, change = {}, options = {}} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'Asia/Tokyo', ...options});
	const state = await cameraService(page, change);
	await page.goto(origin + path);
	return {page, state};
}

test('Audio Test is the fifth Cameras view, and with the sound test off it says how to turn it on', async t => {
	const {page, state} = await open(t, '/cameras', {change: {...off(), captures: []}});
	const views = page.getByRole('navigation', {name: 'Camera views'}).getByRole('link');
	await views.first().waitFor();
	assert.deepEqual((await views.allTextContents()).map(text => text.replace(/\d+/g, '').trim()), ['Events', 'Live', 'Zones', 'Settings', 'Audio Test']);
	await views.last().click();
	await page.waitForURL(url => url.pathname === '/cameras/audio-test');
	await page.getByRole('heading', {name: 'The sound test is off'}).waitFor();
	await page.getByText('Set CAMERA_SOUND_TEST=1 in .env and run docker compose up -d camera to turn it on.', {exact: false}).waitFor();
	assert.equal(await views.last().getAttribute('aria-current'), 'page');
	await page.getByRole('region', {name: 'Sound test'}).getByText('Off', {exact: true}).waitFor();
	// Nothing is claimed about captures, and nothing is listed.
	assert.equal(await page.getByRole('heading', {name: 'Captures'}).count(), 0);
	assert.equal(await page.getByRole('heading', {name: 'Tally'}).count(), 0);
	assert.equal(await page.getByRole('list', {name: 'What each camera hears'}).count(), 0);
	assert.deepEqual(state.writes, []);
});

test('turned off again, the captures from before can still be reviewed', async t => {
	const {page} = await open(t, undefined, {change: off()});
	const test = page.getByRole('region', {name: 'Sound test'});
	await test.getByText('Off: nothing is listened to and no new clip is saved. Set CAMERA_SOUND_TEST=1 in .env and run docker compose up -d camera to turn it on. The captures below are from when it was on.').waitFor();
	await test.getByText('6 captures stored, about 11 MB. The newest 300 are kept.').waitFor();
	await until(() => shown(page), NEWEST_FIRST);
	assert.deepEqual(await tally(page, 'all'), ['6', '2', '2', '2', '50%']);
});

test('the state line, the tally and the captures: newest first, each with what was heard, how loud and what the model took it for', async t => {
	const {page, state} = await open(t);
	const test = page.getByRole('region', {name: 'Sound test'});
	await test.getByText('On', {exact: true}).waitFor();
	const hears = test.getByRole('list', {name: 'What each camera hears'}).getByRole('listitem');
	assert.deepEqual((await hears.allTextContents()).map(text => text.replace(/\s+/g, ' ').trim()), [
		'Front porch Level −38.2 dBFS, 2.8 dB over its floor of −41.0 dBFS Listening',
		'Back yard Level −44.6 dBFS, 1.5 dB under its floor of −43.1 dBFS Listening'
	]);
	await test.getByText('6 captures stored, about 11 MB. The newest 300 are kept. A sound is captured at a score of 50% or more that rises 6 dB over the floor.', {exact: false}).waitFor();

	// The tally: captures, right, wrong, unmarked, right of those marked.
	await until(() => shown(page), NEWEST_FIRST);
	assert.deepEqual(await page.getByRole('table', {name: 'Tally'}).getByRole('columnheader').allTextContents(), ['Sound', 'Captures', 'Right', 'Wrong', 'Unmarked', 'Right of marked']);
	assert.deepEqual(await page.getByRole('table', {name: 'Tally'}).getByRole('rowheader').allTextContents(),
		['Knock', 'Bark', 'Impact', 'Alarm', 'Horn', 'Shout', 'Scream', 'Breaking glass', 'Loud change', 'All captures']);
	assert.deepEqual(await tally(page, 'bark'), ['2', '1', '0', '1', '100%']);
	assert.deepEqual(await tally(page, 'glass_break'), ['1', '0', '1', '0', '0%']);
	assert.deepEqual(await tally(page, 'impact'), ['0', '0', '0', '0', '–']);
	assert.deepEqual(await tally(page, 'loud_change'), ['1', '0', '0', '1', '–']);
	assert.deepEqual(await tally(page, 'all'), ['6', '2', '2', '2', '50%']);

	// A capture: the camera, the home's time in a browser nine hours ahead, the sounds with their scores.
	const bark = capture(page, BARK);
	await bark.getByRole('heading', {name: 'Back yard Jan 12, 05:59:30'}).waitFor();
	assert.deepEqual(await bark.locator('.heard .tag').allTextContents(), ['Bark 83%']);
	await bark.getByText('20 s clip', {exact: true}).waitFor();
	const lines = bark.getByRole('list', {name: 'What was heard, and when in the clip'}).getByRole('listitem');
	assert.deepEqual((await lines.allTextContents()).map(text => text.replace(/\s+/g, ' ').trim()), [
		'0:10 Bark 83% · Level −31.2 dBFS, rise 14.3 dB over its floor of −45.5 dBFS Best guesses: Dog 83%, Bark 79%, Animal 74%, Domestic animals, pets 70%, Bow-wow 41%',
		'0:15 Bark 71% · Level −33.9 dBFS, rise 11.6 dB over its floor of −45.5 dBFS Best guesses: Dog 83%, Bark 79%, Animal 74%, Domestic animals, pets 70%, Bow-wow 41%'
	]);
	await bark.getByText('Was this right?').waitFor();
	// A wrong one shows what the sound was taken for, the interference and the owner's note.
	const glass = capture(page, GLASS);
	await glass.getByText('You said wrong').waitFor();
	await glass.getByText('Interference: wind').waitFor();
	await glass.getByText('Best guesses: Chime 61%, Wind chime 58%, Glass 57%, Shatter 55%, Tinkle 30%').waitFor();
	assert.equal(await glass.getByLabel(/^Note on /).inputValue(), 'A wind chime.');
	assert.equal(await button(glass, 'Wrong').getAttribute('aria-pressed'), 'true');
	assert.equal(await button(glass, 'Right').getAttribute('aria-pressed'), 'false');
	// Two sounds in one capture, a loud change without a score, a clip that ended early without its sound.
	assert.deepEqual(await capture(page, SHOUT).locator('.heard .tag').allTextContents(), ['Bark 90%', 'Shout 66%']);
	assert.deepEqual(await capture(page, LOUD).locator('.heard .tag').allTextContents(), ['Loud change']);
	await capture(page, LOUD).getByText('Interference: clipping').waitFor();
	await capture(page, HORN).getByText('14 s clip, cut short: the stream restarted').waitFor();
	await capture(page, HORN).getByText('This clip was saved without its sound.').waitFor();

	// The player: the picture of the detection as its poster, and nothing of a clip read before it is played.
	const player = bark.locator('video');
	assert.deepEqual(await player.evaluate(video => [video.controls, video.preload, new URL(video.poster).pathname, new URL(video.src).pathname]),
		[true, 'none', `/api/camera-events/sound/captures/${BARK}/thumb.jpg`, `/api/camera-events/sound/captures/${BARK}/clip.mp4`]);
	assert.equal(await capture(page, LOUD).locator('video').getAttribute('poster'), null, 'no picture was saved, no poster');
	assert.equal(state.reads.filter(path => path.endsWith('.mp4')).length, 0);
	assert.equal(await overflow(page), 0);
	assert.deepEqual(state.writes, []);
	assert.doesNotMatch(await page.locator('.cameras').innerText(), /undefined|null|NaN|Fluent|\bClear\b/);
});

test('a detection\'s button plays the clip from two seconds before it', async t => {
	const {page, state} = await open(t);
	const loud = capture(page, LOUD);
	await loud.getByRole('button', {name: 'Play from just before Loud change at 0:03'}).click();
	// The detection is 3 s into the clip.
	await page.waitForFunction(id => {
		const video = document.querySelector(`[data-capture="${id}"] video`);
		return !video.paused && video.currentTime >= 1 && video.currentTime < 3;
	}, LOUD);
	assert.deepEqual([...new Set(state.reads.filter(path => path.endsWith('.mp4')))], [`sound/captures/${LOUD}/clip.mp4`], 'only that clip was read');
	// Once it has its length, a press seeks at once.
	await loud.locator('video').evaluate(video => { video.pause(); video.currentTime = 4; });
	await loud.getByRole('button', {name: 'Play from just before Loud change at 0:03'}).click();
	await page.waitForFunction(id => { const video = document.querySelector(`[data-capture="${id}"] video`); return !video.paused && video.currentTime >= 1 && video.currentTime < 3; }, LOUD);
});

test('Right marks a capture and a second press clears it: the row and the tally change in place, and a playing clip plays on', async t => {
	const {page, state} = await open(t);
	await until(() => shown(page), NEWEST_FIRST);
	// A clip is playing further down.
	const playing = capture(page, LOUD).locator('video');
	await playing.evaluate(video => { video.loop = true; video.dataset.same = 'yes'; });
	await capture(page, LOUD).getByRole('button', {name: /^Play from just before/}).click();
	await page.waitForFunction(id => !document.querySelector(`[data-capture="${id}"] video`).paused, LOUD);
	const before = lists(state).length;

	const bark = capture(page, BARK);
	await button(bark, 'Right').click();
	await bark.getByText('You said right').waitFor();
	assert.equal(await button(bark, 'Right').getAttribute('aria-pressed'), 'true');
	assert.deepEqual(posts(state, `sound/captures/${BARK}/mark`).map(write => write.body), [{mark: 'right'}]);
	assert.deepEqual(await tally(page, 'bark'), ['2', '2', '0', '0', '100%']);
	assert.deepEqual(await tally(page, 'all'), ['6', '3', '2', '1', '60%']);
	assert.deepEqual(await shown(page), NEWEST_FIRST, 'no row moved');
	assert.equal(lists(state).length, before, 'the list was not read again for it');
	assert.deepEqual(await playing.evaluate(video => [video.paused, video.dataset.same]), [false, 'yes'], 'the clip plays on in the same player');

	// The next look at the worker reads what it stored: nothing moves then either.
	await poll(page);
	await until(() => lists(state).length, before + 1);
	assert.deepEqual(await shown(page), NEWEST_FIRST);
	assert.deepEqual(await playing.evaluate(video => [video.paused, video.dataset.same]), [false, 'yes']);

	// Pressed again, the mark is cleared.
	await button(bark, 'Right').click();
	await bark.getByText('Was this right?').waitFor();
	assert.equal(await button(bark, 'Right').getAttribute('aria-pressed'), 'false');
	assert.deepEqual(posts(state, `sound/captures/${BARK}/mark`).map(write => write.body), [{mark: 'right'}, {mark: null}]);
	assert.deepEqual(await tally(page, 'bark'), ['2', '1', '0', '1', '100%']);
	assert.deepEqual(await tally(page, 'all'), ['6', '2', '2', '2', '50%']);
	assert.equal(state.captures.find(row => row.id === BARK).mark, null);
	// Wrong, on one that was right, moves it over.
	await button(capture(page, KNOCK), 'Wrong').click();
	await capture(page, KNOCK).getByText('You said wrong').waitFor();
	assert.deepEqual(await tally(page, 'knock'), ['1', '0', '1', '0', '0%']);
	assert.deepEqual(posts(state, `sound/captures/${KNOCK}/mark`).map(write => write.body), [{mark: 'wrong'}]);

	// A refusal is said, and the row stays as it was.
	state.refuse[`POST sound/captures/${GLASS}/mark`] = {status: 500, detail: 'The disk is full'};
	await button(capture(page, GLASS), 'Right').click();
	await toast(page, 'The 22:10:40 Back yard capture of Jan 11 was not marked: The disk is full').waitFor();
	assert.equal(await button(capture(page, GLASS), 'Wrong').getAttribute('aria-pressed'), 'true');
});

test('the filters are in the address, go to the worker, and a capture marked under "Unmarked" stays where it is', async t => {
	const {page, state} = await open(t);
	await until(() => shown(page), NEWEST_FIRST);
	assert.deepEqual(await page.getByLabel('Sound', {exact: true}).locator('option').allTextContents(),
		['All sounds', 'Knock (1)', 'Bark (2)', 'Impact (0)', 'Alarm (0)', 'Horn (1)', 'Shout (1)', 'Scream (0)', 'Breaking glass (1)', 'Loud change (1)']);
	assert.deepEqual(await page.getByLabel('Camera', {exact: true}).locator('option').allTextContents(), ['All cameras', 'Front porch (3)', 'Back yard (3)']);
	assert.deepEqual(await page.getByLabel('Mark', {exact: true}).locator('option').allTextContents(), ['All marks', 'Unmarked (2)', 'Right (2)', 'Wrong (2)']);

	await page.getByLabel('Sound', {exact: true}).selectOption('bark');
	await page.waitForURL(url => url.search === '?class=bark');
	await until(() => shown(page), [BARK, SHOUT]);
	assert.equal(lists(state).at(-1), 'sound/captures?class=bark&limit=20');
	await page.getByRole('region', {name: 'Captures'}).getByText('2 of 6', {exact: true}).waitFor();
	assert.deepEqual(await tally(page, 'all'), ['6', '2', '2', '2', '50%'], 'the tally counts every capture, whatever the filters');

	// A second filter narrows it; one that leaves nothing says so and offers the way back.
	await page.getByLabel('Camera', {exact: true}).selectOption('porch');
	await page.waitForURL(url => url.search === '?camera=porch&class=bark');
	await page.getByRole('heading', {name: 'No capture matches these filters'}).waitFor();
	assert.equal(await page.locator('[data-capture]').count(), 0);
	await button(page.locator('.empty'), 'Clear the filters').click();
	await page.waitForURL(url => url.pathname === '/cameras/audio-test' && !url.search);
	await until(() => shown(page), NEWEST_FIRST);

	// Unmarked only. Marking one does not take it away, now or at the next look.
	await page.getByLabel('Mark', {exact: true}).selectOption('unmarked');
	await page.waitForURL(url => url.search === '?mark=unmarked');
	await until(() => shown(page), [BARK, LOUD]);
	await capture(page, BARK).getByLabel(/^Note on /).fill('The dog next door');
	await button(capture(page, BARK), 'Wrong').click();
	await capture(page, BARK).getByText('You said wrong').waitFor();
	const before = lists(state).length;
	await poll(page);
	await until(() => lists(state).length, before + 1);
	assert.equal(lists(state).at(-1), 'sound/captures?mark=unmarked&limit=20');
	assert.deepEqual(await shown(page), [BARK, LOUD]);
	assert.equal(await capture(page, BARK).getByLabel(/^Note on /).inputValue(), 'The dog next door', 'what was typed is still there');
	// A reload keeps the filter, and then the marked one is no longer under it.
	await page.reload();
	await until(() => shown(page), [LOUD]);
	assert.equal(await page.getByLabel('Mark', {exact: true}).inputValue(), 'unmarked');
	await page.getByRole('region', {name: 'Captures'}).getByText('1 of 6', {exact: true}).waitFor();
});

test('a note is saved by "Save note", and a new capture arrives without touching one that is being typed', async t => {
	const {page, state} = await open(t);
	await until(() => shown(page), NEWEST_FIRST);
	const bark = capture(page, BARK);
	assert.ok(await button(bark, 'Save note').isDisabled(), 'nothing to save yet');
	await bark.getByLabel(/^Note on /).fill('  The dog next door ');
	assert.ok(await button(bark, 'Save note').isEnabled());

	// Meanwhile the worker saves a capture, a camera gets louder and another loses its sound.
	const fresh = {...structuredClone(data.captures[1]), id: '20270112-061500-porch', at: '2027-01-12T06:15:00.000-08:00', mark: null, note: null};
	state.captures.push(fresh);
	state.sound.cameras = [
		{...state.sound.cameras[0], level_dbfs: -20.5, errors: 2, last_error: {at: '2027-01-12T06:14:02.000-08:00', error: 'capture: no key frame was held'}},
		{...state.sound.cameras[1], state: 'paused', paused_until: '2027-01-12T06:45:00.000-08:00'}
	];
	await poll(page);
	await until(() => shown(page), [fresh.id, ...NEWEST_FIRST]);
	assert.equal(await bark.getByLabel(/^Note on /).inputValue(), '  The dog next door ');
	const test = page.getByRole('region', {name: 'Sound test'});
	await test.getByText('Level −20.5 dBFS, 20.5 dB over its floor of −41.0 dBFS').waitFor();
	await test.getByText('2 problems since the worker started. The last, Jan 12, 06:14: capture: no key frame was held.').waitFor();
	await test.getByText('Paused until 06:45', {exact: true}).waitFor();
	await test.getByText('7 captures stored', {exact: false}).waitFor();
	assert.deepEqual(await tally(page, 'knock'), ['2', '1', '0', '1', '100%']);

	// Enter saves too. The worker trims it.
	await bark.getByLabel(/^Note on /).press('Enter');
	await until(() => posts(state, `sound/captures/${BARK}/mark`).map(write => write.body), [{note: 'The dog next door'}]);
	await until(() => button(bark, 'Save note').isDisabled(), true);
	assert.equal(state.captures.find(row => row.id === BARK).note, 'The dog next door');
	assert.equal(state.captures.find(row => row.id === BARK).mark, null, 'a note is no mark');
	// An emptied note is cleared.
	await capture(page, GLASS).getByLabel(/^Note on /).fill('');
	await button(capture(page, GLASS), 'Save note').click();
	await until(() => state.captures.find(row => row.id === GLASS).note, null);
	assert.deepEqual(posts(state, `sound/captures/${GLASS}/mark`).map(write => write.body), [{note: ''}]);
});

test('Delete asks first, and Delete all asks with what goes', async t => {
	const {page, state} = await open(t);
	await until(() => shown(page), NEWEST_FIRST);
	const knock = capture(page, KNOCK);
	await knock.getByRole('button', {name: 'Delete the 03:15:02 Front porch capture of Jan 12'}).click();
	const dialog = page.getByRole('dialog');
	await dialog.getByRole('heading', {name: 'Delete the 03:15:02 Front porch capture of Jan 12?'}).waitFor();
	await dialog.getByText('This is permanent. It cannot be undone.').waitFor();
	assert.equal(await page.evaluate(() => document.activeElement?.textContent.trim()), 'Cancel');
	await button(dialog, 'Cancel').click();
	await dialog.waitFor({state: 'detached'});
	assert.deepEqual(state.writes, [], 'cancelling writes nothing');
	assert.equal(await knock.count(), 1);

	await knock.getByRole('button', {name: /^Delete the/}).click();
	await button(page.getByRole('dialog'), 'Delete capture').click();
	await toast(page, 'The 03:15:02 Front porch capture of Jan 12 was deleted.').waitFor();
	await until(() => shown(page), NEWEST_FIRST.filter(id => id !== KNOCK));
	assert.deepEqual(state.writes.map(write => `${write.method} ${write.path}`), [`DELETE sound/captures/${KNOCK}`]);
	assert.deepEqual(await tally(page, 'knock'), ['0', '0', '0', '0', '–']);
	assert.deepEqual(await tally(page, 'all'), ['5', '1', '2', '2', '33%']);
	await page.getByRole('region', {name: 'Captures'}).locator('.panel-head .tag').getByText('5', {exact: true}).waitFor();

	await page.getByRole('region', {name: 'Sound test'}).getByText('5 captures stored, about 9 MB.', {exact: false}).waitFor();

	// All of them: the question says how many, how much and how they were marked.
	await button(page, 'Delete all').click();
	const all = page.getByRole('dialog');
	await all.getByRole('heading', {name: 'Delete all 5 captures?'}).waitFor();
	await all.getByText('Their clips, pictures, marks and notes are removed now, and the tally starts again.').waitFor();
	assert.deepEqual((await all.locator('.facts li').allTextContents()).map(text => text.trim()), ['Clips and picturesabout 9 MB', 'Marked right1', 'Marked wrong2', 'Unmarked2']);
	await button(all, 'Cancel').click();
	assert.equal(state.writes.length, 1);
	await button(page, 'Delete all').click();
	await button(page.getByRole('dialog'), 'Delete 5 captures').click();
	await toast(page, '5 captures deleted.').waitFor();
	await page.getByRole('heading', {name: 'Nothing captured yet'}).waitFor();
	assert.deepEqual(state.writes.map(write => `${write.method} ${write.path}`), [`DELETE sound/captures/${KNOCK}`, 'DELETE sound/captures']);
	assert.deepEqual(state.captures, []);
	assert.equal(await page.getByRole('heading', {name: 'Tally'}).count(), 0);
	assert.equal(await button(page, 'Delete all').count(), 0);
	await page.getByRole('region', {name: 'Sound test'}).getByText('No captures stored. The newest 300 are kept.', {exact: false}).waitFor();
});

test('"Load more" reads older captures from the worker\'s cursor, twenty at a time', async t => {
	const every = [...structuredClone(data.captures), ...data.heardCrowd(45)];
	const ids = every.map(row => row.id).sort().reverse();
	const {page, state} = await open(t, undefined, {change: {captures: every}});
	await until(() => shown(page), ids.slice(0, 20));
	await page.getByText('20 of 51 shown, the newest first.').waitFor();
	assert.deepEqual(await tally(page, 'bark'), ['47', '1', '0', '46', '100%'], 'the tally is of all of them');
	await button(page, 'Load more').click();
	await until(() => shown(page), ids.slice(0, 40));
	assert.equal(lists(state).at(-1), `sound/captures?limit=20&before=${ids[19]}`);
	// A look at the worker in between reads as many as are held, and keeps the place.
	state.captures = state.captures.map(row => (row.id === ids[2] ? {...row, note: 'Changed elsewhere.'} : row));
	const before = lists(state).length;
	await poll(page);
	await until(() => lists(state).length, before + 1);
	assert.equal(lists(state).at(-1), 'sound/captures?limit=40');
	await until(() => capture(page, ids[2]).getByLabel(/^Note on /).inputValue(), 'Changed elsewhere.');
	await button(page, 'Load more').click();
	await until(() => shown(page), ids);
	assert.equal(lists(state).at(-1), `sound/captures?limit=20&before=${ids[39]}`);
	assert.equal(await button(page, 'Load more').count(), 0, 'that was all');
});

test('nothing captured yet, a worker that does not answer and a worker without the sound test each say so', async t => {
	const empty = await open(t, undefined, {change: {captures: []}});
	await empty.page.getByRole('heading', {name: 'Nothing captured yet'}).waitFor();
	await empty.page.getByText('A clip appears here when a camera hears one of the sounds it listens for.').waitFor();
	await empty.page.getByRole('list', {name: 'What each camera hears'}).getByRole('listitem').first().waitFor();
	assert.equal(await empty.page.getByLabel('Sound', {exact: true}).count(), 0, 'nothing to filter');

	const down = await open(t, undefined, {change: {down: true}});
	await down.page.getByText('The camera worker is not answering.').waitFor();
	await down.page.getByRole('heading', {name: 'No captures to show'}).waitFor();
	assert.equal(await down.page.getByText(/sound test is off|Nothing captured/).count(), 0, 'it claims nothing');

	const old = await open(t, undefined, {change: {sound: null}});
	await old.page.getByRole('heading', {name: 'The sound test could not be read'}).waitFor();
	await old.page.getByText('The camera worker answered: Not Found').waitFor();
	// It is asked again with the button, and shown once it answers.
	old.state.sound = structuredClone(data.sound);
	await button(old.page, 'Try again').click();
	await until(() => shown(old.page), NEWEST_FIRST);

	// An address with a sound the worker does not know: its reason, and the way back.
	const odd = await open(t, '/cameras/audio-test?class=door_slam');
	await odd.page.getByRole('alert').getByText(/^The captures could not be read: class is one of knock, bark/).waitFor();
	await button(odd.page, 'Clear the filters').click();
	await until(() => shown(odd.page), NEWEST_FIRST);
	assert.equal(await odd.page.getByRole('alert').count(), 0);

	// The model missing is said where the cameras are.
	const bare = await open(t, undefined, {change: {sound: {...structuredClone(data.sound), model: {loaded: false, path: '/models/yamnet.onnx', error: 'FileNotFoundError: /models/yamnet.onnx'}}}});
	await bare.page.getByRole('alert').getByText('The sound model is not loaded, so nothing is detected: FileNotFoundError: /models/yamnet.onnx').waitFor();
	await bare.page.getByText('On, without its model', {exact: true}).waitFor();
});

test('Audio Test on a phone: nothing wider than the page, 44 px targets, the tally with its numbers named', async t => {
	const {page} = await open(t, undefined, {width: 390, options: {hasTouch: true}});
	await until(() => shown(page), NEWEST_FIRST);
	assert.equal(await overflow(page), 0);
	const wide = await page.evaluate(() => [...document.querySelectorAll('.cameras *')].filter(el => el.getBoundingClientRect().right > innerWidth + 1).map(el => el.className).slice(0, 5));
	assert.deepEqual(wide, [], 'nothing reaches past the right edge');
	const bark = capture(page, BARK);
	const controls = [
		button(bark, 'Right'), button(bark, 'Wrong'), bark.getByRole('button', {name: /^Delete the/}), bark.getByRole('button', {name: /^Play from/}).first(),
		button(bark, 'Save note'), bark.getByLabel(/^Note on /), page.getByLabel('Sound', {exact: true}), button(page, 'Delete all'),
		page.getByRole('navigation', {name: 'Camera views'}).getByRole('link', {name: 'Audio Test'})
	];
	for (const control of controls) {
		const box = await control.boundingBox();
		assert.ok(box.height >= 44 && box.width >= 44, `${await control.evaluate(el => el.textContent.trim() || el.getAttribute('aria-label'))} is a 44 px target`);
	}
	// The five views fit: no name is cut off.
	const cut = await page.locator('.sub-nav a').evaluateAll(list => list.filter(a => a.scrollWidth > a.clientWidth || a.scrollHeight > a.clientHeight).map(a => a.textContent.trim()));
	assert.deepEqual(cut, []);
	// Each number of the tally has its name over it, and the headings are still read out.
	assert.equal(await page.locator('.tally [data-sound="bark"] [role=cell]').first().evaluate(el => getComputedStyle(el, '::before').content), '"Captures"');
	assert.equal(await page.getByRole('table', {name: 'Tally'}).getByRole('columnheader').count(), 6);
	// A field under 16 px makes an iPhone zoom the page when it is tapped.
	assert.ok(await bark.getByLabel(/^Note on /).evaluate(el => parseFloat(getComputedStyle(el).fontSize)) >= 16);
});
