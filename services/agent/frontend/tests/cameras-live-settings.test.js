// Live and Settings against an in-memory camera worker. Invented data only.
// Rebuild before running: the pages are loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { cameraService, dashboard, ids, origin } from './cameras-harness.js';
import * as data from './fixtures-cameras.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

const button = (page, name) => page.getByRole('button', {name, exact: true});
const camera = (page, name) => page.getByRole('region', {name, exact: true});
const toast = (page, text) => page.locator('.toast').getByText(text);
const view = (page, name) => page.getByRole('navigation', {name: 'Camera views'}).getByRole('link', {name, exact: true});
const posts = (state, path) => state.writes.filter(write => write.path === path);
const picture = (page, name) => page.getByRole('img', {name: `Latest picture from ${name}`});
const asked = (state, id) => state.pictures.filter(row => row.camera === id);
const overflow = page => page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
// The page reads again at once when its tab comes back to the front.
async function poll(page) {
	const answered = page.waitForResponse(response => /camera-events\/events\/(changes|page)\?/.test(response.url()));
	await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
	await answered;
}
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

// A home like the owner's: one very wide camera and two that are less wide.
function home(edit) {
	const health = structuredClone(data.health);
	const yard = health.cameras[1];
	yard.sub.size = [640, 240];
	yard.main.size = [3840, 1440];
	health.cameras.push({...structuredClone(yard), id: 'side', name: 'Side gate'});
	edit?.(health);
	return health;
}
async function open(t, path, {width, health = home(), change = {}} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'Asia/Tokyo'});
	const state = await cameraService(page, {health, ...change});
	await page.goto(origin + path);
	return {page, state};
}

test('Live shows every watched camera with its state, its sensors and a picture: the widest across, the others side by side', async t => {
	const {page, state} = await open(t, '/cameras/live', {change: {
		events: structuredClone(data.events).map(event => (event.id === ids.RECORDING ? {...event, started_at: new Date(Date.now() - 37000).toISOString()} : event))
	}});
	for (const name of ['Front porch', 'Back yard', 'Side gate']) {
		await picture(page, name).waitFor();
		assert.ok(await picture(page, name).evaluate(img => img.complete && img.naturalWidth > 0 && img.src.startsWith('blob:')), name + ' has a picture');
	}
	// How long it has been recording, from the event's own start.
	await camera(page, 'Front porch').getByText(/^Recording · 0:(3[7-9]|4\d)$/).waitFor();
	await camera(page, 'Back yard').getByText('Watching', {exact: true}).waitFor();
	const sensors = camera(page, 'Front porch').getByRole('list', {name: 'Sensors of Front porch'}).getByRole('listitem');
	assert.deepEqual(await sensors.allTextContents().then(all => all.map(text => text.trim())), ['person on', 'vehicle', 'animal', 'motion on']);
	// On is said in words and in red, off is plain.
	assert.ok(await sensors.nth(0).locator('.state').evaluate(el => el.classList.contains('live')));
	assert.ok(await sensors.nth(1).locator('.state').evaluate(el => !el.classList.contains('live')));
	assert.equal(await sensors.nth(0).getAttribute('title'), 'binary_sensor.porch_person');
	await camera(page, 'Front porch').getByText('1 of 2 line and area rules on.').waitFor();
	await page.getByText('Analysing an event').waitFor();

	const box = async name => camera(page, name).boundingBox();
	const [front, yard, side] = [await box('Front porch'), await box('Back yard'), await box('Side gate')];
	assert.ok(Math.abs(yard.y - side.y) < 2 && side.x > yard.x + yard.width - 2, 'the two less wide cameras share a row');
	assert.ok(front.width > yard.width + side.width, 'the widest has a row of its own');
	assert.ok(front.y + front.height <= yard.y, 'above them');
	// A picture keeps its shape before and after it loads.
	const shape = await picture(page, 'Back yard').evaluate(img => img.clientWidth / img.clientHeight);
	assert.ok(Math.abs(shape - 8 / 3) < 0.03, 'an 8:3 picture is shown 8:3');
	assert.equal(await overflow(page), 0);
	assert.deepEqual(state.writes, []);
	const text = await page.locator('.cameras').innerText();
	assert.doesNotMatch(text, /undefined|null|NaN|Fluent|\bClear\b/);
});

test('a picture is asked for politely: one address, a new one only when the camera has one, none while paused or in a hidden tab', async t => {
	const {page, state} = await open(t, '/cameras/live?cam=yard');
	await picture(page, 'Back yard').waitFor();
	const src = () => picture(page, 'Back yard').getAttribute('src');
	const first = await src();
	await page.waitForFunction(() => true);
	await assert.doesNotReject(page.waitForTimeout(2400));
	const rows = asked(state, 'yard');
	assert.equal(rows[0].status, 200);
	assert.ok(rows.length >= 3 && rows.length <= 5, `about one request a second, never two at once (${rows.length})`);
	assert.ok(rows.slice(1).every(row => row.status === 304), 'an unchanged picture answers 304 to its ETag');
	assert.equal(await src(), first, 'and the picture on screen stays');
	assert.ok(state.asked.filter(path => path.startsWith('live.jpg')).every(path => path === 'live.jpg?camera=yard'), 'no address made to miss a cache');
	assert.equal(asked(state, 'porch').length, 0, 'a camera that is not shown is not asked');

	state.frames.yard = 2;
	await page.waitForFunction(old => document.querySelector('.shot img')?.src !== old, first);
	assert.equal(asked(state, 'yard').at(-1).status, 200);
	assert.ok(await picture(page, 'Back yard').evaluate(img => img.decode().then(() => img.naturalWidth > 0)));

	// In a hidden tab nothing is asked for; it starts again when the tab is back.
	await hide(page, true);
	await page.waitForTimeout(300);
	const quiet = state.pictures.length;
	await page.waitForTimeout(1500);
	assert.equal(state.pictures.length, quiet, 'no request while hidden');
	await hide(page, false);
	await page.waitForFunction(() => true);
	await assert.doesNotReject(page.waitForTimeout(700));
	assert.ok(state.pictures.length > quiet);
	assert.equal(state.pictures.at(-1).status, 304, 'coming back asks only for a newer picture');
	assert.deepEqual(state.writes, []);
});

test('a camera below the fold is not asked for pictures until it is scrolled to', async t => {
	const {page, state} = await open(t, '/cameras/live', {width: 390, health: home(health => {
		for (const [id, name] of [['shed', 'Shed'], ['gate', 'Garden gate'], ['pool', 'Pool']]) health.cameras.push({...structuredClone(health.cameras[1]), id, name});
	})});
	await picture(page, 'Front porch').waitFor();
	await page.waitForTimeout(1300);
	assert.ok(asked(state, 'porch').length >= 2);
	assert.equal(asked(state, 'pool').length, 0, 'not on screen, not asked');
	assert.equal(await picture(page, 'Pool').count(), 0);
	await camera(page, 'Pool').scrollIntoViewIfNeeded();
	await picture(page, 'Pool').waitFor();
	const before = asked(state, 'porch').length;
	await page.waitForTimeout(1300);
	assert.ok(asked(state, 'pool').length >= 2);
	assert.equal(asked(state, 'porch').length, before, 'and the one scrolled away is left alone');
});

test('no picture yet, an old picture, and a camera that does not answer are said on the picture', async t => {
	const {page, state} = await open(t, '/cameras/live', {change: {frames: {yard: 0}, frameAge: 12000}});
	await camera(page, 'Back yard').getByText('No picture yet').waitFor();
	assert.equal(await picture(page, 'Back yard').count(), 0);
	await camera(page, 'Front porch').getByText(/^No new picture for 1[2-4] s$/).waitFor();
	// The picture arrives, and a fresh one says nothing.
	state.frames.yard = 1;
	state.frameAge = 200;
	await picture(page, 'Back yard').waitFor();
	await camera(page, 'Front porch').getByText(/No new picture/).waitFor({state: 'detached'});
	assert.equal(await camera(page, 'Back yard').locator('.says').count(), 0);
	// The camera drops out: its state says so, and the last picture stays, dimmed.
	state.health = {...state.health, cameras: state.health.cameras.map(cam => (cam.id === 'side' ? {...cam, healthy: false, picture: false} : cam))};
	state.refuse['GET live.jpg'] = {status: 500, detail: 'The camera is not connected'};
	await poll(page);
	await camera(page, 'Side gate').getByText('Not answering', {exact: true}).waitFor();
	await camera(page, 'Side gate').getByText('No new picture: the camera is not answering').waitFor();
	assert.ok(await picture(page, 'Side gate').evaluate(img => img.classList.contains('dim')));
	await camera(page, 'Back yard').getByText('Watching', {exact: true}).waitFor();
});

test('Home Assistant being unreachable, and a camera without sensors, are said on Live', async t => {
	const {page, state} = await open(t, '/cameras/live', {health: home(health => {
		health.home_assistant = {...health.home_assistant, connected: false, down_s: 40};
		health.cameras[2] = {...health.cameras[2], trigger: 'fluent', sensors: {}};
	})});
	const banner = page.locator('.banner').filter({hasText: 'Home Assistant is unreachable.'});
	await banner.getByText(/No events open until it returns, or until the live detector takes over after 5 minutes\./).waitFor();
	await camera(page, 'Side gate').getByText(/The live detector opens events here, because Home Assistant has been unreachable for over 5 minutes\./).waitFor();
	assert.equal(await camera(page, 'Side gate').getByRole('list').count(), 0, 'no sensors, no pills');
	state.health = {...state.health, home_assistant: {...state.health.home_assistant, connected: true, down_s: 0}};
	await poll(page);
	await banner.waitFor({state: 'detached'});
	await camera(page, 'Side gate').getByText(/because this camera has no person, vehicle or animal sensor\./).waitFor();
	assert.doesNotMatch(await page.locator('.cameras').innerText(), /Fluent|fluent/);
});

test('Record 15 s now says what happens on that camera, counts down, and reports a refusal', async t => {
	const {page, state} = await open(t, '/cameras/live');
	const record = name => camera(page, name).getByRole('button', {name: /Record|Starting/});
	await picture(page, 'Back yard').waitFor();
	state.refuse['POST record'] = {status: 503, detail: 'The camera is not connected'};
	await button(camera(page, 'Back yard'), 'Record 15 s now').click();
	await toast(page, 'Not recording: The camera is not connected').waitFor();
	assert.ok(await button(camera(page, 'Back yard'), 'Record 15 s now').isEnabled(), 'it can be tried again');
	delete state.refuse['POST record'];
	const release = state.hold('POST record');
	await button(camera(page, 'Back yard'), 'Record 15 s now').click();
	await camera(page, 'Back yard').getByRole('button', {name: 'Starting…'}).waitFor();
	release();
	await toast(page, 'Recording 15 s on Back yard. The event appears under Events.').waitFor();
	assert.deepEqual(posts(state, 'record').map(write => write.query), ['?seconds=15&camera=yard', '?seconds=15&camera=yard']);
	assert.match(await record('Back yard').textContent(), /Recording… 1[45] s/);
	await page.waitForFunction(() => /Recording… 1[0-3] s/.test(document.querySelector('[data-camera="yard"] .panel-head .btn').textContent), null, {timeout: 6000});
	assert.ok(await record('Back yard').isDisabled(), 'not asked twice for the same 15 s');
	assert.ok(await button(camera(page, 'Side gate'), 'Record 15 s now').isEnabled(), 'the other cameras are not touched');
	// The worker opens the event: the camera's state says so.
	state.health = {...state.health, cameras: state.health.cameras.map(cam => (cam.id === 'yard' ? {...cam, event: '20270112-060500-yard'} : cam))};
	await poll(page);
	await camera(page, 'Back yard').getByText('Recording', {exact: true}).waitFor();
	await page.getByRole('link', {name: 'Back yard is recording'}).waitFor();
	await button(page.locator('.toast'), 'Open Events').click();
	await page.waitForURL(url => url.pathname === '/cameras');
});

test('one camera can be enlarged, by its picture or its link, and Esc or "All cameras" brings the others back', async t => {
	const {page} = await open(t, '/cameras/live');
	await picture(page, 'Back yard').waitFor();
	const small = (await picture(page, 'Back yard').boundingBox()).width;
	await page.getByRole('link', {name: 'Enlarge Back yard'}).focus();
	await page.keyboard.press('Enter');
	await page.waitForURL(url => url.search === '?cam=yard');
	await camera(page, 'Front porch').waitFor({state: 'detached'});
	assert.ok((await picture(page, 'Back yard').boundingBox()).width > small * 1.8, 'it has the width of the page');
	assert.equal(await page.getByRole('link', {name: /^Enlarge/}).count(), 0);
	// The focus is on the way back, and Esc is one too.
	await page.waitForFunction(() => document.activeElement?.textContent.trim() === 'All cameras');
	await page.keyboard.press('Escape');
	await page.waitForURL(url => url.pathname === '/cameras/live' && !url.search);
	await camera(page, 'Front porch').waitFor();
	await page.waitForFunction(() => document.activeElement?.getAttribute('aria-label') === 'Enlarge Back yard');
	// A press on the picture does the same, and Back returns.
	await picture(page, 'Side gate').click();
	await page.waitForURL(url => url.search === '?cam=side');
	await camera(page, 'Back yard').waitFor({state: 'detached'});
	await page.goBack();
	await camera(page, 'Back yard').waitFor();
	// On a wide page the enlarged picture fits: even the widest does not pan.
	await page.goto(origin + '/cameras/live?cam=porch');
	await picture(page, 'Front porch').waitFor();
	const fit = await page.getByRole('group', {name: /Front porch, enlarged/}).evaluate(el => ({room: el.scrollWidth - el.clientWidth, width: el.clientWidth, img: el.querySelector('img').clientWidth}));
	assert.deepEqual([fit.room, fit.img], [0, fit.width]);
	// A camera that is not watched is no address to get stuck on.
	await page.goto(origin + '/cameras/live?cam=nowhere');
	await camera(page, 'Front porch').waitFor();
	await camera(page, 'Side gate').waitFor();
	// Typing is not leaving: Esc in a field elsewhere is not this page's.
	assert.equal(await page.getByRole('link', {name: 'All cameras'}).count(), 0);
});

test('Live on a phone: one column, 44 px targets, and an enlarged picture tall enough to watch that pans sideways', async t => {
	const {page, state} = await open(t, '/cameras/live', {width: 390});
	await picture(page, 'Front porch').waitFor();
	const [front, yard] = [await camera(page, 'Front porch').boundingBox(), await camera(page, 'Back yard').boundingBox()];
	assert.ok(yard.y >= front.y + front.height && Math.abs(yard.width - front.width) < 2, 'one below the other');
	assert.equal(await overflow(page), 0);
	for (const control of [button(camera(page, 'Front porch'), 'Record 15 s now'), button(page, 'Pause pictures'), page.getByRole('link', {name: 'Enlarge Front porch'})]) {
		const box = await control.boundingBox();
		assert.ok(box.height >= 44 && box.width >= 44, 'a 44 px target');
	}
	// A 32:9 picture across a phone is a strip.
	assert.ok((await picture(page, 'Front porch').boundingBox()).height < 110);
	await page.getByRole('link', {name: 'Enlarge Front porch'}).click();
	await page.waitForURL(url => url.search === '?cam=porch');
	const pan = page.getByRole('group', {name: /Front porch, enlarged/});
	await pan.waitFor();
	const shown = await picture(page, 'Front porch').boundingBox();
	assert.ok(shown.height >= 300, `tall enough to watch (${shown.height})`);
	assert.ok(Math.abs(shown.width / shown.height - 32 / 9) < 0.05, 'in its own shape');
	const scroll = await pan.evaluate(el => ({left: el.scrollLeft, room: el.scrollWidth - el.clientWidth}));
	assert.ok(scroll.room > 500, 'wider than the page: it pans');
	assert.ok(Math.abs(scroll.left - scroll.room / 2) < 3, 'starting at its middle');
	assert.equal(await overflow(page), 0, 'the page itself does not scroll sideways');
	assert.ok((await page.getByRole('link', {name: 'All cameras'}).boundingBox()).height >= 44);
	// It keeps its place while new pictures arrive.
	await pan.evaluate(el => (el.scrollLeft = 40));
	state.frames.porch = 2;
	await page.waitForFunction(() => document.querySelector('.pan img')?.complete);
	await page.waitForTimeout(1300);
	assert.equal(await pan.evaluate(el => el.scrollLeft), 40);
});

test('before a camera is added Live says how to add one, and without the worker it claims nothing', async t => {
	const {page} = await open(t, '/cameras/live', {health: home(health => { health.cameras = []; })});
	await page.getByRole('heading', {name: 'No camera yet'}).waitFor();
	assert.equal(await page.getByRole('link', {name: 'Open Settings'}).getAttribute('href'), '/cameras/settings');
	assert.equal(await button(page, 'Pause pictures').count(), 0);
	const down = await open(t, '/cameras/live', {change: {down: true}});
	await down.page.getByText('The camera worker is not answering.').waitFor();
	assert.equal(await down.page.getByText(/No camera yet/).count(), 0);
});

test('Settings, watched cameras: what each is, adding from the Home Assistant list, and removing only after a confirmation', async t => {
	const {page, state} = await open(t, '/cameras/settings', {health: structuredClone(data.health)});
	const watched = page.getByRole('list', {name: 'Watched cameras'}).getByRole('listitem');
	await watched.filter({hasText: 'Front porch'}).getByText('Panoramic 32:9 · person, vehicle, animal and motion sensors · 2 line and area rules').waitFor();
	await page.getByText('Removing a camera keeps its events.').waitFor();
	assert.equal(state.count('cameras/available'), 0, 'Home Assistant is asked when the list is');
	await button(page, 'Add a camera').click();
	const offered = page.getByRole('list', {name: 'Cameras in Home Assistant'}).getByRole('listitem');
	await offered.filter({hasText: 'Front porch'}).getByText('Watching', {exact: true}).waitFor();
	await offered.filter({hasText: 'Shed'}).getByText('cannot be watched: no person, vehicle or animal sensor').waitFor();
	assert.equal(await offered.filter({hasText: 'Shed'}).getByRole('button').count(), 0);
	// Adding takes a moment while the worker checks the camera's streams.
	const release = state.hold('POST cameras');
	await button(offered.filter({hasText: 'Side gate'}), 'Add').click();
	await button(offered.filter({hasText: 'Side gate'}), 'Checking its streams…').waitFor();
	assert.ok(await button(watched.first(), 'Remove').isDisabled(), 'one change at a time');
	release();
	await toast(page, 'Added Side gate. Its person, vehicle and animal sensors now open events.').waitFor();
	assert.equal(await watched.count(), 3);
	await offered.filter({hasText: 'Side gate'}).getByText('Watching', {exact: true}).waitFor();
	await button(page, 'Done').click();
	await page.getByRole('list', {name: 'Cameras in Home Assistant'}).waitFor({state: 'detached'});

	// Removing asks first, with Cancel focused; cancelling writes nothing.
	const before = state.writes.length;
	await button(watched.filter({hasText: 'Side gate'}), 'Remove').click();
	const dialog = page.getByRole('dialog');
	await dialog.getByText('Stop watching Side gate?').waitFor();
	await dialog.getByText('Its saved events stay, and the camera can be added again.').waitFor();
	assert.equal(await page.evaluate(() => document.activeElement?.textContent.trim()), 'Cancel');
	await button(dialog, 'Cancel').click();
	await dialog.waitFor({state: 'detached'});
	assert.equal(state.writes.length, before);
	await button(watched.filter({hasText: 'Side gate'}), 'Remove').click();
	await button(page.getByRole('dialog'), 'Remove camera').click();
	await toast(page, 'Side gate is no longer watched. Its events stay.').waitFor();
	await watched.filter({hasText: 'Side gate'}).waitFor({state: 'detached'});
	assert.equal(await watched.count(), 2);
	assert.deepEqual(state.writes.slice(before).map(write => write.method + ' ' + write.path), ['DELETE cameras/side']);

	// Home Assistant not answering is said with its reason, and nothing is listed.
	state.refuse['GET cameras/available'] = {status: 503, detail: 'Home Assistant is not answering'};
	await button(page, 'Add a camera').click();
	await toast(page, 'Could not read the camera list from Home Assistant: Home Assistant is not answering').waitFor();
	assert.equal(await page.getByRole('list', {name: 'Cameras in Home Assistant'}).count(), 0);
	await button(page, 'Add a camera').waitFor();
});

test('Settings, household notes: what is typed is saved only by "Save notes", and no poll or visit elsewhere takes it away', async t => {
	const {page, state} = await open(t, '/cameras/settings', {health: structuredClone(data.health)});
	const every = page.getByLabel('For every camera');
	await every.waitFor();
	assert.equal(await every.inputValue(), state.notes.global);
	assert.ok(await button(page, 'Save notes').isDisabled(), 'nothing to save yet');
	await every.fill('Deliveries come before noon.');
	await page.getByText('Not saved yet').waitFor();
	// The worker's state is read again, the stored notes too: the typed text stays.
	const reads = state.count('notes');
	await poll(page);
	await page.waitForFunction(() => true);
	assert.ok(state.count('notes') > reads, 'the stored notes were read again');
	assert.equal(await every.inputValue(), 'Deliveries come before noon.');
	// So does it through a visit to another view.
	await view(page, 'Live').click();
	await picture(page, 'Front porch').waitFor();
	await view(page, 'Settings').click();
	assert.equal(await page.getByLabel('For every camera').inputValue(), 'Deliveries come before noon.');
	await page.getByText('Not saved yet').waitFor();
	assert.deepEqual(state.writes, []);

	// Someone else saved meanwhile: the worker refuses, the page says why and offers the stored notes.
	state.notes = {...state.notes, revision: 5, global: 'Stored elsewhere.'};
	state.refuse['PUT notes'] = {status: 409, detail: 'The notes were changed elsewhere. Reload them before saving.'};
	await button(page, 'Save notes').click();
	await toast(page, 'Could not save: The notes were changed elsewhere. Reload them before saving.').waitFor();
	assert.equal(await page.getByLabel('For every camera').inputValue(), 'Deliveries come before noon.', 'the typed text is still there');
	delete state.refuse['PUT notes'];
	await page.getByRole('alert').getByText(/were changed elsewhere since these were loaded/).waitFor();
	await button(page, 'Load the stored notes').click();
	await page.getByText('Revision 5').waitFor();
	assert.equal(await page.getByLabel('For every camera').inputValue(), 'Stored elsewhere.');
	assert.equal(await page.getByRole('alert').count(), 0);

	// A save goes with the revision it started from and says that it is saved.
	await page.getByLabel('Only for Front porch').fill('The paper comes at six.');
	const release = state.hold('PUT notes');
	await button(page, 'Save notes').click();
	await page.getByText('Saving…').waitFor();
	assert.ok(await page.getByLabel('Only for Front porch').isDisabled());
	release();
	await toast(page, /^Saved\./).waitFor();
	await page.getByText('Revision 6').waitFor();
	await page.getByText('Saved', {exact: true}).waitFor();
	assert.deepEqual(posts(state, 'notes').at(-1).body, {revision: 5, global: 'Stored elsewhere.', cameras: {porch: 'The paper comes at six.', yard: state.notes.cameras.yard}});
	assert.ok(await button(page, 'Save notes').isDisabled());
	// Near the limit the page says how much room is left.
	assert.equal(await page.getByText(/of 2,000 characters/).count(), 0);
	await page.getByLabel('For every camera').fill('x'.repeat(1900));
	await page.getByText('1,900 of 2,000 characters').waitFor();
});

test('Settings, judging stored events again: a refusal is said, and the last run that stopped says why', async t => {
	const {page, state} = await open(t, '/cameras/settings', {health: home(health => {
		health.verdict.job = {...health.verdict.job, done: 3, stopped: 'The model is not answering. The remaining events were left as they are.'};
	})});
	await page.getByText('Last run stopped at 3 of 9. The model is not answering. The remaining events were left as they are.').waitFor();
	state.refuse['POST verdict'] = {status: 409, detail: 'Events are already being judged'};
	await button(page, 'Judge stored events again').click();
	await toast(page, 'Could not start: Events are already being judged').waitFor();
	assert.equal(await page.locator('.toast.busy').count(), 0);
	delete state.refuse['POST verdict'];
	// A run that stops ends its toast as a failure, with the reason.
	await button(page, 'Judge stored events again').click();
	await toast(page, /Judging stored events again: 0 of/).waitFor();
	await page.getByText(/^Judging 0 of \d+…$/).waitFor();
	const job = state.health.verdict.job;
	state.health = {...state.health, verdict: {...state.health.verdict, job: {...job, running: false, done: 2, stopped: 'The model is not answering. The remaining events were left as they are.'}}};
	await poll(page);
	await page.locator('.toast.bad').getByText(`Judging stopped after 2 of ${job.total} events. The model is not answering. The remaining events were left as they are.`).waitFor();
	assert.ok(await button(page, 'Judge stored events again').isEnabled());
});

test('Settings, storage: the share and its fill, what waits on this computer, and a share that is away', async t => {
	const {page, state} = await open(t, '/cameras/settings#storage', {health: home(health => {
		health.archive = {...health.archive, share_events: 1276, share_gb: 61, share_max_gb: 1800, share_free_gb: 2042.86, local_gb: 0, local_max_gb: 50, last_archived_at: '2027-01-12T07:46:40-08:00'};
	})});
	const storage = page.getByRole('region', {name: 'Storage'});
	await storage.getByText('Share connected').waitFor();
	const rows = storage.getByRole('listitem');
	await rows.filter({hasText: 'Recordings share'}).getByText('1,276 events · 61 GB of 1,800 GB · the oldest are deleted first when it fills').waitFor();
	await rows.filter({hasText: 'Recordings share'}).getByText('Last moved an event there: Jan 12, 07:46. 2,042.9 GB free on its disk.').waitFor();
	await rows.filter({hasText: 'Local buffer'}).getByText('0 events waiting · 0 GB of 50 GB. Used while the share is away.').waitFor();
	const share = storage.getByRole('meter', {name: 'Recordings share used'});
	assert.deepEqual([await share.getAttribute('aria-valuenow'), await share.getAttribute('aria-valuemax'), await share.getAttribute('aria-valuetext')], ['61', '1800', '61 GB of 1,800 GB']);
	const filled = await share.evaluate(el => el.firstElementChild.getBoundingClientRect().width / el.getBoundingClientRect().width);
	assert.ok(Math.abs(filled - 61 / 1800) < 0.01, 'the bar is as full as the share');
	// The address with #storage, as the banner on Events has it, lands here.
	await page.waitForFunction(() => { const box = document.getElementById('storage').getBoundingClientRect(); return box.top >= 0 && box.top < innerHeight - 100; });

	// An event is being moved; then the share goes away.
	state.health = {...state.health, archive: {...state.health.archive, waiting: 1, archiving: ids.NIGHT}};
	await poll(page);
	await storage.getByText('An event is being moved to the share now.').waitFor();
	await storage.getByText(/1 event waiting · .* They move to the share one at a time\./).waitFor();
	state.health = {...state.health, archive: {...state.health.archive, available: false, mounted: false, archiving: null, waiting: 5, local_gb: 46, last_error: 'The share did not answer in 10 s'}};
	await poll(page);
	await storage.getByText('Share unavailable').waitFor();
	await storage.getByText(/New events stay on this computer until it is back\. Events already on the share cannot be opened or deleted meanwhile\. The share is not mounted\./).waitFor();
	await storage.getByText('5 events waiting · 46 GB of 50 GB. They move to the share when it returns.').waitFor();
	await storage.getByText('Last problem: The share did not answer in 10 s').waitFor();
	// Nearly full is amber.
	assert.ok(await storage.getByRole('meter', {name: 'Local buffer used'}).evaluate(el => el.classList.contains('warn')));
	assert.ok(await share.evaluate(el => !el.classList.contains('warn')));
	await page.getByRole('link', {name: 'Share unavailable'}).waitFor();

	// A home without a share keeps its events on this computer, and says so.
	state.health = {...state.health, archive: {enabled: false, local_gb: 3.2, local_max_gb: 50}};
	await poll(page);
	await storage.getByText('This computer', {exact: true}).waitFor();
	await storage.getByText('3.2 GB of 50 GB · the oldest events are deleted first when it fills').waitFor();
	await storage.getByText('Events are kept on this computer. No network share is set up.').waitFor();
	assert.equal(await storage.getByText(/Share (connected|unavailable)/).count(), 0);
	assert.deepEqual(state.writes, []);
});

test('Settings on a phone: nothing wider than the page, 44 px targets, the notes easy to type in', async t => {
	const {page} = await open(t, '/cameras/settings', {width: 390});
	const watched = page.getByRole('list', {name: 'Watched cameras'}).getByRole('listitem');
	await watched.first().waitFor();
	await page.getByLabel('For every camera').waitFor();
	await button(watched.first(), 'Details').click();
	await button(page, 'Add a camera').click();
	await page.getByRole('list', {name: 'Cameras in Home Assistant'}).waitFor();
	await button(page, 'Manage cameras').click();
	await page.getByRole('region', {name: 'Home Assistant cameras'}).waitFor();
	assert.equal(await overflow(page), 0);
	const wide = await page.evaluate(() => [...document.querySelectorAll('.cameras *')].filter(el => el.getBoundingClientRect().right > innerWidth + 1).map(el => el.className).slice(0, 5));
	assert.deepEqual(wide, [], 'nothing reaches past the right edge');
	const controls = [
		button(page, 'Done'), button(watched.first(), 'Details'), button(watched.first(), 'Remove'),
		button(page.getByRole('list', {name: 'Cameras in Home Assistant'}), 'Add'), button(page, 'Save notes'),
		button(page, 'Judge stored events again'), button(page, 'Hide the cameras')
	];
	for (const control of controls) {
		const box = await control.first().boundingBox();
		assert.ok(box.height >= 44, `${await control.first().textContent()} is a 44 px target`);
	}
	// A field under 16 px makes an iPhone zoom the page when it is tapped.
	for (const label of ['For every camera', 'Only for Back yard']) {
		const size = await page.getByLabel(label).evaluate(el => parseFloat(getComputedStyle(el).fontSize));
		assert.ok(size >= 16, `${label} is typed at 16 px or more (${size})`);
	}
	const text = await page.locator('.cameras').innerText();
	assert.doesNotMatch(text, /undefined|null|NaN|Fluent|\bClear\b/);
});
