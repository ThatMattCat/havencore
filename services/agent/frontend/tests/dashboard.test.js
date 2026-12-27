import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { fixtures } from './fixtures.js';
import { join } from 'node:path';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

// Serve the production build directly to the browser, with no dev proxy or live backend.
const origin = 'https://haven.test';

const cameraLayouts = [[1366, 100], [1366, 200], [320, 100], [320, 200]];

// Opt-in evidence from the same intercepted states as the interaction tests.
// Root text scaling deliberately leaves fixed pixel sizes unchanged.
async function cameraRender(page, name, anchor) {
	const folder = process.env.CAMERA_RENDER_DIR;
	if (!folder) return;
	const viewport = page.viewportSize();
	const root = page.locator('html');
	const original = await root.evaluate(el => el.style.fontSize);
	try {
		for (const [width, scale] of cameraLayouts) {
			await page.setViewportSize({width, height: 844});
			await root.evaluate((el, size) => el.style.fontSize = size, scale + '%');
			const font = await anchor.evaluate(async el => {
				await document.fonts.ready;
				el.scrollIntoView({block: 'center', inline: 'nearest'});
				// Allow Chromium to paint newly exposed rows after scrolling at large text sizes.
				await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
				return getComputedStyle(el).fontSize;
			});
			const overflow = await page.locator('main').evaluate(el => el.scrollWidth - el.clientWidth);
			const key = `${name}-${width}-${scale}`;
			console.log(key, 'anchor font', font, 'main overflow (px)', overflow);
			await page.screenshot({path: join(folder, key + '.png')});
			assert.ok(overflow <= 1, key + ' horizontal overflow');
		}
	} finally {
		await root.evaluate((el, size) => el.style.fontSize = size, original);
		await page.setViewportSize(viewport);
	}
}

async function dashboard(t, width = 1366) {
	const page = await browser.newPage({viewport: {width, height: 844}, reducedMotion: 'reduce'});
	page.setDefaultTimeout(4000);
	const failures = [];
	const offline = new Set();
	const frames = [];
	const sockets = [];
	page.on('pageerror', error => failures.push(error.message));
	await page.routeWebSocket('**', socket => {
		sockets.push(socket);
		socket.onMessage(raw => {
			const frame = JSON.parse(raw);
			frames.push(frame);
			if (frame.type === 'session') {
				socket.send(JSON.stringify({type: 'session', session_id: 'synthetic'}));
			}
		});
	});
	await page.route('**/*', route => {
		const request = route.request();
		const {origin: host, pathname} = new URL(request.url());
		if (host !== origin || request.method() !== 'GET') {
			failures.push(request.method() + ' ' + pathname);
			return route.abort();
		}
		if (pathname.endsWith('/snapshot')) return route.fulfill({path: 'build/mark.svg'});
		// The camera worker's pictures and clips: a drawing and a recorded test pattern.
		if (/^\/api\/camera-events\/.+\.jpg$/.test(pathname)) return route.fulfill({path: 'build/mark.svg'});
		if (/^\/api\/camera-events\/.+\.mp4$/.test(pathname)) return route.fulfill({path: 'tests/media/clip.webm', contentType: 'video/webm'});
		if (pathname.startsWith('/api/')) {
			if (pathname.startsWith('/api/permissions')) {
				const headers = request.headers();
				if (headers['x-havencore-dashboard'] !== 'permissions' || headers.authorization) {
					failures.push('Incorrect permissions headers');
				}
			}
			const key = pathname.slice(4);
			if (offline.has(key)) return route.fulfill({status: 503, json: {detail:'Test outage'}});
			if (!fixtures[key]) failures.push('Missing fixture ' + pathname);
			return route.fulfill({json: fixtures[key] || {}});
		}
		const asset = pathname.startsWith('/_app/') || ['/mark.svg','/haven.webp'].includes(pathname);
		return route.fulfill({path: 'build' + (asset ? pathname : '/index.html')});
	});
	t.after(async () => {
		await page.close();
		assert.deepEqual(failures, []);
	});
	return {page, frames, sockets, offline};
}

test('all pages fit narrow, tablet and desktop layouts with synthetic data', async t => {
	const {page} = await dashboard(t);
	const paths = ['/', '/chat', '/history', '/devices', '/metrics', '/autonomy', '/memory', '/system',
		'/permissions', '/people', '/people/sample', '/cameras',
		'/cameras?event=20270111-162900-porch', '/cameras/live', '/cameras/zones', '/cameras/settings', '/cameras/audio-test',
		'/playgrounds', ...['tts','stt','vision','comfy'].map(key => '/playgrounds/' + key), '/system/ui'];
	const overflow = [];
	for (const path of paths) {
		await page.goto(origin + path);
		await page.locator('main h1').waitFor();
		await page.evaluate(() => document.fonts.ready);
		for (const width of [320,390,768,1024,1366]) {
			await page.setViewportSize({width, height: 844});
			const extra = await page.locator('main').evaluate(async el => {
				await new Promise(requestAnimationFrame);
				const clipped = [...el.querySelectorAll('.card')].find(card => card.scrollWidth - card.clientWidth > 1);
				return clipped ? clipped.scrollWidth - clipped.clientWidth : el.scrollWidth - el.clientWidth;
			});
			if (extra > 1) overflow.push({path, width, extra});
			if (path === '/chat') {
				const composer = await page.locator('textarea').boundingBox();
				assert.ok(composer.y + composer.height <= 844);
			}
		}
	}
	assert.deepEqual(overflow, []);
});

test('keyboard search, compact navigation and touch menu', async t => {
	const {page} = await dashboard(t);
	await page.goto(origin);
	await page.locator('main h1').waitFor();
	await page.keyboard.press('Tab');
	await page.keyboard.press('Enter');
	assert.ok(await page.locator('main').evaluate(el => el === document.activeElement));
	await page.getByRole('button', {name:'Collapse sidebar'}).click();
	await page.reload();
	await page.getByRole('button', {name:'Expand sidebar'}).click();
	await page.keyboard.press('Control+k');
	const search = page.getByRole('combobox');
	await search.fill('absent');
	await page.getByText(/No matching pages/).waitFor();
	await search.fill('speech');
	await search.press('ArrowDown');
	await search.press('Enter');
	await page.waitForURL('**/playgrounds/stt');
	await page.setViewportSize({width: 360, height: 740});
	await page.getByRole('button', {name: 'Open menu'}).click();
	await page.getByRole('link', {name: 'Memory', exact: true}).click();
	await page.waitForURL('**/memory');
	assert.equal(await page.locator('dialog[open]').count(), 0);
	await page.getByRole('button', {name:'Search pages'}).click();
	await search.press('Escape');
	assert.equal(await page.locator('dialog[open]').count(), 0);
});

test('dashboard isolates outages, retries, scales the chart and links to exact device types', async t => {
	const {page, offline} = await dashboard(t);
	offline.add('/ha/entities/summary');
	offline.add('/conversations');
	await page.goto(origin);
	await page.getByText('Core services online').waitFor();
	await page.getByRole('button', {name:'7d'}).click();
	assert.equal(await page.getByRole('group', {name:'Daily turns'}).getByRole('button').count(), 7);
	await page.getByText('Unavailable', {exact:false}).first().waitFor();
	offline.clear();
	await page.getByRole('button', {name:'Retry'}).first().click();
	await page.getByRole('link', {name:/Lights/}).click();
	await page.getByRole('heading', {name:/Lights/}).waitFor();
	await page.getByRole('searchbox').fill('lamp');
	assert.equal(await page.locator('article').count(), 2);
	await page.getByLabel('Active only').check();
	assert.equal(await page.locator('article').count(), 1);
	await page.getByRole('button', {name:'Scenes',exact:true}).click();
	await page.getByText('Movie night').waitFor();
});

test('recent saves open the selected transcript and return to the mobile list', async t => {
	const {page} = await dashboard(t, 390);
	await page.goto(origin);
	await page.getByRole('link', {name:/Kitchen display/}).click();
	await page.getByText('Sample reply').waitFor();
	await page.getByRole('button', {name:'Conversations', exact:true}).click();
	await page.getByRole('button', {name:/Kitchen display/}).waitFor();
});

test('large device snapshots filter before pagination, even if a tab is unavailable', async t => {
	const {page, offline} = await dashboard(t, 390);
	offline.add('/ha/automations');
	await page.goto(origin + '/devices');
	await page.getByRole('alert').filter({hasText:'Automations'}).waitFor();
	assert.equal(await page.locator('article').count(), 60);
	await page.getByLabel('Active only').check();
	assert.equal(await page.locator('article').count(), 44);
	const types = page.getByLabel('Device type');
	await types.selectOption('light');
	await page.getByRole('heading', {name:/Lights/}).waitFor();
	await page.getByLabel('Active only').check();
	assert.equal(await page.locator('article').count(), 7);
	await page.getByLabel('Active only').uncheck();
	await page.getByRole('searchbox').fill('unavailable');
	assert.equal(await page.locator('article').count(), 1);
	await page.getByText('Entryway', {exact:true}).waitFor();
});

test('quick chat sends one turn after the session frame and never replays after interruption', async t => {
	const {page, frames, sockets} = await dashboard(t,390);
	await page.goto(origin);
	await page.getByLabel('Ask Selene').fill('Sample question');
	await page.getByRole('button', {name:'Send message'}).click();
	await page.getByText('Sample question', {exact:true}).waitFor();
	assert.equal(page.url(), origin + '/chat');
	assert.equal(frames[0].type, 'session');
	assert.deepEqual(frames.slice(1), [{message:'Sample question'}]);
	await sockets[0].close();
	await page.getByText(/Connection closed before/).waitFor();
	await page.getByRole('button', {name:'Retry now'}).click();
	await page.getByText('Connected', {exact:true}).waitFor();
	await page.getByLabel('Message Selene').fill('Another question');
	await page.getByLabel('Message Selene').press('Enter');
	await page.getByText('Another question', {exact:true}).waitFor();
	sockets.at(-1).send(JSON.stringify({type:'done', content:'**Sample reply**'}));
	await page.locator('.message-content strong').filter({hasText: 'Sample reply'}).waitFor();
	assert.deepEqual(frames.map(f => f.message).filter(Boolean), ['Sample question', 'Another question']);
});

test('tool filter and agenda form are usable without sending writes', async t => {
	const {page} = await dashboard(t, 390);
	await page.goto(origin + '/system');
	await page.getByLabel('Search tools').fill('homeassistant_10');
	await page.getByText('homeassistant_10', {exact:true}).waitFor();
	assert.equal(await page.locator('.tool-item').count(), 1);
	await page.goto(origin + '/autonomy');
	const voice = page.getByRole('combobox', {name:'Voice'});
	await voice.locator('option[value="test"]:checked').waitFor({state:'attached'});
	assert.equal(await voice.inputValue(), 'test');
	await page.getByRole('button', {name: 'New item'}).click();
	await page.getByRole('dialog', {name:'Create agenda item'}).waitFor();
	await page.keyboard.press('Escape');
	await page.locator('dialog[open]').waitFor({state:'detached'});
});

test('a provider switch requires confirmation and keeps the original on error', async t => {
	const {page} = await dashboard(t, 390);
	const writes = [];
	await page.route(origin + '/api/system/llm-provider', route => {
		if (route.request().method() === 'GET') return route.fallback();
		writes.push(route.request().postDataJSON());
		return route.fulfill({status: 500, body: 'Provider unavailable'});
	});
	await page.goto(origin + '/system');
	const toggle = page.getByRole('button', {name:'Anthropic'});
	await toggle.click();
	const dialog = page.getByRole('dialog', {name:'Change model provider'});
	await dialog.getByText(/outside your home network/).waitFor();
	await dialog.getByRole('button', {name:'Cancel'}).click();
	await toggle.click();
	assert.deepEqual(writes, []);
	await dialog.getByRole('button', {name:'Switch provider'}).click();
	await page.getByRole('alert').filter({hasText:'Provider unavailable'}).waitFor();
	assert.deepEqual(writes, [{provider: 'anthropic'}]);
	assert.equal(await page.getByRole('button', {name:'vLLM (local)'}).getAttribute('aria-pressed'), 'true');
});

test('menu search navigates by click and permission review can be canceled', async t => {
	const {page} = await dashboard(t);
	await page.goto(origin);
	await page.getByRole('button', {name: /^Search (Ctrl|⌘) K$/}).click();
	await page.getByRole('combobox').fill('roles');
	await page.getByRole('option', {name:'Permissions'}).click();
	await page.getByRole('heading', {name:'Test phone'}).waitFor();
	await page.getByRole('button', {name:'Revoke pairing'}).click();
	await page.getByRole('dialog').getByRole('button', {name:'Cancel'}).click();
	await page.getByRole('button', {name:/Roles/}).click();
	await page.getByRole('heading', {name:'Guest'}).waitFor();
});

test('draft suggestions require Send, and New chat resets the old draft and session', async t => {
	const {page, frames} = await dashboard(t);
	await page.goto(origin + '/chat');
	await page.getByText('Connected', {exact: true}).waitFor();
	await page.getByRole('button', {name:'Check lights'}).click();
	const composer = page.getByLabel('Message Selene');
	assert.match(await composer.inputValue(), /lights/);
	await composer.press('Shift+Enter');
	await page.getByRole('button', {name:'New chat'}).click();
	await page.getByText('Connected', {exact: true}).waitFor();
	assert.equal(await composer.inputValue(), '');
	assert.equal(frames.length, 2);
	assert.ok(frames.every(frame => frame.type === 'session' && !frame.session_id));
});

const robin = {person_id: '29f0ccca-829b-4fc4-9b35-be0f7f5627c9', person_name: 'Robin'};
const river = {person_id: '555598c0-5bd1-449b-85b2-e81ca214dd18', person_name: 'River'};
const evidence = 'a1'.repeat(32);
const button = (page, name) => page.getByRole('button', {name, exact:true});

async function profileGallery(t, width = 390, populated = false) {
	const {page} = await dashboard(t, width);
	// The capture preview and the stored photos are this synthetic JPEG.
	const crop = await page.evaluate(() => {
		const canvas = document.createElement('canvas');
		canvas.width = canvas.height = 128;
		const ctx = canvas.getContext('2d');
		ctx.fillStyle = '#c9dce4';
		ctx.fillRect(0, 0, 128, 128);
		ctx.fillStyle = '#3a4d63';
		ctx.beginPath();
		ctx.arc(64, 64, 57, 0, 2*Math.PI);
		ctx.fill();
		return canvas.toDataURL('image/jpeg').split(',')[1];
	});
	const state = {crop, actions: [], expiry: 60};
	const camera = 'camera.porch';
	const person = {id:robin.person_id, name:robin.person_name, images:[], access_level:'guest',
		image_count:0, created_at:'2026-12-21T14:00:00Z'};
	const conditions = {angle:'front', lighting:'day', outdoor:true, hat:false};
	const report = {...fixtures['/face/people/sample/gallery/v1'], person_id:person.id};
	if (populated) {
		person.images = ['guided','detection_confirmed'].map((source, i) => ({
			id:i ? '430c2fd5-6af4-4e65-a6a8-e4dea122d8f7' : river.person_id, source, is_primary:!i,
			quality_score:0.82, camera:i ? 'camera.entry' : 'camera.hall', available:true,
			conditions:{angle:i ? 'right' : 'left', lighting:'day', outdoor:false, hat:false}
		}));
		person.image_count = person.images.length;
		report.images = person.images;
		report.coverage = {...report.coverage, left:1, right:1, day:2};
		report.missing = ['front','ir','outdoor','hat'];
		await page.route('**/face/face_images/*/bytes', route =>
			route.fulfill({contentType:'image/jpeg', body:Buffer.from(state.crop, 'base64')}));
	}
	const path = '/people/' + person.id;
	await page.route('**/face' + path, route => route.fulfill({json:person}));
	await page.route('**/face/cameras', route => route.fulfill({json:[{camera_entity:camera, camera_exists:true}]}));
	await page.route('**/face' + path + '/gallery/v1', route => {
		const r = route.request();
		assert.equal(r.headers().authorization, undefined);
		const base = {person_id:person.id};
		if (r.method() === 'GET') return route.fulfill({json:report});
		const body = r.postDataJSON();
		state.actions.push(body);
		const reply = {...base, action:body.action, camera, sample_id:body.sample_id};
		if (body.action === 'capture') return route.fulfill({json:{...reply, conditions:{...conditions, hat:body.hat},
			crop_jpeg:state.crop, proof:evidence, ttl_seconds:state.expiry}});
		if (state.lost) return route.abort();
		return route.fulfill({json:{...reply, reference_id:river.person_id}});
	});
	await page.goto(origin + path);
	await page.getByText('Reference coverage', {exact:true}).waitFor();
	return {page, state, consent:page.getByLabel(/I have permission to save/), save:button(page, 'Add reference photo')};
}

test('guide requests one still only on demand, expires or discards it and requires new consent', async t => {
	const {page, state, consent, save} = await profileGallery(t, 320);
	const start = button(page, 'Guide a new photo');
	const capture = button(page, 'Capture one photo');
	await start.focus();
	await page.keyboard.press('Enter');
	await capture.waitFor();
	await page.keyboard.press('Escape');
	assert.deepEqual(state.actions, []);
	await start.click();
	await page.getByLabel('Wearing a hat').check();
	await capture.click();
	await consent.waitFor();
	assert.ok(await save.isDisabled());
	assert.ok(state.actions[0].hat);
	await consent.check();
	await button(page, 'Discard photo').click();
	await page.getByAltText('Selected face for Robin').waitFor({state:'detached'});
	await start.click();
	state.expiry = 1;
	await capture.click();
	await page.getByText('The photo expired without being saved.').waitFor();
	await button(page, 'Cancel').click();
	state.expiry = 60;
	await start.click();
	await capture.click();
	await consent.waitFor();
	assert.ok(await save.isDisabled());
	await consent.check();
	assert.equal(await page.getByRole('dialog', {name:'Reference photo'}).evaluate(el => el.scrollWidth <= el.clientWidth), true);
	await save.click();
	await page.getByText('Reference photo added for Robin.').waitFor();
	assert.deepEqual(state.actions.map(b => b.action), ['capture','discard','capture','discard','capture','save_reference']);
	for (const i of [0,2,4]) assert.equal(state.actions[i].sample_id, state.actions[i+1].sample_id);
	assert.equal(state.actions[1].proof, undefined);
	assert.equal(state.actions[5].proof, evidence);
});

test('hiding the gallery discards a face and an uncertain save never repeats', async t => {
	const {page, state, consent, save} = await profileGallery(t);
	for (let i=0; i<2; i++) {
		await button(page, 'Guide a new photo').click();
		await button(page, 'Capture one photo').click();
		await consent.check();
		if (i === 0) {
			await page.evaluate(() => {
				Object.defineProperty(document, 'hidden', {value:true, configurable:true});
				document.dispatchEvent(new Event('visibilitychange'));
				delete document.hidden;
			});
			await page.getByRole('dialog', {name:'Reference photo'}).waitFor({state:'detached'});
		}
	}
	state.lost = true;
	await save.click();
	await page.getByText(/Could not verify the change/).waitFor();
	assert.deepEqual(state.actions.map(b => b.action), ['capture','discard','capture','save_reference']);
});

test('guided enrollment needs both people grants and keeps camera selection separate', async t => {
	const {page} = await dashboard(t);
	await page.goto(origin + '/permissions');
	const grant = name => page.getByRole('switch', {name, exact:true});
	await grant('Guided enrollment').check();
	assert.ok(await grant('Change reference photos').isChecked());
	assert.ok(await grant('People').isChecked());
	assert.ok(!await grant('Camera snapshots').isChecked());
	await grant('People').uncheck();
	assert.ok(!await grant('Change reference photos').isChecked());
	assert.ok(!await grant('Guided enrollment').isChecked());
});

test('camera events are granted per camera and stay off until one is chosen', async t => {
	const {page, offline} = await dashboard(t);
	const sent = [];
	await page.route(origin + '/api/permissions/devices/sample-phone', route => {
		const body = route.request().postDataJSON();
		sent.push(body.access);
		const data = structuredClone(fixtures['/permissions']);
		data.devices[0].access = body.access;
		return route.fulfill({json: data});
	});
	await page.goto(origin + '/permissions');
	const grant = page.getByRole('switch', {name:'Camera events', exact:true});
	const porch = page.getByRole('checkbox', {name:/Front porch/});
	const dialog = page.getByRole('dialog');
	await grant.check();
	await page.getByRole('heading', {name:'Event cameras · 0'}).waitFor();
	assert.ok(!await page.getByRole('switch', {name:'Camera snapshots', exact:true}).isChecked());
	await button(page, 'Review changes').click();
	await dialog.getByText('Camera events will stay off until a target is selected.').waitFor();
	await dialog.getByRole('button', {name:'Cancel'}).click();
	await page.getByRole('checkbox', {name:/Back yard/}).check();
	await porch.check();
	await page.getByRole('checkbox', {name:/Back yard/}).uncheck();
	await page.getByRole('heading', {name:'Event cameras · 1'}).waitFor();
	await button(page, 'Review changes').click();
	await dialog.getByText('Enable · Camera events').waitFor();
	await dialog.getByText('Add events from porch').waitFor();
	await button(page, 'Save changes').click();
	await page.getByText('Device permissions saved.').waitFor();
	assert.deepEqual(sent[0].event_cameras, ['porch']);
	assert.deepEqual(sent[0].cameras, []);
	assert.ok(sent[0].grants.includes('event_read'));
	assert.ok(await porch.isChecked());
	// Ticking and clearing a box leaves nothing to save.
	await page.getByRole('checkbox', {name:/Back yard/}).check();
	await page.getByRole('checkbox', {name:/Back yard/}).uncheck();
	assert.equal(await button(page, 'Review changes').count(), 0);
	// Turning the permission off removes its cameras.
	await grant.uncheck();
	await button(page, 'Review changes').click();
	await dialog.getByText('Remove events from porch').waitFor();
	await button(page, 'Save changes').click();
	await page.getByText('Device permissions saved.').waitFor();
	assert.deepEqual(sent[1].event_cameras, []);
	assert.ok(!sent[1].grants.includes('event_read'));

	// Without the camera service the owner can still type an exact ID or remove a saved one.
	offline.add('/camera-events/cameras');
	await button(page, 'Refresh permissions').click();
	await grant.check();
	await page.getByText(/Camera service unavailable/).waitFor();
	const entry = page.getByLabel('Event cameras', {exact:true});
	await entry.fill('camera.porch');
	await button(page, 'Add to Event cameras').click();
	await page.getByText(/Enter the camera ID used by the camera service/).waitFor();
	await entry.fill('yard');
	await entry.press('Enter');
	await page.getByRole('heading', {name:'Event cameras · 1'}).waitFor();
	await button(page, 'Remove yard').click();
	await page.getByRole('heading', {name:'Event cameras · 0'}).waitFor();
});

test('camera notifications are a separate choice per phone, off until turned on, and go when camera events go', async t => {
	const {page} = await dashboard(t);
	const sent = [];
	await page.route(origin + '/api/permissions/devices/sample-phone', route => {
		const body = route.request().postDataJSON();
		sent.push(body.access);
		const data = structuredClone(fixtures['/permissions']);
		data.devices[0].access = body.access;
		return route.fulfill({json: data});
	});
	await page.goto(origin + '/permissions');
	const events = page.getByRole('switch', {name:'Camera events', exact:true});
	const notify = page.getByRole('switch', {name:'Camera notifications', exact:true});
	const dialog = page.getByRole('dialog');
	await page.getByText('Be told about events on those cameras when Cameras, Settings, Notifications is on.').waitFor();
	// Seeing events does not turn notifications on.
	await events.check();
	await page.getByRole('checkbox', {name:/Front porch/}).check();
	assert.ok(!await notify.isChecked());
	await button(page, 'Review changes').click();
	await button(page, 'Save changes').click();
	await page.getByText('Device permissions saved.').waitFor();
	assert.ok(sent[0].grants.includes('event_read'));
	assert.ok(!sent[0].grants.includes('event_notify'));

	await notify.check();
	await button(page, 'Review changes').click();
	await dialog.getByText('Enable · Camera notifications').waitFor();
	await button(page, 'Save changes').click();
	await page.getByText('Device permissions saved.').waitFor();
	assert.ok(sent[1].grants.includes('event_notify'));
	assert.deepEqual(sent[1].event_cameras, ['porch']);

	// Taking camera events away takes notifications with it.
	await events.uncheck();
	assert.ok(!await notify.isChecked());
	await button(page, 'Review changes').click();
	await button(page, 'Save changes').click();
	await page.getByText('Device permissions saved.').waitFor();
	assert.ok(!sent[2].grants.includes('event_read'));
	assert.ok(!sent[2].grants.includes('event_notify'));
});

test('an enlarged photo traps focus, closes with Escape and restores focus', async t => {
	const {page} = await profileGallery(t, 1024, true);
	const thumb = page.locator('.thumb').first();
	await thumb.click();
	const close = page.getByRole('dialog').getByRole('button', {name:'Close'});
	await close.waitFor();
	await page.keyboard.press('Tab');
	await page.keyboard.press('Tab');
	assert.ok(await close.evaluate(el => el === document.activeElement));
	await page.keyboard.press('Escape');
	await page.locator('dialog[open]').waitFor({state:'detached'});
	assert.ok(await thumb.evaluate(el => el === document.activeElement));
});

test('saved views name their sources and a stale reference cannot confirm a save', async t => {
	const {page, state, consent, save} = await profileGallery(t, 1024, true);
	await page.getByText('Approved capture').waitFor();
	await page.getByText('Approved event', {exact:true}).waitFor();
	await page.getByText('camera.entry · right · daylight').waitFor();
	await button(page, 'Guide a new photo').click();
	await button(page, 'Capture one photo').click();
	await consent.check();
	await save.click();
	await page.getByText(/Could not verify the change/).waitFor();
	assert.equal(state.actions.length, 2);
});

// The Home Assistant stills list is under Settings of the Cameras pages,
// and is read from Home Assistant when it is asked for.
async function allCameras(page) {
	await page.goto(origin+'/cameras/settings');
	await page.getByRole('button',{name:'Manage cameras',exact:true}).click();
}

test('Home Assistant first run lists every source without starting processing or opening media', async t => {
	const {page} = await dashboard(t);
	const camera = (entity, name, status) => ({
		camera_entity:'camera.' + entity, name, status, preview_enabled:false, preview_changed:false, source_revision:'a'.repeat(64)
	});
	const cameras = [
		camera('garden','Garden','available'), camera('garden_sub','Garden · Low resolution','available'),
		camera('porch','Porch','unavailable'), camera('drive','Driveway','disabled'),
		camera('old','Previous camera','missing')
	];
	cameras[2].sensor_entity = 'binary_sensor.porch_person';
	cameras[4].zone = 'entry';
	const catalog = {cameras, zones:['entry'], states_available:true, registry_available:true, settings_available:true};
	const calls = [];
	const jpeg = await page.screenshot({type:'jpeg', clip:{x:0,y:0,width:16,height:16}});
	await page.route(origin+'/api/cameras/**', async route => {
		const request = route.request();
		const path = new URL(request.url()).pathname.slice('/api/cameras/'.length);
		calls.push(request.method()+' '+path);
		if (path.endsWith('/zone')) {
			assert.equal(path, 'camera.garden/zone');
			const data = request.postDataJSON();
			Object.assign(cameras[0], data ?? {zone:null,zone_label:null});
			return route.fulfill({json:cameras[0]});
		}
		assert.equal(request.headers()['x-havencore-dashboard'], 'cameras');
		assert.equal(request.headers().authorization, undefined);
		if (path === 'overview') return route.fulfill({json:catalog});
		if (path === 'camera.garden/preview') {
			assert.equal(request.method(),'PUT');
			const body = request.postDataJSON();
			assert.deepEqual(body,body.enabled ? {enabled:true,source_revision:'a'.repeat(64)} : {enabled:false});
			cameras[0].preview_enabled = body.enabled;
			return route.fulfill({json:cameras[0]});
		}
		assert.equal(path,'camera.garden/snapshot');
		return route.fulfill({body:jpeg,contentType:'image/jpeg'});
	});
	await allCameras(page);
	const garden = page.getByRole('article',{name:'camera.garden',exact:true});
	await page.getByText('2 of 5 available').waitFor();
	assert.equal(await page.getByRole('article').count(),5);
	assert.equal(await button(page,'Enable stills').count(),5);
	assert.ok(await button(page.getByRole('article',{name:'camera.drive'}),'Enable stills').isDisabled());
	assert.deepEqual(calls,['GET overview']);
	await cameraRender(page, 'first-run', page.getByRole('heading',{name:'2 of 5 available'}));
	await page.getByLabel('Find a camera').fill('garden_sub');
	assert.equal(await page.getByRole('article').count(),1);
	await page.getByLabel('Find a camera').fill('');
	await button(garden,'Enable stills').press('Enter');
	await button(garden,'Show still').waitFor();
	await page.reload();
	await button(garden,'Show still').waitFor();
	assert.deepEqual(calls,['GET overview','PUT camera.garden/preview','GET overview']);
	await button(garden,'Set location').click();
	await garden.getByLabel('Zone ID').fill('side');
	await garden.getByLabel('Display label').fill('Side gate');
	await cameraRender(page, 'camera-location', button(garden,'Save location'));
	await button(garden,'Save location').click();
	await button(garden,'Side gate').click();
	await garden.getByLabel('Zone ID').fill('');
	await button(garden,'Save location').click();
	await garden.getByText('Location cleared.').waitFor();
	assert.equal(cameras[4].zone,'entry');
	await button(garden,'Show still').click();
	await garden.locator('img').waitFor();
	await button(garden,'Disable stills').click();
	await button(garden,'Enable stills').waitFor();
	assert.equal(await page.locator('article img').count(),0);
	assert.deepEqual(calls.slice(3),['PUT camera.garden/zone','DELETE camera.garden/zone',
		'GET camera.garden/snapshot','PUT camera.garden/preview']);
	assert.equal(cameras.some(c => c.preview_enabled), false);
});

test('Home Assistant first run distinguishes outages, empty results and uncertain writes', async t => {
	const {page} = await dashboard(t,320);
	const data = structuredClone(fixtures['/cameras/overview']);
	data.registry_available = false;
	let writes = 0;
	await page.route(origin+'/api/cameras/overview',route => route.fulfill({json:data}));
	await page.route(origin+'/api/cameras/camera.porch/preview', route => { writes++; return route.abort(); });
	await allCameras(page);
	await page.getByText(/registry unavailable/).waitFor();
	await button(page,'Enable stills').click();
	await page.getByText(/Could not verify/).waitFor();
	data.states_available = false;
	data.cameras = [];
	await button(page,'Refresh cameras').click();
	await page.getByText(/states unavailable/).waitFor();
	assert.equal(await page.getByText(/No cameras found/).count(),0);
	data.states_available = data.registry_available = true;
	await button(page,'Refresh cameras').click();
	await page.getByText(/No cameras found/).waitFor();
	assert.equal(writes,1);
});

test('Home Assistant stills close on hide and a changed identity can only be disabled', async t => {
	const {page} = await dashboard(t);
	const data = structuredClone(fixtures['/cameras/overview']);
	const cam = data.cameras[0];
	cam.preview_enabled = true;
	let requests = 0;
	await page.route(origin+'/api/cameras/overview', route => route.fulfill({json:data}));
	const jpeg = await page.screenshot({type:'jpeg', clip:{x:0,y:0,width:16,height:16}});
	await page.route(origin+'/api/cameras/camera.porch/snapshot', route => {
		requests++;
		return route.fulfill({body:jpeg,contentType:'image/jpeg'});
	});
	await allCameras(page);
	await button(page,'Show still').click();
	const picture = page.getByRole('img',{name:'Requested still from Porch'});
	await picture.waitFor();
	await page.evaluate(() => window.dispatchEvent(new Event('pagehide')));
	await picture.waitFor({state:'detached'});
	cam.preview_changed = true;
	await button(page,'Refresh cameras').click();
	await page.getByText(/Camera identity could not be verified/).waitFor();
	assert.equal(await button(page,'Show still').count(),0);
	assert.ok(await button(page,'Disable stills').isEnabled());
	assert.equal(requests,1);
});
