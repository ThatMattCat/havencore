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
			// These fixtures are an older face service: a plain list and no counts. Face events
			// asks for the counts beside the list and takes the refusal.
			if (key === '/face/detections/facets/v1') return route.fulfill({status: 404, json: {detail: 'Not Found'}});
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
		'/permissions', '/people', '/people/sample', '/people/unknowns', '/people/detections', '/cameras',
		'/cameras?event=20270111-162900-porch', '/cameras/live', '/cameras/zones', '/cameras/settings',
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

test('preview dialog traps focus, closes with Escape and restores focus', async t => {
	const {page} = await dashboard(t);
	await page.goto(origin + '/people/detections');
	const thumb = page.locator('.thumb');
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

test('People limits last seen to the newest named sighting', async t => {
	const {page} = await dashboard(t);
	const request = page.waitForRequest(req => new URL(req.url()).pathname === '/api/face/detections');
	await page.goto(origin + '/people');
	const params = new URL((await request).url()).searchParams;
	assert.equal(params.get('person_id'), 'sample');
	assert.equal(params.get('visitors_only'), 'true');
	assert.equal(params.get('limit'), '1');
});

const [face] = fixtures['/face/detections'];
const closed = {...face, review_eligible: false};
const mixed = [
	{...closed, id: 'empty', outcome: 'no_face', quality_reason: 'not_detected', quality_score: 0},
	face,
	{...closed, id: 'confirmed', person_id: 'sample', person_name: 'Robin', review_state: 'confirmed'},
	{...closed, id: 'low', outcome: 'no_face', quality_reason: 'below_quality_floor', quality_score: 0},
	{...closed, id: 'gone', outcome: 'identified'},
	{...closed, id: 'ambiguous', outcome: 'uncertain'},
	{...closed, id: 'ignored', review_state: 'rejected'},
	{...closed, id: 'expired', snapshot_available: false},
	{...closed, id: 'ineligible'}
];

test('activity retains mixed outcomes and only counts reviews on this page', async t => {
	const {page} = await dashboard(t);
	const photos = [];
	page.on('request', req => {
		if (req.url().endsWith('/snapshot')) photos.push(req.url());
	});
	await page.route('**/face/detections?*', route => route.fulfill({json: mixed}));
	await page.goto(origin + '/people/detections');
	await page.getByText('9 events · 1 needs review').waitFor();
	await cameraRender(page, 'detections', page.getByText('9 events · 1 needs review'));
	const rows = page.locator('article');
	assert.deepEqual(await rows.locator('.name').allTextContents(), [
		'No face detected', 'Unmatched face', 'Robin', 'Face quality too low', 'Profile unavailable',
		'Uncertain identity', 'Unmatched face', 'Unmatched face', 'Unmatched face'
	]);
	assert.deepEqual((await rows.locator('.state').allTextContents()).map(s => s.trim()), [
		'Activity only', 'Needs review', 'Confirmed', 'Activity only', 'Activity only',
		'Activity only', 'Ignored', 'Activity only', 'Activity only'
	]);
	assert.equal(await rows.getByRole('link', {name:'Robin'}).getAttribute('href'), '/people/sample');
	await rows.getByText('Photo unavailable').scrollIntoViewIfNeeded();
	assert.ok(!photos.some(url => url.includes('/expired/')));
	assert.equal(await rows.getByRole('button', {name:'Ignore'}).count(), 0);
});

const robin = {person_id: '29f0ccca-829b-4fc4-9b35-be0f7f5627c9', person_name: 'Robin'};
const river = {person_id: '555598c0-5bd1-449b-85b2-e81ca214dd18', person_name: 'River'};
const empty = {person_id:null, person_name:null};
const priorId = 'da08132e-c45d-4d7c-9f2b-23c99ab46430';
const evidence = 'a1'.repeat(32);
const button = (page, name) => page.getByRole('button', {name, exact:true});

// The full scene is an SVG. Only the preview returns this synthetic JPEG.
async function reviews(page, rows = [face]) {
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
	const options = {
		rows, writes:[], lists:[], preview:{}, receipt:{}, status:200, previewStatus:200,
		result: {...robin, review_state:'confirmed'}, crop
	};
	await page.route('**/face/people', route => route.fulfill({json:[{id:robin.person_id, name:robin.person_name}]}));
	await page.route('**/face/detections?*', route => {
		options.lists.push(new URL(route.request().url()).search);
		return route.fulfill({json:options.rows});
	});
	await page.route('**/face/detections/*/review/v2', async route => {
		const req = route.request();
		assert.equal(req.headers().authorization, undefined);
		const id = new URL(req.url()).pathname.split('/').at(-3);
		if (req.method() === 'GET') return route.fulfill({status:options.previewStatus, json:{
			id, revision:7, review_state:'pending', ...empty, actions:['label','dismiss'], undo:null,
			crop_jpeg:crop, evidence_id:evidence, embedding_contributed:false, ...options.preview
		}});
		const command = req.postDataJSON();
		options.writes.push({id,...command});
		if (options.status === 200 || !options.status) options.rows = options.rows.filter(r => r.id !== id);
		if (!options.status) return route.abort();
		return route.fulfill({status:options.status, json:{
			id, revision:8, action:command.action, request_id:command.request_id, ...options.result,
			embedding_contributed:false, reference_id:null, removed:0, undo_request_id:null, ...options.receipt
		}});
	});
	return options;
}

function checkWrite(write, body, id = 'sample') {
	const {request_id,...actual} = write;
	assert.match(request_id, /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/);
	const extra = body.action === 'undo' ? {} : {evidence_id:evidence};
	assert.deepEqual(actual, {id,expected_revision:7,...extra,...body});
}

test('review waits for the photo, previews the exact crop and labels without adding a reference', async t => {
	const {page} = await dashboard(t, 390);
	const state = await reviews(page, mixed);
	let release;
	const loading = new Promise(resolve => { release = resolve; });
	await page.route('**/face/detections/sample/snapshot', async route => {
		await loading;
		return route.fulfill({path: 'build/mark.svg'});
	});
	await page.goto(origin + '/people/unknowns', {waitUntil:'domcontentloaded'});
	await page.getByText('Loading photo…').waitFor();
	assert.equal(await button(page, 'Review face').count(), 0);
	release();
	await page.getByText('1 face to review').waitFor();
	await cameraRender(page, 'inbox', button(page, 'Review face'));
	await button(page, 'Review face').press('Enter');
	const crop = page.getByAltText('Selected face for this review');
	await crop.waitFor();
	assert.equal(await crop.getAttribute('src'), 'data:image/jpeg;base64,' + state.crop);
	assert.equal(await button(page,'Add reference photo').count(), 0);
	await page.getByRole('combobox').selectOption(robin.person_id);
	await cameraRender(page, 'profile', page.getByLabel('Label this face'));
	await button(page,'Review label').press('Enter');
	await cameraRender(page, 'label', button(page, 'Save label'));
	assert.equal(state.writes.length, 0);
	await button(page,'Save label').click();
	await page.getByText('No faces to review.').waitFor();
	await page.getByText(/No reference photo was added/).waitFor();
	assert.deepEqual(state.lists, Array(2).fill('?grouped=true&unknowns_only=true&limit=100'));
	checkWrite(state.writes[0], {action:'label',person_id:robin.person_id});
});

test('wrong automatic match withdraws the old reference and verifies the replacement', async t => {
	const {page} = await dashboard(t, 320);
	const match = {...river, review_state:'auto', embedding_contributed:true};
	const state = await reviews(page, [{...closed, outcome:'identified', ...match}]);
	state.preview = {...match, actions:['correct','dismiss']};
	await page.goto(origin + '/people/detections');
	await button(page,'Review face').click();
	await page.getByRole('combobox', {name:'Correct name'}).selectOption(robin.person_id);
	assert.equal(await button(page,'Add reference photo').count(), 0);
	await button(page,'Review label').click();
	await page.getByText(/removes the reference/).waitFor();
	assert.ok(await page.locator('dialog[open]').evaluate(d => d.scrollWidth <= d.clientWidth));
	assert.equal(await button(page,'Back').evaluate(el => {
		const range = document.createRange();
		range.selectNodeContents(el);
		return range.getClientRects().length;
	}), 1);
	await button(page,'Back').click();
	assert.equal(state.writes.length, 0);
	await button(page,'Review label').click();
	state.receipt = {removed:2};
	await button(page,'Correct name').click();
	await page.getByText(/References removed · 2/).waitFor();
	checkWrite(state.writes[0], {action:'correct',person_id:robin.person_id});
});

test('learning requires separate confirmation and the current profile, with a verified reference ID', async t => {
	const {page} = await dashboard(t);
	const match = {...robin, review_state:'confirmed', embedding_contributed:false};
	const state = await reviews(page, [{...closed,...match}]);
	state.preview = {...match, actions:['correct','dismiss','add_reference']};
	state.receipt = {embedding_contributed:true, reference_id:priorId};
	await page.goto(origin + '/people/detections');
	await button(page,'Review face').click();
	await button(page,'Add reference photo').click();
	await page.getByText(/in future photos/).waitFor();
	assert.equal(state.writes.length, 0);
	await button(page,'Add reference photo').click();
	await page.getByText('Reference photo added for Robin.').waitFor();
	assert.equal(state.writes.length, 1);
	checkWrite(state.writes[0], {action:'add_reference',person_id:robin.person_id});
});

test('undo can restore a dismissed name after photo expiry without retraining', async t => {
	const {page} = await dashboard(t);
	const state = await reviews(page, [{...closed, review_state:'rejected', snapshot_available:false}]);
	state.preview = {review_state:'rejected', actions:['undo'], evidence_id:null, crop_jpeg:null,
		undo:{request_id:priorId, action:'dismiss', ...robin, review_state:'confirmed'}};
	state.receipt = {undo_request_id:priorId};
	await page.goto(origin + '/people/detections');
	await button(page,'Check for undo').click();
	await button(page,'Undo last review').click();
	await page.getByText(/Undo the last dismissal/).waitFor();
	await page.getByText('Robin').waitFor();
	await button(page,'Confirm undo').click();
	await page.getByText(/Review undone/).waitFor();
	checkWrite(state.writes[0], {action:'undo',undo_request_id:priorId});
});

test('old servers, swapped subjects and corrupt crops never fall back to legacy confirmation', async t => {
	const {page} = await dashboard(t);
	const state = await reviews(page);
	await page.goto(origin + '/people/unknowns');
	for (const preview of [null, {id:'wrong'}, {crop_jpeg:'/9j/2Q=='}, {actions:['add_reference']}]) {
		state.preview = preview;
		state.previewStatus = preview ? 200 : 404;
		await button(page,'Review face').click();
		await page.getByText(/No verified review/).waitFor();
		assert.equal(await button(page,'Review label').count(), 0);
		await page.keyboard.press('Escape');
		await page.locator('dialog[open]').waitFor({state:'detached'});
	}
	assert.equal(state.writes.length, 0);
});

test('a competing edit, mismatched receipt or lost reply requires a fresh read without resubmission', async t => {
	const {page} = await dashboard(t);
	const state = await reviews(page);
	await page.goto(origin + '/people/unknowns');
	for (const status of [409, 200, 0]) {
		state.status = status;
		state.receipt = {embedding_contributed:true, reference_id:priorId};
		state.rows = [face];
		await button(page,'Refresh').click();
		await button(page,'Review face').click();
		await page.getByRole('combobox').selectOption(robin.person_id);
		await button(page,'Review label').click();
		await button(page,'Save label').click();
		await page.getByText(status === 409 ? /event or photo changed/ : /Could not verify/).waitFor();
		assert.equal(await page.locator('article,dialog[open]').count(), 0);
	}
	await button(page,'Refresh').click();
	await page.getByText('No faces to review.').waitFor();
	assert.equal(state.writes.length, 3);
	assert.equal(new Set(state.writes.map(w => w.request_id)).size, 3);
});

test('old responses still show activity and do not turn missing labels into reviews', async t => {
	const {page} = await dashboard(t);
	const old = {camera:'camera.porch', captured_at:face.captured_at, review_state:'auto', confidence:null};
	await page.route('**/face/detections?*', route => route.fulfill({json:[
		{...old, id:'legacy', quality_score:0},
		{...old, id:'unlinked', quality_score:.84},
		{...old, id:'known', person_name:'Robin', person_id:'sample', review_state:'confirmed'}
	]}));
	await page.goto(origin + '/people/detections');
	await page.getByText('3 events · 0 need review').waitFor();
	assert.deepEqual(await page.locator('article .name').allTextContents(),
		['No usable face', 'Uncertain identity', 'Robin']);
	await page.locator('article button.thumb').first().click();
	await page.keyboard.press('Escape');
	await page.locator('main nav').getByText('Needs review').click();
	await page.getByText('0 faces to review').waitFor();
	await page.getByText(/lack review information/).waitFor();
	assert.equal(await page.locator('article').count(), 0);
	assert.ok(await page.getByRole('button', {name:'Rescan faces'}).isDisabled());
});

test('lost photos and stale reviews close the form and never replay the write', async t => {
	const {page} = await dashboard(t);
	let missing = true;
	const state = await reviews(page);
	state.status = 410;
	await page.route('**/face/detections/sample/snapshot', route => missing
		? route.fulfill({status:410}) : route.fulfill({path:'build/mark.svg'}));
	await page.goto(origin + '/people/detections');
	await page.getByText('Photo unavailable').waitFor();
	await page.getByText('1 event · 0 need review').waitFor();
	await page.locator('main nav').getByText('Needs review').click();
	await page.getByText(/Photo unavailable/).waitFor();
	await page.getByText('0 faces to review').waitFor();
	assert.equal(await page.locator('article').count(), 0);
	missing = false;
	await page.getByRole('button', {name:'Refresh'}).click();
	await button(page,'Review face').click();
	await button(page,'Ignore event').click();
	await button(page,'Ignore event').click();
	await page.getByText(/event or photo changed/).waitFor();
	assert.equal(await page.locator('article').count(), 0);
	await page.getByRole('button', {name:'Refresh'}).click();
	await button(page,'Review face').waitFor();
	assert.equal(state.writes.length, 1);
});

test('cleanup explains the wider scope even when no faces need review', async t => {
	const {page} = await dashboard(t, 320);
	await page.route('**/face/detections?*', route => route.fulfill({json:[]}));
	await page.goto(origin + '/people/unknowns');
	await page.getByText('No faces to review.').waitFor();
	const remove = button(page, 'Delete previewed events');
	assert.ok(!await remove.isVisible());
	await page.route('**/face/detections/cleanup/v1', route => {
		assert.deepEqual(route.request().postDataJSON(), {scope:'all_unknowns',camera:'camera.demo'});
		return route.fulfill({json:{scope:'all_unknowns',camera:'camera.demo', events:5, ignored:2, no_face:3, snapshots:4, token:priorId}});
	});
	await page.getByText('Clean up activity').click();
	await page.getByText(/unreviewed faces and events without a face/).waitFor();
	await page.getByRole('combobox', {name:'Events'}).selectOption('all_unknowns');
	await page.getByPlaceholder('All cameras').fill('camera.demo');
	await button(page, 'Preview cleanup').click();
	await page.getByText(/5 events · 2 ignored · 3 without a face/).waitFor();
	// One dialog asks. Its list of what goes says how wide the scope is; no route
	// takes the delete here, so a request would fail the test.
	await remove.click();
	const asked = page.getByRole('dialog');
	await asked.getByRole('heading', {name:'Delete 5 events from camera.demo?'}).waitFor();
	await asked.getByText(/events outside this queue/).waitFor();
	await asked.getByText('This cannot be undone.', {exact:false}).waitFor();
	assert.deepEqual(await asked.locator('.facts li').evaluateAll(list => list.map(el => [el.children[0].textContent, el.children[1].textContent, el.classList.contains('warn')])), [
		['Scope', 'All unlinked activity', true],
		['Camera', 'camera.demo', false],
		['Ignored events', '2', false],
		['Events without a face', '3', false],
		['Never reviewed, deleted without a look', '3', true],
		['Snapshot files, where no other event uses them', '4', false]
	]);
	assert.ok(await asked.evaluate(el => el.scrollWidth <= el.clientWidth));
	assert.equal(await page.evaluate(() => document.activeElement.textContent.trim()), 'Cancel');
	await page.keyboard.press('Enter');
	await asked.waitFor({state:'detached'});
	await remove.click();
	await button(asked, 'Delete 5 events').waitFor();
	await page.keyboard.press('Escape');
	await asked.waitFor({state:'detached'});
	assert.ok(await remove.isVisible());
	await page.getByPlaceholder('All cameras').clear();
	assert.ok(!await remove.isVisible());
});

test('new profile and ignore target only the selected open review', async t => {
	const {page} = await dashboard(t);
	const state = await reviews(page, [face, {...face, id:'second'}]);
	state.result = {...river, review_state:'confirmed'};
	await page.goto(origin + '/people/unknowns');
	await button(page,'Review face').first().click();
	await page.getByRole('combobox').selectOption('new');
	await page.getByRole('textbox').fill('  River  ');
	await button(page,'Review label').click();
	await button(page,'Save label').click();
	await page.getByText('1 face to review').waitFor();
	await page.getByText('Label saved for River. No reference photo was added.').waitFor();
	state.result = {...empty, review_state:'rejected'};
	await button(page,'Review face').click();
	await button(page,'Ignore event').click();
	await button(page,'Ignore event').click();
	await page.getByText('No faces to review.').waitFor();
	await page.getByText('Ignored. The event stays in Face events.').waitFor();
	checkWrite(state.writes[0], {action:'label',name:'River'});
	checkWrite(state.writes[1], {action:'dismiss'}, 'second');
});

test('rescan previews first, restores a cancelled run and only applies on confirmation', async t => {
	const {page} = await dashboard(t, 320);
	const writes = [];
	let current = null;
	const preview = {
		job_id: 'first', dry_run: true, total: 205, status:'running', phase:'scanning',
		totals: {processed: 200, matched: 0, no_match: 200, skipped_missing_snapshot: 0,
			conflicts: 0, errors: 0, contributed: 0}
	};
	await page.route('**/face/admin/**', route => {
		const path = new URL(route.request().url()).pathname.split('/admin/')[1];
		if (route.request().method() === 'GET') {
			if (path === 'rescan-unknowns') return route.fulfill({json: {job:current}});
			assert.equal(path, 'jobs/' + current.job_id);
			return route.fulfill({json:current});
		}
		writes.push(path);
		if (path === 'rescan-unknowns/preview') current = preview;
		if (path === 'jobs/first/cancel') current = {...preview, status:'cancelled', phase:'cancelled'};
		if (path === 'jobs/first/resume') current = {...preview, status:'done', phase:'done',
			totals: {...preview.totals, processed: 205, matched: 2, skipped_missing_snapshot: 1, conflicts:1, errors:1}};
		if (path === 'jobs/first/apply') current = {...current, job_id:'second', dry_run:false,
			preview_id:'first', total:2, totals:{...preview.totals, processed:2, matched:2, no_match:0}};
		return route.fulfill({json: {job_id:current.job_id}});
	});
	const button = name => page.getByRole('button', {name, exact:true});
	const panel = page.getByRole('region', {name:'Rescan details'});
	await page.goto(origin + '/people/unknowns');
	await button('Rescan faces').click();
	await panel.getByText('200 of 205 checked').waitFor();
	assert.equal(await panel.getByRole('progressbar').getAttribute('value'), '200');
	assert.ok(await button('Review face').isDisabled());
	await button('Cancel rescan').click();
	await button('Resume preview').waitFor();
	await page.reload();
	await button('Resume preview').click();
	await panel.getByText('2 possible matches').waitFor();
	assert.match(await panel.innerText(), /200 unmatched/);
	assert.match(await panel.innerText(), /1 conflict/);
	assert.ok(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth));
	const asked = page.getByRole('dialog');
	await button('Apply matches').click();
	await asked.getByRole('heading', {name:'Confirm 2 previewed matches?'}).waitFor();
	await asked.getByText('This updates Face events.', {exact:false}).waitFor();
	assert.match(await asked.locator('.facts').innerText(), /Reference photos added\s+None/);
	assert.ok(await asked.evaluate(el => el.scrollWidth <= el.clientWidth));
	await button('Cancel').click();
	await asked.waitFor({state:'detached'});
	assert.deepEqual(writes, ['rescan-unknowns/preview', 'jobs/first/cancel', 'jobs/first/resume']);
	await button('Apply matches').click();
	await button('Confirm 2 matches').click();
	await panel.getByText('2 confirmed').waitFor();
	assert.equal(writes[3], 'jobs/first/apply');
	assert.equal(writes.length, 4);
});

test('lost rescan reply recovers with a read and polling stops on exit', async t => {
	const {page} = await dashboard(t);
	let writes = 0, reads = 0;
	await page.route('**/face/admin/**', route => {
		if (route.request().method() === 'POST') {
			writes++;
			return route.abort();
		}
		reads++;
		return route.fulfill({json: {job: writes ? {
			job_id: 'first', status:'running', dry_run:true, total:2,
			totals: {processed: 1, matched: 1, no_match: 0, skipped_missing_snapshot: 0,
				conflicts:0, errors:0, contributed:0}
		} : null}});
	});
	await page.goto(origin + '/people/unknowns');
	await page.getByRole('button', {name:'Rescan faces'}).click();
	await page.getByRole('button', {name:'Check rescan status'}).click();
	await page.getByText('1 of 2 checked').waitFor();
	await page.locator('main nav').getByText('Face events').click();
	await page.getByRole('heading', {name:'Face events'}).waitFor();
	await page.waitForTimeout(1650);
	assert.equal(writes, 1);
	assert.equal(reads, 2);
});

test('best crop and opt-in appearances, exclusions, saved receipts and undo', async t => {
	const {page} = await dashboard(t,320);
	const row = {...face,id:priorId,revision:7,group_revision:evidence,appearances:3};
	const state = await reviews(page,[row]);
	row.thumb_jpeg = state.crop;
	const items = [priorId,robin.person_id,river.person_id].map(id => ({id,camera:row.camera,
		captured_at:row.captured_at,review_state:row.review_state,revision:7,evidence_id:evidence,crop_jpeg:state.crop}));
	const writes = [];
	await page.route('**/face/detections/*/related/v1*', route => {
		const req = route.request();
		if (req.method() === 'GET') return route.fulfill({json:{token:priorId,items}});
		const body = req.postDataJSON();
		writes.push(body);
		return route.fulfill({json:body.items.map(({id,command:c})=>({
			id,request_id:c.request_id,revision:c.expected_revision+1,action:c.action,
			review_state:c.action === 'undo' ? row.review_state : 'rejected',...empty,
			embedding_contributed:false,reference_id:null,removed:0,undo_request_id:c.undo_request_id ?? null
		}))});
	});
	await page.goto(origin+'/people/unknowns');
	await page.getByText('Best of 3 available photos').waitFor();
	await button(page,'Related appearances').click();
	const boxes = page.getByRole('checkbox');
	await boxes.nth(1).check();
	await boxes.first().uncheck();
	await boxes.nth(2).check();
	await page.getByText('2 selected · 1 excluded').waitFor();
	await button(page,'Ignore selected').click();
	assert.equal(writes.length,0);
	await button(page,'Confirm changes').click();
	await button(page,'Undo selected reviews').click();
	await button(page,'Confirm undo').click();
	await page.getByText('Selected appearances restored.').waitFor();
	assert.equal(writes.length,2);
	for (const body of writes) assert.deepEqual(body.items.map(i=>i.id),[robin.person_id, river.person_id]);
	assert.deepEqual(writes[1].items.map(i=>i.command.undo_request_id),writes[0].items.map(i=>i.command.request_id));
});

test('a changed group closes the preview and never repeats a write', async t => {
	const {page} = await dashboard(t);
	const row = {...face,id:priorId,revision:7,group_revision:evidence,appearances:2};
	const state = await reviews(page,[row]);
	row.thumb_jpeg = state.crop;
	let writes = 0;
	await page.route('**/face/detections/*/related/v1*', route => {
		if (route.request().method() === 'GET') return route.fulfill({json:{token:priorId,
			items:[priorId,robin.person_id].map(id => ({id,camera:row.camera,captured_at:row.captured_at,
				review_state:row.review_state,revision:7,evidence_id:evidence,crop_jpeg:state.crop}))}});
		writes++;
		return route.fulfill({status:409,json:{}});
	});
	await page.goto(origin+'/people/unknowns');
	await button(page,'Related appearances').click();
	// The cards behind the dialog have a checkbox each now: the appearances are the dialog's.
	await page.getByRole('dialog').getByRole('checkbox').last().check();
	const profile = page.getByRole('combobox', {name:'Existing profile'});
	await profile.press('End');
	await readableFocus(profile, 15);
	await cameraRender(page, 'related', profile);
	assert.equal(await profile.inputValue(), robin.person_id);
	await button(page,'Label selected').click();
	await button(page,'Confirm changes').click();
	await page.getByText(/Could not verify the group/).waitFor();
	assert.equal(await page.getByRole('dialog').count(),0);
	await button(page,'Refresh').click();
	await button(page,'Related appearances').waitFor();
	assert.equal(writes,1);
});

async function profileGallery(t, width = 390, populated = false) {
	const {page} = await dashboard(t, width);
	const state = await reviews(page);
	const camera = 'camera.porch';
	const person = {id:robin.person_id, name:robin.person_name, images:[], access_level:'guest',
		image_count:0, created_at:'2026-12-21T14:00:00Z'};
	const conditions = {angle:'front', lighting:'day', outdoor:true, hat:false};
	const proposal = {detection_id:priorId, revision:7, camera, conditions, review_state:'auto',
		reason:'weak_match', captured_at:person.created_at};
	state.preview = {...robin, review_state:'auto', actions:['correct','dismiss','add_reference']};
	state.actions = [];
	state.expiry = 60;
	const report = {...fixtures['/face/people/sample/gallery/v1'], person_id:person.id, suggestions:[proposal]};
	if (populated) {
		person.images = ['guided','detection_auto'].map((source, i) => ({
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
		if (body.action === 'approve') return route.fulfill({json:{...robin, id:priorId, action:'add_reference',
			revision:8, request_id:body.command.request_id, embedding_contributed:true, reference_id:river.person_id,
			review_state:'auto', removed:0, undo_request_id:null}});
		if (body.action === 'skip') return route.fulfill({json:{...base, action:'skip', detection_id:priorId}});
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

test('gallery verifies current suggestion, skips without dismissal and submits one v2 reference command', async t => {
	const {page, state, consent, save} = await profileGallery(t);
	const review = page.getByRole('button', {name:/Check face from camera.porch/});
	state.preview.revision = 8;
	await review.click();
	await page.getByRole('alert').waitFor();
	await button(page, 'Cancel').click();
	state.preview.revision = 7;
	await review.click();
	await consent.waitFor();
	assert.ok(await save.isDisabled());
	assert.deepEqual(state.actions, []);
	await button(page, 'Skip suggestion').click();
	await page.getByText(/Suggestion skipped/).waitFor();
	await review.click();
	await consent.check();
	await save.click();
	await page.getByText('Reference photo added for Robin.').waitFor();
	assert.deepEqual(state.actions[0], {action:'skip', detection_id:priorId, expected_revision:7});
	assert.equal(state.actions[1].action, 'approve');
	checkWrite({id:state.actions[1].detection_id,...state.actions[1].command},
		{action:'add_reference', person_id:robin.person_id}, priorId);
	assert.deepEqual(state.writes, []);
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
	assert.ok(await grant('Review faces').isChecked());
	assert.ok(await grant('People and detections').isChecked());
	assert.ok(!await grant('Camera snapshots').isChecked());
	await grant('People and detections').uncheck();
	assert.ok(!await grant('Review faces').isChecked());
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

test('saved views identify approved and automatic sources and a stale reference cannot confirm a save', async t => {
	const {page, state, consent, save} = await profileGallery(t, 1024, true);
	await page.getByText('Approved capture').waitFor();
	await page.getByText('Automatic', {exact:true}).waitFor();
	await page.getByText('camera.entry · right · daylight').waitFor();
	await button(page, 'Guide a new photo').click();
	await button(page, 'Capture one photo').click();
	await consent.check();
	await save.click();
	await page.getByText(/Could not verify the change/).waitFor();
	assert.equal(state.actions.length, 2);
});

// A page can fit while one control clips text or folds a word in half.
// Check the focused control and the actual text runs, including the
// wrapping value over a native select and the space for a number spinner.
// The Home Assistant stills list is under Settings of the Cameras pages,
// and is read from Home Assistant when it is asked for.
async function allCameras(page) {
	await page.goto(origin+'/cameras/settings');
	await page.getByRole('button',{name:'Manage cameras',exact:true}).click();
}

async function readableFocus(control, minFont) {
	const violations = await control.evaluate(async (el, minFont) => {
		await document.fonts.ready;
		const box = el.matches('select') ? el.parentElement : el;
		const rect = box.getBoundingClientRect();
		const style = getComputedStyle(box);
		const issues = [];
		if (document.activeElement !== el) issues.push('focus on ' + document.activeElement.tagName);
		if (style.outlineStyle === 'none') issues.push('missing focus outline');
		if (!box.contains(document.elementFromPoint(rect.x + rect.width/2, rect.y + rect.height/2))) issues.push('obscured');
		if (box.scrollWidth > box.clientWidth + 1 || box.scrollHeight > box.clientHeight + 1) issues.push('overflow');
		if (parseFloat(style.fontSize) < minFont || parseFloat(getComputedStyle(el).fontSize) < minFont)
			issues.push('small type');
		if (el.matches('input')) {
			const ctx = document.createElement('canvas').getContext('2d');
			ctx.font = style.fontWeight + ' ' + style.fontSize + ' ' + style.fontFamily;
			const room = el.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight) - 18;
			if (ctx.measureText(el.value).width > room) issues.push('clipped ' + el.value);
		} else {
			const text = el.matches('select') ? box.querySelector('span') : box;
			if (el.matches('select') && text.innerText !== el.selectedOptions[0].text) issues.push('wrong selection');
			const walker = document.createTreeWalker(text, NodeFilter.SHOW_TEXT);
			const range = document.createRange();
			for (let node = walker.nextNode(); node; node = walker.nextNode()) {
				for (const match of node.data.matchAll(/[^ \t\r\n]+/g)) {
					range.setStart(node, match.index);
					range.setEnd(node, match.index + match[0].length);
					const lines = range.getClientRects();
					if (lines.length !== 1 || lines[0].left < rect.left - 1 || lines[0].right > rect.right + 1)
						issues.push('split or clipped ' + match[0]);
				}
			}
		}
		return issues;
	}, minFont);
	assert.deepEqual(violations, [], control.toString() + ' ' + violations.join(', '));
}

for (const [width, scale] of cameraLayouts) {
	test(`review controls reflow and keep keyboard focus at ${width}px / ${scale}%`, async t => {
		const font = px => px * scale / 100;
		const resize = page => page.locator('html').evaluate((el, size) => el.style.fontSize = size, scale + '%');
		const {page} = await dashboard(t, width);
		const state = await reviews(page);
		const name = 'Avery Long Synthetic Family Name';
		await page.route('**/face/people', route => route.fulfill({json:[{id:robin.person_id, name}]}));
		await page.goto(origin + '/people/unknowns');
		await resize(page);
		const open = button(page, 'Review face');
		await open.focus();
		await readableFocus(open, font(13));
		await page.keyboard.press('Enter');
		const profile = page.getByRole('combobox', {name:'Label this face'});
		await profile.press('End');
		await readableFocus(profile, font(15));
		await page.keyboard.press('Tab');
		await readableFocus(button(page, 'Review label'), font(15));
		await page.keyboard.press('Enter');
		const dialog = page.getByRole('dialog');
		await dialog.getByText(name, {exact:true}).waitFor();
		assert.ok(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth));
		for (const name of ['Close','Back','Save label']) {
			await page.keyboard.press('Tab');
			await readableFocus(button(dialog, name), font(15));
		}
		await page.keyboard.press('Escape');
		await dialog.waitFor({state:'hidden'});
		await readableFocus(open, font(13));
		assert.deepEqual(state.writes, []);
	});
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
