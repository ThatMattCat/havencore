import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { fixtures } from './fixtures.js';
import { simulation } from './setup.js';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { entry, other, peer, summary, recap, reportAt, recorded } from './visits.js';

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
		'/permissions', '/people', '/people/sample', '/people/unknowns', '/people/detections', '/cameras', '/activity',
		'/playgrounds', ...['tts','stt','vision','comfy'].map(key => '/playgrounds/' + key)];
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
	await page.getByRole('button', {name:'Search pages'}).click();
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
	await page.getByText(/Events shown · 9\s+Needs review · 1/).waitFor();
	await cameraRender(page, 'detections', page.getByText(/Events shown · 9/));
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
	await page.getByText('Faces shown · 1').waitFor();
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
	await page.getByText(/Events shown · 3\s+Needs review · 0/).waitFor();
	assert.deepEqual(await page.locator('article .name').allTextContents(),
		['No usable face', 'Uncertain identity', 'Robin']);
	await page.locator('article button.thumb').first().click();
	await page.keyboard.press('Escape');
	await page.locator('main nav').getByText('Needs review').click();
	await page.getByText('Faces shown · 0').waitFor();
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
	await page.getByText(/Needs review · 0/).waitFor();
	await page.locator('main nav').getByText('Needs review').click();
	await page.getByText(/Photo unavailable/).waitFor();
	await page.getByText('Faces shown · 0').waitFor();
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
	const prompts = [];
	page.on('dialog', async dialog => {
		prompts.push(dialog.message());
		await dialog.accept(dialog.type() === 'prompt' ? 'wrong' : undefined);
	});
	await remove.click();
	await page.getByText(/confirmation text did not match/).waitFor();
	assert.match(prompts[0], /events outside this queue/);
	assert.match(prompts[1], /DELETE/);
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
	await page.getByText('Faces shown · 1').waitFor();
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
	page.once('dialog', dialog => dialog.dismiss());
	await button('Apply matches').click();
	assert.deepEqual(writes, ['rescan-unknowns/preview', 'jobs/first/cancel', 'jobs/first/resume']);
	page.once('dialog', dialog => dialog.accept());
	await button('Apply matches').click();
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

test('camera setup grants are independent and require an exact service ID', async t => {
	const {page} = await dashboard(t, 320);
	await page.goto(origin + '/permissions');
	await page.getByRole('switch', {name:'Camera setup'}).check();
	assert.equal(await page.getByRole('switch', {name:'Visit history'}).isChecked(), false);
	const camera = page.getByLabel('Setup cameras', {exact:true});
	await camera.fill('*');
	await camera.press('Enter');
	await page.getByText(/Enter a camera service ID/).waitFor();
	await camera.fill('demo_entry');
	await camera.press('Enter');
	await page.getByRole('button', {name:'Review changes'}).click();
	const dialog = page.getByRole('dialog');
	await dialog.getByText('Add Camera setup · demo_entry').waitFor();
	await dialog.getByRole('button', {name:'Cancel'}).click();
	await page.getByRole('button', {name:'Remove setup for demo_entry'}).click();
	assert.equal(await page.locator('#camera_configure .target').count(), 0);
});

test('visit targets use service IDs and removing history clears dependent selections', async t => {
	const {page} = await dashboard(t, 390);
	await page.goto(origin + '/permissions');
	await page.getByRole('switch', {name: 'Visit clips'}).check();
	assert.equal(await page.getByRole('switch', {name: 'Visit history'}).isChecked(), true);
	await page.getByRole('switch', {name: 'Sound labels'}).check();
	const camera = page.getByLabel('History cameras', {exact: true});
	await camera.fill('camera.entry');
	await camera.press('Enter');
	await page.getByText(/Enter a camera service ID/).waitFor();
	await camera.fill('demo_entry');
	await camera.press('Enter');
	for (const id of ['clip_read', 'sound_read']) {
		await page.locator('#' + id).getByRole('checkbox', {name: 'demo_entry'}).check();
	}
	await page.getByRole('button', {name: 'Review changes'}).click();
	const dialog = page.getByRole('dialog');
	for (const title of ['Visit history', 'Visit clips', 'Sound labels']) {
		await dialog.getByText('Add ' + title + ' · demo_entry').waitFor();
	}
	await dialog.getByRole('button', {name:'Cancel'}).click();
	await page.getByRole('button', {name:'Remove history for demo_entry'}).click();
	await camera.fill('demo_entry');
	await camera.press('Enter');
	assert.equal(await page.locator('#clip_read input:checked, #sound_read input:checked').count(), 0);
});

async function activity(t, width = 1366, report = null) {
	const visitId = report?.visit.visit_id ?? 'entry';
	const camera = report?.visit.camera ?? 'demo_entry';
	const {page} = await dashboard(t, width);
	const state = {queries:[], writes:[], requests:[], editable:true, status:200, errors:[], report};
	await page.addInitScript(() => {
		window.released = [];
		const revoke = URL.revokeObjectURL;
		URL.revokeObjectURL = url => { window.released.push(url); revoke.call(URL, url); };
	});
	await page.route(origin + '/api/camera-visits**', route => {
		const request = route.request();
		const {pathname, searchParams} = new URL(request.url());
		const path = pathname.slice('/api/camera-visits'.length);
		state.requests.push(path);
		if (request.headers()['x-havencore-dashboard'] !== 'camera-visits' || request.headers().authorization) state.errors.push(path);
		if (path === '/access') return route.fulfill({json:{schema_version:1,visit_cameras:[camera,'drive'],
			clip_cameras:state.report?.clips, people:state.report?.people, edit_cameras:state.editable ? ['demo_entry'] : []}});
		if (path === '') {
			state.queries.push(Object.fromEntries(searchParams));
			if (state.list) return route.fulfill(state.list(searchParams));
			const more = searchParams.has('after');
			const items = searchParams.get('camera') === 'drive' ? [peer] : more ? [other] : [state.report?.visit ?? entry];
			return route.fulfill({json:{schema_version:1, items:items.map(summary), next:more ? null : 'cursor'}});
		}
		if (path === '/recap') {
			const camera = searchParams.get('camera');
			const until = searchParams.get('until');
			if (camera === 'drive') return route.fulfill({status:503});
			if (until && until !== recap.since) state.errors.push('wrong boundary');
			return route.fulfill({json:until ? {...recap, until, since:'2030-04-01T00:00:00Z',
				visits:0, by_label:{}, gaps:0, encounters:[]} : recap});
		}
		if (path === '/older/wildlife/animal') {
			return route.fulfill({json:{...recap.encounters[0].preview, camera:recap.camera, schema_version:1,
				expires_at:state.expired ? '2000-01-01T00:00:00Z' : '2099-01-01T00:00:00Z',
				png:readFileSync('tests/wildlife.png','base64')}});
		}
		if (path.startsWith('/' + visitId + '/recordings/') && state.report) {
			const {visit, index, strokes, failure} = state.report;
			if (request.method() !== 'GET' || searchParams.get('camera') !== visit.camera ||
				searchParams.get('version') !== visit.path_version) state.errors.push('recording');
			if (failure) return route.fulfill({status:failure});
			const base = '/' + visitId + '/recordings/' + visit.recording.recording_id;
			if (path === base) {
				const annotations = searchParams.get('annotations') === 'true';
				state.annotated = annotations;
				return route.fulfill({json:annotations ? {...index, strokes} : index});
			}
			const part = index.parts.findIndex((_, i) => path === base + '/parts/' + i);
			if (part >= 0 && !searchParams.has('annotations')) {
				if (state.report.file) return route.fulfill({path:state.report.file(part)});
				return route.fulfill({path:part === 1 ? 'tests/synthetic.mp4' : 'tests/recording.mp4'});
			}
		}
		if (path === '/entry/paths' && state.report) {
			if (searchParams.get('version') !== state.report.visit.path_version) state.errors.push('stale path version');
			return route.fulfill({json:state.report.paths});
		}
		if (path === '/' + visitId) return route.fulfill({json:state.report?.visit ?? (state.unlinked ? {...entry,links:[]} : entry)});
		if (path === '/peer') return route.fulfill({json:peer});
		if (path === '/older') return route.fulfill({json:other});
		if (path.startsWith('/entry/evidence/')) {
			if (state.expired) return route.fulfill({status:404});
			return route.fulfill({path:'tests/synthetic.' + (path.endsWith('clip') ? 'mp4' : 'png')});
		}
		if (path === '/entry/move' && request.method() === 'POST') {
			state.writes.push(request.postDataJSON());
			if (!state.status) return route.abort();
			return route.fulfill({status:state.status, json:{schema_version:1,visit_id:'older'}});
		}
		state.errors.push(path);
		return route.abort();
	});
	t.after(() => assert.deepEqual(state.errors, []));
	await page.goto(origin + '/activity');
	const first = page.locator('#visit-' + visitId);
	await first.waitFor();
	return {page, state, first};
}

test('visit reviews require a displayed crop, bind the action and reject stale receipts', async t => {
	const {page, first, state} = await activity(t);
	const id = '263a5b18-88ad-4f33-a2a2-31e145820e55';
	const profile = 'cca748c7-ccef-4614-bc55-6cfaa85d85af';
	const crop = {...entry.evidence[1], evidence_id:id, review:{revision:0, proof:'f'.repeat(64)}};
	const row = {...entry, evidence:[entry.evidence[0], crop]};
	let updated;
	await page.route(origin + '/api/face/people', route => route.fulfill({json:[
		{id:'sample',name:'Robin'}, {id:profile,name:'Taylor'}
	]}));
	await page.route(origin + '/api/camera-visits/entry?*', route => route.fulfill({json:updated || row}));
	await page.route(origin + '/api/camera-visits/entry/reviews/**', route => {
		const request = route.request();
		assert.equal(request.method(), 'POST');
		assert.equal(request.headers()['x-havencore-dashboard'], 'camera-visits');
		assert.equal(request.headers().authorization, undefined);
		assert.ok(request.url().endsWith('/reviews/' + id + '?camera=demo_entry'));
		const command = request.postDataJSON();
		state.writes.push(command);
		const face = command.person_id ? {outcome:'identified',person_id:profile,reason:'owner_label'}
			: {outcome:'uncertain',reason:'dismissed'};
		updated = {...entry, observations:[{...entry.observations[0],face}], evidence:[]};
		return route.fulfill({json:{
			schema_version:1, id, revision:1, action:command.action,
			request_id:state.stale ? 'changed' : command.request_id, removed:0,
			review_state:command.person_id ? 'confirmed' : 'rejected', reference_id:null,
			embedding_contributed:false, undo_request_id:null,
			person_id:command.person_id ?? null, person_name:command.person_id ? 'Taylor' : null
		}});
	});
	const button = name => page.getByRole('button',{name,exact:true});
	async function show() {
		if (updated) {
			await first.click();
			updated = null;
		}
		await first.click();
		await page.getByAltText(/Thumbnail/).waitFor();
		assert.equal(await button('Dismiss face').count(),0);
		assert.equal(await page.locator('option').filter({hasText:/Review face/}).count(),1);
		await page.getByLabel('Still image').selectOption(id);
		await button('Dismiss face').waitFor();
	}
	await show();
	await page.getByLabel('Correct name').selectOption(profile);
	await cameraRender(page, 'visit-profile', page.getByLabel('Correct name'));
	await cameraRender(page, 'visit-review', button('Save label'));
	await button('Save label').press('Enter');
	await page.getByText(/Label saved/).waitFor();
	assert.equal(state.writes[0].action,'correct');
	assert.equal(state.writes[0].person_id,profile);
	assert.equal(state.writes[0].evidence_id,crop.review.proof);
	await show();
	await button('Dismiss face').click();
	await button('Cancel').click();
	assert.equal(state.writes.length,1);
	await button('Dismiss face').click();
	await button('Confirm dismissal').click();
	await page.getByText(/Face dismissed/).waitFor();
	assert.equal(state.writes[1].action,'dismiss');
	row.observations = [{...entry.observations[0],face:{outcome:'unmatched', quality:0.9}}, ...entry.observations.slice(1)];
	state.stale = true;
	await show();
	await page.getByLabel('Identify person').selectOption(profile);
	await button('Save label').click();
	await page.getByText(/Review could not be confirmed/).waitFor();
	assert.equal(state.writes[2].action,'label');
	assert.equal(state.writes.length,3);
});

test('visit filters use browser time, preserve the cursor and recheck both ends of a route', async t => {
	const {page, state, first} = await activity(t, 390);
	await page.getByRole('button',{name:'Filters'}).click();
	await page.getByLabel('Activity type').selectOption('knock');
	await page.getByLabel('Zone ID').fill('porch');
	await page.getByLabel('Starts from').fill('2030-04-03T08:00');
	await page.getByRole('combobox',{name:'Person',exact:true}).selectOption('sample');
	await page.getByLabel('Face outcome').selectOption('identified');
	await page.getByLabel('Crossing direction').selectOption('negative_to_positive');
	await page.getByRole('button',{name:'Apply'}).press('Enter');
	await page.getByRole('button',{name:'Load older visits'}).click();
	await page.locator('#visit-older').waitFor();
	assert.deepEqual(state.queries.at(-1), {
		camera:'demo_entry',limit:'25', label:'knock', zone:'porch', after:'cursor', person_id:'sample',
		outcome:'identified',direction:'negative_to_positive',since:await page.evaluate(()=>new Date('2030-04-03T08:00').toISOString())
	});
	await first.press('Enter');
	await page.getByRole('button',{name:/Open drive/}).click();
	await page.locator('#visit-peer[aria-expanded=true]').waitFor();
	assert.equal(state.requests.filter(p => p === '/entry').length, 2);
	state.unlinked = true;
	await page.getByRole('button',{name:/Open demo_entry/}).click();
	await page.getByText(/Visit or route unavailable/).waitFor();
	assert.equal(await page.locator('article').count(), 0);
});

test('keyboard sequence, silent clip, alternative crop, expiry, background clearing and narrow layouts', async t => {
	const {page, first, state} = await activity(t);
	await cameraRender(page, 'activity', first);
	await first.focus();
	await page.keyboard.press('Enter');
	const list = page.getByRole('region',{name:'Visit sequence'}).getByRole('listitem');
	await list.first().waitFor();
	assert.deepEqual((await list.allTextContents()).map(s => /Person 1|Knock 1|Coverage gap/.exec(s)?.[0]),
		['Person 1','Knock 1','Coverage gap','Person 1']);
	await list.getByText(/Duration unknown/).waitFor();
	await page.getByText(/Coverage interrupted · .*Duration unknown/).waitFor();
	await cameraRender(page, 'visit-summary', page.getByText(/Coverage interrupted ·/));
	await page.getByText(/Last observation ·/).waitFor();
	await page.getByText('Recorded alert decision unavailable. Delivery unknown.').waitFor();
	assert.equal(await page.getByText('Show object paths').count(),0);
	await page.getByText(/Closed · No further activity/).waitFor();
	await page.getByText(/Crossing · gate/).waitFor();
	await page.getByRole('link',{name:'Robin'}).waitFor();
	await page.locator('article img').waitFor();
	await page.keyboard.press('Tab');
	assert.equal(await page.getByLabel('Still image').evaluate(el=>el===document.activeElement), true);
	await page.keyboard.press('ArrowDown');
	await page.getByAltText(/Crop/).waitFor();
	await cameraRender(page, 'media', page.getByLabel('Still image'));
	await cameraRender(page, 'sequence', list.nth(2));
	await page.keyboard.press('Tab');
	await page.keyboard.press('Enter');
	const video = page.locator('video');
	await video.waitFor();
	assert.deepEqual(await video.evaluate(v=>[v.controls,v.muted,v.paused,v.src.startsWith('blob:')]),[true,true,true,true]);
	await video.evaluate(v=>v.play());
	await page.waitForFunction(()=>document.querySelector('video')?.currentTime > .01);
	const pixel = await video.evaluate(v => {
		v.pause();
		const context = document.createElement('canvas').getContext('2d');
		context.drawImage(v, 0, 0);
		return [...context.getImageData(40,20,1,1).data];
	});
	// Untagged lossless RGB decodes as green YUV in Chromium.
	assert.deepEqual(pixel, [28,32,52,255]);
	await page.getByText('Split or merge').press('Enter');
	for (const width of [320,390,768,1024,1366]) {
		await page.setViewportSize({width,height:844});
		const overflow = await page.locator('main').evaluate(async el => {
			await new Promise(requestAnimationFrame);
			return el.scrollWidth - el.clientWidth;
		});
		assert.ok(overflow < 2, 'overflow at ' + width + ': ' + overflow);
	}
	state.expired = true;
	await page.getByRole('button',{name:/Load silent clip/}).click();
	await page.getByText(/Evidence unavailable/).waitFor();
	assert.equal(await video.count(),0);
	assert.equal(await page.evaluate(()=>window.released.length),3);
	await page.evaluate(()=>window.dispatchEvent(new Event('pagehide')));
	await page.getByText(/History cleared/).waitFor();
	assert.equal(await page.locator('article').count(),0);
});

test('split confirmation uses a whole member and a stale merge clears the selection without replay', async t => {
	const {page, state, first} = await activity(t,320);
	await first.press('Enter');
	await page.getByText('Split or merge').press('Enter');
	await page.getByLabel('Move to a new visit').selectOption('track');
	const split = page.getByRole('button',{name:'Split visit'});
	await split.press('Enter');
	await page.keyboard.press('Escape');
	assert.equal(state.writes.length,0);
	await split.press('Enter');
	// Reopen before the browser dispatches the previous close event.
	await split.evaluate(button => new Promise(resolve => {
		const dialog = document.querySelector('dialog[open]');
		dialog.addEventListener('close', () => requestAnimationFrame(() => resolve()), {once:true});
		dialog.close();
		button.click();
	}));
	assert.equal(state.writes.length,0);
	await page.getByRole('button',{name:'Confirm split'}).press('Enter');
	await page.getByText(/Visit split/).waitFor();
	const common = {schema_version:1,camera:'demo_entry',expected:3};
	assert.deepEqual(state.writes,[{...common,action:'split',member_id:'track'}]);
	await page.getByRole('button',{name:'Load older visits'}).click();
	await page.locator('#visit-older').waitFor();
	await first.press('Enter');
	await page.getByText('Split or merge').press('Enter');
	await page.getByLabel('Merge entire visit into').selectOption('older');
	await page.getByRole('button',{name:'Merge visits'}).press('Enter');
	await page.getByRole('dialog').getByText(/Revision 6/).waitFor();
	state.status = 409;
	await page.getByRole('button',{name:'Confirm merge'}).press('Enter');
	await page.getByText(/A visit changed/).waitFor();
	assert.deepEqual(state.writes[1],{...common,action:'merge',target:'older',target_revision:6});
	assert.equal(await page.locator('article').count(),0);
	state.editable = false;
	await page.getByRole('button',{name:'Refresh'}).click();
	await first.press('Enter');
	await page.getByText(/grouping is read-only/).waitFor();
	assert.equal(state.writes.length,2);
});

test('lost visit reply requires a refresh, with no repeat submission', async t => {
	const {page, state, first} = await activity(t);
	state.status = 0;
	await first.click();
	await page.getByText('Split or merge').click();
	await page.getByLabel('Move to a new visit').selectOption('sound');
	await page.getByRole('button',{name:'Split visit'}).click();
	await page.getByRole('button',{name:'Confirm split'}).click();
	await page.getByText(/Save could not be confirmed/).waitFor();
	assert.equal(await page.locator('article img').count(),0);
	await page.getByRole('button',{name:'Refresh'}).click();
	await first.waitFor();
	assert.equal(state.writes.length,1);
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
	await page.getByRole('checkbox').last().check();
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

async function setupPage(t, width=1366, adapter='fixture') {
	const {page}=await dashboard(t,width);
	const reply=simulation();
	reply().cameras[0].adapter=adapter;
	const state={writes:[],fail:null};
	await page.route(origin+'/api/camera-setup',route=>{
		const request=route.request();
		assert.equal(request.headers()['x-havencore-dashboard'],'camera-setup');
		assert.ok(!request.headers().authorization);
		const body=request.postDataJSON();
		if (body) state.writes.push(body);
		if (state.ignorePause && body?.action==='pause') return route.fulfill({json:{schema_version:1,revision:body.expected+1}});
		if (state.fail && body?.action==='publish') return state.fail==='lost' ? route.abort() :
			route.fulfill({status:state.fail,json:{detail:'stale'}});
		return route.fulfill({json:reply(body)});
	});
	await page.goto(origin+'/cameras');
	await page.getByRole('button',{name:'Setup & profiles'}).press('Enter');
	await page.getByText('Camera setup',{exact:true}).waitFor();
	return {page,state};
}

test('setup tests private RTSP roles independently of HA availability',async t=>{
	const {page,state}=await setupPage(t,320,'rtsp');
	await page.getByText(/briefly opens the selected RTSP stream/).waitFor();
	await page.getByText(/Main and sub report availability only/).waitFor();
	await page.getByLabel(/^small ·/).selectOption('main');
	await page.getByRole('button',{name:'Test sub stream'}).click();
	await page.getByText(/640 × 360/).waitFor();
	await cameraRender(page, 'rtsp-probe', page.getByText(/briefly opens the selected RTSP stream/));
	assert.equal(state.writes.at(-1).draft.reverse_streams,false);
	await page.getByLabel('Swap sub and main streams').check();
	await page.getByRole('button',{name:'Test main stream'}).click();
	await page.getByText('main role · Private RTSP stream (sub input) · 1920 × 1080').waitFor();
	assert.equal(await page.getByText(/640 × 360/).count(),0);
	const body=state.writes.at(-1);
	assert.equal(body.role,'main');
	assert.equal(body.draft.reverse_streams,true);
	assert.ok(!JSON.stringify(body).includes('endpoint'));
	await page.getByRole('button',{name:'Preview changes'}).click();
	await page.getByText(/Publishing opens the private RTSP preview/).waitFor();
	await cameraRender(page, 'rtsp-preview', page.getByText(/Publishing opens the private RTSP preview/));
});

test('setup previews inheritance, stream roles, sound and quotas before a named revision',async t=>{
	const {page,state}=await setupPage(t,320);
	await cameraRender(page, 'setup', page.getByRole('navigation', {name:'Camera controls'}));
	await page.locator('summary').filter({hasText:'Home Assistant discovery'}).press('Enter');
	await page.getByText(/camera.sample_main/).waitFor();
	await page.getByRole('button',{name:'Test sub file'}).press('Enter');
	await page.getByText(/640 × 360/).waitFor();
	await page.getByText('sub role · Local video file (sub input) · 640 × 360').waitFor();
	await cameraRender(page, 'sources', page.getByText(/640 × 360/));
	await page.getByLabel(/^small ·/).selectOption('main');
	await page.getByLabel(/^Starting profile/).selectOption('driveway');
	await page.getByLabel(/^Samples per second/).clear();
	await page.getByLabel(/^Minimum object score/).fill('0.74');
	await page.getByLabel(/^Camera allowance/).fill('512');
	await page.getByLabel('Enable microphone analysis').check();
	await page.getByLabel('knock',{exact:true}).check();
	await page.getByLabel(/^Save as reusable/).fill('night');
	await page.getByRole('button',{name:'Preview changes'}).press('Enter');
	await page.getByText('Sample activity').waitFor();
	const body=state.writes.at(-1);
	assert.equal(body.action,'preview');
	assert.equal(body.draft.profile,'driveway');
	assert.deepEqual(body.draft.capture,{});
	assert.deepEqual(body.draft.sounds,['knock']);
	assert.equal(body.draft.max_bytes,536870912);
	assert.equal(body.draft.ha_inputs.find(i=>i.label==='main').id,'small');
	assert.equal(body.draft.min_score,.74);
	assert.equal(await page.locator('.review h3').first().evaluate(el=>document.activeElement===el),true);
	for (const width of [320,390,768,1366]) {
		await page.setViewportSize({width,height:844});
		const overflow=await page.locator('main').evaluate(async el=>{
			await new Promise(requestAnimationFrame);
			return el.scrollWidth-el.clientWidth;
		});
		assert.ok(overflow<2,'setup overflow '+overflow+' at '+width);
	}
	await page.getByLabel(/^New revision name/).fill('after_dark');
	assert.equal(await page.getByText('Confirm and save').count(),0);
	await page.getByRole('button',{name:'Preview changes'}).click();
	await page.getByText('Confirm and save').click();
	await page.getByText(/Saved entry at revision 3/).waitFor();
	assert.equal(state.writes.at(-1).review,'f'.repeat(64));
	await page.getByLabel(/^Operation/).selectOption('restore');
	await page.getByText('Compare revision',{exact:true}).click();
	await page.getByText('Confirm restore').click();
	await page.getByText(/Saved entry at revision 4/).waitFor();
	assert.equal(state.writes.at(-1).restore,2);
	await page.getByText('Pause shadow processing').click();
	await page.getByText(/Paused shadow processing for entry at revision 5.*routines continue/).waitFor();
	assert.deepEqual(state.writes.at(-1),{schema_version:1,expected:4,camera:'entry',action:'pause'});
	await page.getByText('Preview changes',{exact:true}).click();
	await page.getByText('Confirm and start').click();
	await page.getByText(/Saved entry at revision 6/).waitFor();
});

test('setup clears background state, reconciles conflict and never repeats an uncertain publish',async t=>{
	const {page,state}=await setupPage(t);
	for (const failure of [409,'lost']) {
		state.fail=failure;
		await page.getByText('Preview changes',{exact:true}).click();
		await page.getByText('Confirm and save').click();
		await page.getByText(failure===409?/Settings changed/:/Could not verify/).waitFor();
		assert.equal(await page.getByText('Confirm and save').count(),0);
		await page.getByRole('button',{name:'Refresh',exact:true}).click();
	}
	await page.getByText('Preview changes',{exact:true}).click();
	await page.getByText('Confirm and save').waitFor();
	await page.evaluate(()=>window.dispatchEvent(new Event('pagehide')));
	await page.getByText(/Setup cleared/).waitFor();
	assert.equal(await page.getByText('Confirm and save').count(),0);
	assert.equal(state.writes.filter(body=>body.action==='publish').length,2);
});

test('keyboard geometry edits, walk comparison, undo and camera isolation',async t=>{
	const {page,state}=await setupPage(t,320);
	const press=name=>page.getByRole('button',{name,exact:true}).press('Enter');
	const type=page.getByLabel('Shape type');
	await page.emulateMedia({colorScheme:'light'});
	await type.selectOption('zones');
	await press('New zone');
	await page.getByLabel(/^Zone name/).fill('side_gate');
	const vertex=page.getByRole('button',{name:'Vertex 1',exact:true});
	const x=page.getByRole('spinbutton',{name:'Vertex 1 X'});
	const y=page.getByRole('spinbutton',{name:'Vertex 1 Y'});
	await vertex.press('ArrowRight');
	await vertex.press('Shift+ArrowUp');
	await cameraRender(page, 'zones', vertex.locator('..'));
	assert.equal(await x.inputValue(),'0.26');
	assert.equal(await y.inputValue(),'0.199');
	await press('Undo edit');
	assert.equal(await y.inputValue(),'0.2');
	await press('Insert after 1');
	await page.getByLabel('Vertex 2 Y').fill('0.14');
	await press('Delete vertex 2');
	await press('Undo edit');
	assert.equal(await page.getByLabel('Vertex 2 Y').inputValue(),'0.14');
	await type.selectOption('lines');
	await press('Reverse endpoints');
	await type.selectOption('masks');
	await press('New exclusion');
	await page.getByLabel(/^Exclusion name/).fill('window');
	await press('Redraw shape');
	await type.selectOption('zones');
	await type.selectOption('masks');
	for (const [i,[u,v]] of [[.7,.2],[.9,.2],[.8,.7]].entries()) {
		await press('Add vertex');
		await page.getByLabel('Vertex '+(i+1)+' X').fill(String(u));
		await page.getByLabel('Vertex '+(i+1)+' Y').fill(String(v));
	}
	await press('Finish drawing');
	assert.equal(await page.getByRole('list',{name:'window vertices'}).getByRole('listitem').count(),3);
	await page.getByLabel('Walk along').selectOption('y');
	await page.getByLabel(/^Fixed X/).fill('0.75');
	await page.getByLabel('Reverse walk').press('Space');
	await press('Preview changes');
	await page.getByText('Walk replay').waitFor();
	await cameraRender(page, 'walk', page.getByText('Walk replay'));
	await page.getByText(/discard queued work/).waitFor();
	assert.equal(await page.getByText(/positive to negative/).count(),2);
	const body=state.writes.at(-1);
	assert.deepEqual(body.replay,{axis:'y',offset:.75,reverse:true});
	const shapes=body.draft.geometry;
	assert.deepEqual(shapes.lines[0].points,[[.2,.86],[.2,.2]]);
	assert.deepEqual(shapes.masks,[{id:'window',polygon:[[.7,.2],[.9,.2],[.8,.7]]}]);
	assert.equal(shapes.zones[1].id,'side_gate');
	assert.equal(shapes.zones[1].polygon.length,5);
	assert.ok(!('host_masks' in body.draft));
	await page.evaluate(()=>document.documentElement.style.fontSize='200%');
	for (const width of [320,768,1366]) {
		await page.setViewportSize({width,height:740});
		const overflow=await page.locator('main').evaluate(el=>el.scrollWidth-el.clientWidth);
		assert.ok(overflow<2,'geometry overflow '+overflow+' at '+width);
	}
	await press('Remove exclusion');
	assert.equal(await page.getByText('Confirm and save').count(),0);
	await press('Undo edit');
	await press('Preview changes');
	await press('Confirm and save');
	await page.getByText(/Saved entry at revision 3/).waitFor();
	await type.selectOption('masks');
	assert.equal(await page.getByLabel(/^Exclusion name/).inputValue(),'window');
	await press('Remove exclusion');
	await press('Preview changes');
	await page.getByText(/Previously hidden pixels/).waitFor();
	await page.getByRole('combobox',{name:'Camera',exact:true}).selectOption('drive');
	assert.equal(await page.getByText('Confirm and save').count(),0);
	assert.ok(await page.getByText('Undo edit').isDisabled());
	assert.equal(await page.getByLabel(/^Exclusion name/).count(),0);
});

test('draw a zone with single taps and invalidate the review when a point moves',async t=>{
	const {page,state}=await setupPage(t);
	const click=name=>page.getByRole('button',{name,exact:true}).click();
	await click('Redraw shape');
	const map=page.getByRole('button',{name:'Place next vertex'});
	await map.scrollIntoViewIfNeeded();
	const box=await map.boundingBox();
	for (const [u,v] of [[.2,.2],[.8,.2],[.5,.85]]) {
		await map.click({position:{x:box.width*u,y:box.height*v}});
	}
	await click('Finish drawing');
	await click('Preview changes');
	await page.getByText('Confirm and save').waitFor();
	const polygon=state.writes.at(-1).draft.geometry.zones[0].polygon;
	assert.equal(polygon.length,3);
	assert.ok(Math.abs(polygon[2][1]-.85)<.01);
	await page.getByRole('button',{name:'Move selected vertex'}).click({position:{x:40,y:40}});
	assert.equal(await page.getByText('Confirm and save').count(),0);
	await click('Undo edit');
	await click('Preview changes');
	await page.getByText('Confirm and save').waitFor();
	assert.deepEqual(state.writes.at(-1).draft.geometry.zones[0].polygon,polygon);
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

test('rule review binds explicit recipients and clears stale drafts on conflict or a lost save', async t => {
	const {page} = await setupPage(t, 320);
	const data = {
		schema_version:1, camera:'entry', revision:0,
		settings:{schema_version:1,delivery:'dry_run',timezone:'UTC',presence_max_age_s:300,rules:[]},
		options:['editor','phone','room'].map((kind,i)=>({
			target:{kind,pairing_id:'00000000-0000-4000-8000-00000000000'+i,assignment:i===2?'test':null},
			label:i===2?'Tablet':'Phone',area:i===2?'den':null,selected:false,opted_in:false
		}))
	};
	const result = {effective:'history',outcome:'history',household:{local:'23:00',mode:'away',presence:'away',source:'presence'},
		facts:{label:'person',count:1,identity:'unresolved',contact:'missing',spatial:[]},checks:[]};
	let last, fail, unchecked = false, saves = 0;
	await page.route(origin+'/api/camera-rules**', route => {
		const request = route.request(), headers = request.headers();
		assert.equal(headers['x-havencore-dashboard'],'camera-rules');
		assert.ok(!headers.authorization);
		const body = request.postDataJSON();
		if (!body) return route.fulfill({json:data});
		if (body.action === 'preview') {
			last = body;
			const blocked = body.settings.rules[0].id === 'yard';
			return route.fulfill({json:{...data,review:'fixture',unsupported:unchecked ? null : blocked ? {yard:'dwell'} : {},cases:[
				{case:'away',before:result,after:{...result,quiet:!blocked,facts_blocked:blocked,outcome:'priority',rule_id:body.settings.rules[0].id}}
			]}});
		}
		assert.deepEqual(body,{...last,action:'save',review:'fixture'});
		saves++;
		if (fail === 'lost') return route.abort();
		if (fail) return route.fulfill({status:409,json:{}});
		data.settings = body.settings;
		data.revision++;
		data.options[1].selected=true;
		return route.fulfill({json:data});
	});
	const button = name => page.getByRole('button',{name,exact:true}).press('Enter');
	await button('Rules and recipients');
	await button('Add rule');
	await cameraRender(page, 'policy', page.getByText(/Dry run only/));
	await page.getByRole('combobox',{name:'Outcome'}).selectOption({label:'Priority'});
	await page.getByRole('combobox',{name:'Movement'}).selectOption({label:'Dwell'});
	await page.getByLabel('Quiet hours',{exact:true}).check();
	await page.getByLabel(/Private alerts/).check();
	await button('Compare dry run');
	await page.getByText('Current → proposed').waitFor();
	assert.deepEqual(last.targets,[data.options[1].target]);
	assert.equal(last.settings.rules[0].zone,'porch');
	assert.equal(last.settings.rules[0].when.dwell_s,30);
	assert.equal(last.settings.rules[0].action.priority,'high');
	assert.equal(last.settings.quiet_hours.end,'07:00');
	const away = page.locator('summary').filter({hasText:/Away · History/});
	await page.keyboard.press('Tab');
	assert.ok(await away.evaluate(el => el === document.activeElement));
	await page.keyboard.press('Enter');
	await page.getByText('Proposed · person_1 · History (Priority held by quiet hours)').waitFor();
	await page.getByText('Example only · History (Priority held by quiet hours) · No alert sent').waitFor();
	await page.getByText('Away · person_1 · History (Priority held by quiet hours)', {exact:true}).waitFor();
	await page.getByText(/Saving the policy, phone consent and server activation/).waitFor();
	await cameraRender(page, 'rules', away);
	await cameraRender(page, 'recipients', page.getByText('Selected access'));
	for (const width of [320,390,768,1366]) {
		await page.setViewportSize({width,height:844});
		assert.ok(await page.locator('.rules').evaluate(el=>el.scrollWidth-el.clientWidth < 2),'overflow at '+width);
	}
	await page.getByLabel('Rule ID').fill('yard');
	assert.equal(await page.getByText('Current → proposed').count(),0);
	await button('Compare dry run');
	await page.getByText('yard · Unsupported condition · porch · Dwell 30 s').waitFor();
	await page.getByText(/Review and save again with verified inputs/).waitFor();
	assert.match(await away.innerText(), /History \(camera inputs unverified\)/);
	await cameraRender(page, "unsupported", page.getByText(/yard · Unsupported condition/));
	await button('Confirm and save rules');
	await page.getByText(/Policy saved with unverified inputs/).waitFor();
	unchecked = true;
	await button('Compare dry run');
	await page.getByText(/Camera inputs could not be verified/).waitFor();
	await page.getByText(/Review and save again with verified inputs/).waitFor();
	unchecked = false;
	await page.getByLabel('Rule ID').fill('supported');
	await button('Compare dry run');
	await button('Confirm and save rules');
	await page.getByText(/Policy revision saved. Phone consent and server activation are separate/).waitFor();
	for (fail of ['conflict','lost']) {
		await button('Compare dry run');
		await button('Confirm and save rules');
		await page.getByText(fail==='lost'?/Save unconfirmed/:/Revision, permissions/).waitFor();
		assert.equal(await page.getByLabel('Rule ID').count(),0);
		await button('Reload rules');
		await page.getByLabel('Rule ID').waitFor();
	}
	assert.equal(saves,4);
});

test('wildlife recap keeps the source visits, requests frames on demand and clears on hide', async t => {
	const {page, state} = await activity(t);
	const button = name => page.getByRole('button',{name});
	await button('Wildlife and activity recap').press('Enter');
	await page.getByText('Possible cat').waitFor();
	await page.getByText('Sensor only').waitFor();
	assert.equal(await button(/Open visit/).count(), 3);
	assert.ok(!state.requests.some(path => path.includes('/wildlife/')));
	await button('Show clip frame').click();
	const image = page.getByRole('img',{name:/Wildlife frame/});
	await image.waitFor();
	await image.evaluate(el => el.decode());
	for (const width of [1366, 768, 390, 320]) {
		await page.setViewportSize({width, height:844});
		assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
	}
	await button(/Open visit/).first().press('Enter');
	await page.locator('#visit-older[aria-expanded=true]').waitFor();
	await button('Back to recap').click();
	await page.getByText('Possible cat').waitFor();
	assert.equal(await image.count(), 0);
	await button('Earlier activity').click();
	await page.getByText(/No animal sightings/).waitFor();
	await button('Latest 24 hours').click();
	state.expired = true;
	await button('Show clip frame').click();
	await page.getByText('Frame unavailable or expired.').waitFor();
	assert.equal(await image.count(), 0);
	await page.getByRole('combobox', {name:'Camera', exact:true}).selectOption('drive');
	await page.getByText(/Recap unavailable/).waitFor();
	await page.getByRole('combobox', {name:'Camera', exact:true}).selectOption('demo_entry');
	await page.getByText('Possible cat').waitFor();
	await page.evaluate(() => window.dispatchEvent(new Event('pagehide')));
	await button('Resume history').waitFor();
	assert.equal(await page.getByText('Possible cat').count(), 0);
	assert.deepEqual(state.writes, []);
});

test('camera health isolates readings, distinguishes missing metrics and expires in view', async t => {
	const {page} = await dashboard(t);
	const long = 'very_long_synthetic_camera_name_by_the_back_gate';
	const cameras = ['entry', long, 'drive'];
	const reads = [];
	let mode = 'running';
	await page.route(origin + '/api/camera-visits/**', route => {
		const request = route.request();
		const {pathname,searchParams} = new URL(request.url());
		assert.equal(request.headers()['x-havencore-dashboard'], 'camera-visits');
		assert.ok(!request.headers().authorization);
		assert.equal(request.method(), 'GET');
		if (pathname.endsWith('/access')) return route.fulfill({json:{schema_version:1,visit_cameras:cameras}});
		assert.equal(pathname, '/api/camera-visits/health');
		const camera = searchParams.get('camera');
		reads.push(camera);
		if (mode === 'offline') return route.fulfill({status:503,json:{}});
		if (mode === 'denied') return route.fulfill({status:403});
		if (mode === 'missing') return route.fulfill({json:{schema_version:1,camera,status:'missing'}});
		const at = Date.now() - (mode === 'stale' ? 6000 : 50);
		const data = {schema_version:1, camera, observed_at:new Date(at).toISOString(),
			expires_at:new Date(at + (mode === 'short' ? 1100 : 5000)).toISOString()};
		if (camera === 'entry') Object.assign(data, {status:'running', last_sample:data.observed_at,
			last_scan:data.observed_at, started_at:new Date(at - 3600000).toISOString(),
			backend:'cpu',reason:'worker_lost',storage:'low_space',broker:'connected',
			sensor_inputs:3,sensor_offline:1,sensor_dropped:0,audio:{status:'off',dropped:0},
			stream:{preferred:'coral_usb',samples:156,repeated:0,scans:70,mean_scan_ms:42,
				lag_ms:24,gaps:3,pending:1,overwritten:2,timeouts:1,rate_limited:2,target_fps:5},
			recognition:{identified:4,unknown:2,no_face:3,no_frames:1,failed:0,rejections:{blur:2,too_small:1}}});
		else data.status = camera === long ? 'stalled' : 'paused';
		return route.fulfill({json:data});
	});
	await page.goto(origin + '/cameras');
	const button = name => page.getByRole('button',{name,exact:true});
	await button('Health').press('Enter');
	await page.getByText(/CPU fallback · Reduced rate/).waitFor();
	await page.getByText('Blurred image').waitFor();
	await page.getByText(/Scan gaps since restart · 3/).waitFor();
	await page.getByText('Sensors offline · 1').waitFor();
	await page.getByText(/Reduced rate · Coral worker disconnected/).waitFor();
	await page.getByText(/Last scan ·/).waitFor();
	await cameraRender(page, 'health', page.getByText(/CPU fallback · Reduced rate/));
	assert.equal(await page.locator('dl div').filter({hasText:'Repeated frames'}).locator('dd').innerText(), '0');
	for (const width of [1366,768,390,320]) {
		await page.setViewportSize({width,height:850});
		assert.equal(await page.evaluate(() => document.querySelector('main').scrollWidth <= document.querySelector('main').clientWidth), true);
	}
	await page.getByRole('combobox',{name:'Camera'}).selectOption(long);
	await page.getByText('Stream stalled',{exact:true}).waitFor();
	await cameraRender(page, 'stalled', page.getByText('Stream stalled',{exact:true}));
	await page.getByText('Recognition metrics unavailable.').waitFor();
	await page.getByText('Input and service metrics unavailable.').waitFor();
	assert.equal(await page.locator('p').filter({hasText:long}).innerText(), long);
	assert.equal(await page.getByText('Blurred image').count(),0);
	await page.getByRole('combobox',{name:'Camera'}).selectOption('drive');
	await page.getByText('Camera worker paused',{exact:true}).waitFor();
	assert.equal(await page.getByText('Stream quality').count(),0);
	mode = 'stale';
	await page.getByRole('combobox',{name:'Camera'}).selectOption('entry');
	await page.getByText('Report expired',{exact:true}).waitFor();
	assert.equal(await page.getByText('Blurred image').count(),0);
	mode = 'offline';
	await button('Refresh health').press('Enter');
	await page.getByText(/Camera health unavailable/).waitFor();
	mode = 'missing';
	await button('Refresh health').press('Enter');
	await page.getByText('No report available').waitFor();
	mode = 'denied';
	await button('Refresh health').press('Enter');
	await page.getByText(/health access denied/).waitFor();
	assert.equal(await page.getByRole('combobox',{name:'Camera'}).count(),0);
	mode = 'short';
	await button('Refresh health').press('Enter');
	await page.getByText(/Last report · Receiving frames/).waitFor();
	await page.evaluate(() => window.dispatchEvent(new Event('pagehide')));
	await page.getByText(/Health hidden/).waitFor();
	assert.equal(await page.getByText('Blurred image').count(),0);
	assert.deepEqual(reads,['entry',long,'drive','entry','entry','entry','entry','entry']);
});

test('calibration requires separate reviews and reads back after a lost reply', async t => {
	const {page} = await dashboard(t);
	const actions = [];
	const before = {detected:3, visitors:5, false_triggers:0, distractions:4};
	const after = {...before, detected:5};
	let revision = 1;
	let approved = 0;
	let conflict = false;
	await page.route(origin + '/api/camera-calibration', route => {
		const req = route.request();
		assert.equal(req.method(), 'POST');
		assert.equal(req.headers()['x-havencore-dashboard'], 'camera-calibration');
		assert.ok(!req.headers().authorization);
		const body = req.postDataJSON();
		const {action} = body;
		assert.equal(body.schema_version,1);
		actions.push(action);
		if (action === 'start') {
			assert.equal(body.example,'path');
			revision = 1;
		} else assert.equal(body.run,'run');
		const json = {simulation:true,schema_version:1,run:'run'};
		if (action === 'review') {
			assert.equal(body.expected,revision);
			assert.equal(body.operation,revision === 2 ? 'restore' : 'apply');
			json.review = 'proof' + revision;
			json.mode = body.mode;
		} else if (action === 'confirm') {
			assert.deepEqual(body,{schema_version:1,action,run:'run',review:'proof'+revision,approved:true});
			approved++;
			if (conflict) return route.fulfill({status:409,json:{}});
			revision++;
			if (revision === 2) return route.abort();
		}
		const saved = revision === 2;
		json.status = ['ready','applied','restored'][revision-1];
		json.preview = {
			current:{camera:'demo_path',entity:'number.demo_path_delay',control:'delay',revision,
				value:saved ? 500 : 750,minimum:0, maximum:3000, step:250, automations:['Path light','Gate alert']},
			baseline:saved ? after : before,
			change:{operation:saved ? 'restore':'apply',target:saved ? 750 : 500,projected:saved ? before : after}
		};
		return route.fulfill({json});
	});
	await page.goto(origin+'/cameras');
	const button = name => page.getByRole('button',{name,exact:true});
	// An unexpected example in the reply must never open a review.
	await page.route(origin+'/api/camera-calibration', route => route.fulfill({
		json:{schema_version:1,run:'test',simulation:true,preview:{current:{camera:'demo_garden'}}}
	}),{times:1});
	await button('Calibration').press('Enter');
	await page.getByText(/Simulation unavailable/).waitFor();
	assert.equal(await button('Review change').count(),0);
	await page.getByRole('combobox',{name:'Example'}).selectOption('path');
	await button('Review change').press('Enter');
	await page.getByText('Owner review').waitFor();
	assert.equal(await page.evaluate(() => document.activeElement.tagName),'H3');
	await page.getByText(/Path light · Gate alert/).waitFor();
	await page.getByText(/750 ms to 500 ms/).waitFor();
	for (const width of [1366,768,390,320]) {
		await page.setViewportSize({width,height:850});
		assert.ok(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth));
	}
	await button('Cancel').press('Enter');
	await button('Review change').press('Enter');
	assert.equal(approved,0);
	await button('Confirm simulated change').press('Enter');
	await page.getByText(/No verified reply/).waitFor();
	assert.equal(await button('Confirm simulated change').count(),0);
	await button('Check setting').press('Enter');
	await page.getByText(/Change verified · Read back 500 ms/).waitFor();
	assert.equal(approved,1);
	await button('Review restore').press('Enter');
	await page.getByText(/500 ms to 750 ms/).waitFor();
	await button('Confirm simulated restore').press('Enter');
	await page.getByText(/Restore verified · Read back 750 ms/).waitFor();
	conflict = true;
	await page.getByRole('combobox',{name:'Simulated response'}).selectOption('conflict');
	await button('Review change').press('Enter');
	await page.getByText(/Simulated response · Another editor/).waitFor();
	await button('Confirm simulated change').press('Enter');
	await page.getByText(/review expired or the setting changed/).waitFor();
	await button('Check setting').press('Enter');
	await button('Review change').press('Enter');
	await button('Confirm simulated change').waitFor();
	await page.evaluate(() => window.dispatchEvent(new Event('pagehide')));
	await page.getByText(/Simulation hidden/).waitFor();
	assert.equal(await button('Confirm simulated change').count(),0);
	assert.deepEqual(actions,['start','review','read','review','confirm','read','review','confirm','review','confirm','read','review']);
});

test('setup and rules keep the shadow source and pause scope visible across failures', async t => {
	const {page, state} = await setupPage(t,320);
	const button = name => page.getByRole('button',{name,exact:true});
	await page.getByText('Shadow worker · running · Revision 2').waitFor();
	state.ignorePause = true;
	await button('Pause shadow processing').click();
	await page.getByText(/Could not verify the change/).waitFor();
	assert.equal(await page.getByText(/Paused shadow processing/).count(),0);
	assert.equal(state.writes.length,1);
	state.ignorePause = false;
	await page.getByRole('combobox',{name:'Camera',exact:true}).selectOption('drive');
	await page.getByText(/Mirrored face service bursts · cpu/).waitFor();
	assert.equal(await page.getByRole('button',{name:/Test (sub|main)/}).count(),0);
	let code = 503;
	await page.route(origin+'/api/camera-rules**', route => route.fulfill({status:code,json:{}}));
	await button('Rules and recipients').click();
	await page.getByText(/Rules unavailable/).waitFor();
	code = 403;
	await button('Reload rules').click();
	await page.getByText(/Rule access denied/).waitFor();
	await page.getByText(/Pause stops this worker.*can still send alerts/).waitFor();
	await cameraRender(page, 'shadow-scope', button('Pause shadow processing'));
	await button('Pause shadow processing').click();
	await page.getByText(/Paused shadow processing for drive.*Face capture/).waitFor();
	assert.equal(state.writes.length,2);
	assert.equal(await button('Pause shadow processing').count(),0);
	await page.route(origin+'/api/camera-setup',route=>route.fulfill({status:code,
		json:code===200 ? {schema_version:1,cameras:[],history:[],profiles:[]} : {}}));
	await button('Refresh').click();
	await page.getByText(/setup access denied/).waitFor();
	code = 503;
	await button('Refresh').click();
	await page.getByText(/Shadow setup unavailable/).waitFor();
	code = 200;
	await button('Refresh').click();
	await page.getByText(/No eligible local sources/).waitFor();
	assert.ok(await button('Rules and recipients').isDisabled());
});

test('visit review explains poor, matched and expired views and clears after denial', async t => {
	const {page, first, state} = await activity(t,320);
	const person = entry.observations[0];
	const unmatched = {...person,face:{outcome:'unmatched',quality:0.98}};
	const crop = {...entry.evidence[1],review:{revision:0,proof:'a'.repeat(64)}};
	let row = {...entry,observations:[{...person,face:{outcome:'no_face',reason:'below_quality_floor'}}],evidence:[]};
	await page.route(origin+'/api/camera-visits/entry?*',route => route.fulfill({json:row}));
	await first.click();
	await page.getByText(/No usable face in this view/).waitFor();
	async function reopen(observations,evidence,expected) {
		await first.click();
		row = {...entry,observations,evidence};
		await first.click();
		await page.getByText(expected).waitFor();
		assert.equal(await page.locator('option').filter({hasText:/Review face/}).count(),0);
	}
	await reopen([unmatched,{...entry.observations[3],face:person.face}],[],/Another view of this track has a match/);
	await reopen([unmatched],[{...crop,expires_at:'2001-01-01T00:00:00Z'}],/Crop expired or unavailable/);
	assert.ok(!state.requests.some(path=>path.includes('/evidence/')));
	await first.click();
	row = {...entry,observations:[unmatched],evidence:[crop]};
	await page.route(origin+'/api/camera-visits/entry/evidence/**', route => route.fulfill({status:403}));
	await first.click();
	await page.getByText(/Visit access denied/).waitFor();
	assert.equal(await page.locator('article').count(),0);
	assert.equal(state.writes.length,0);
});

test('empty, offline and denied history never claim an outcome', async t => {
	const {page, first} = await activity(t);
	await first.click();
	await page.getByText(/Recorded alert decision unavailable/).waitFor();
	let code = 200;
	await page.route(origin+'/api/camera-visits/access',route=>route.fulfill({status:code,
		json:{schema_version:1,visit_cameras:[]}}));
	for (const [status,message] of [[200,/No cameras have visit history/],[503,/Visit history is unavailable/],[403,/Visit access denied/]]) {
		code = status;
		await page.getByRole('button',{name:'Refresh',exact:true}).click();
		await page.getByText(message).waitFor();
		assert.equal(await page.locator('article').count(),0);
	}
});

test('a displayed visit offer expires without a review write', async t => {
	const {page, first, state} = await activity(t);
	await page.clock.install();
	const at = await page.evaluate(() => Date.now());
	const crop = {...entry.evidence[1],expires_at:new Date(at+60000).toISOString(),review:{revision:0,proof:'a'.repeat(64)}};
	await page.route(origin+'/api/camera-visits/entry?*', route=>route.fulfill({json:{...entry,evidence:[crop]}}));
	await first.click();
	await page.getByRole('button',{name:'Dismiss face'}).waitFor();
	await page.clock.fastForward(61000);
	await page.getByText('Evidence expired.').waitFor();
	await page.getByText(/Crop expired or unavailable/).waitFor();
	assert.equal(await page.locator('article img').count(),0);
	assert.equal(await page.getByRole('button',{name:'Dismiss face'}).count(),0);
	assert.equal(state.writes.length,0);
});

// A page can fit while one control clips text or folds a word in half.
// Check the focused control and the actual text runs, including the
// wrapping value over a native select and the space for a number spinner.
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
	test(`camera controls reflow and keep keyboard focus at ${width}px / ${scale}%`, async t => {
		const font = px => px * scale / 100;
		const resize = page => page.locator('html').evaluate((el, size) => el.style.fontSize = size, scale + '%');
		const {page:setup} = await setupPage(t, width);
		await resize(setup);
		const nav = setup.getByRole('navigation', {name:'Camera controls'});
		await button(nav, 'Setup & profiles').press('Shift+Tab');
		for (const name of ['All cameras', 'Setup & profiles', 'Health', 'Calibration']) {
			await readableFocus(button(nav, name), font(14));
			await setup.keyboard.press('Tab');
		}
		await button(setup, 'New zone').press('Enter');
		const vertex = button(setup, 'Vertex 1');
		await vertex.press('ArrowRight');
		await vertex.press('Shift+ArrowUp');
		await readableFocus(vertex, font(15));
		for (const [axis, value] of [['X','0.26'], ['Y','0.199']]) {
			await setup.keyboard.press('Tab');
			const field = setup.getByLabel('Vertex 1 ' + axis);
			assert.equal(await field.inputValue(), value);
			await readableFocus(field, font(16));
		}
		await setup.keyboard.press('Tab');
		await readableFocus(button(setup, 'Delete vertex 1'), font(15));

		const {page:visits, first} = await activity(t, width);
		await resize(visits);
		await first.press('Enter');
		await visits.getByAltText(/Thumbnail/).waitFor();
		await readableFocus(first, font(16));
		assert.equal(await first.locator('time').evaluate(el => el.getClientRects().length), 1);
		await visits.keyboard.press('Tab');
		const picker = visits.getByLabel('Still image');
		await readableFocus(picker, font(15));
		await visits.keyboard.press('ArrowDown');
		await visits.getByAltText(/Crop/).waitFor();
		await readableFocus(picker, font(15));
		await visits.keyboard.press('Tab');
		await readableFocus(visits.getByRole('button', {name:/Load silent clip/}), font(15));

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
	await page.goto(origin+'/cameras');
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
	await page.route(origin+'/api/camera-setup',route => route.fulfill({status:503,json:{}}));
	await page.route(origin+'/api/cameras/camera.porch/preview', route => { writes++; return route.abort(); });
	await page.goto(origin+'/cameras');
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
	await button(page,'Setup & profiles').click();
	await button(page,'Show all cameras').click();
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
	await page.goto(origin+'/cameras');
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

async function measured(t, withClip = false) {
	const {page, state, first} = await activity(t);
	const path_version = 'a'.repeat(64);
	const row = {...entry, path_version, evidence:withClip ? [entry.evidence[2]] : [],
		observations:[...entry.observations, {...other.observations[0],observed_at:entry.started_at},
			{...entry.observations[3],id:'blur',face:{outcome:'no_face',reason:'low_sharpness'}}]};
	const track = {member_id:'track',anchor_id:'person',simplified:true,points:[
		{ms:0,x:.1,y:.7,start:true},{ms:800,x:.32,y:.52,start:false},{ms:1400,x:.41,y:.22,start:false},
		{ms:2000,x:.75,y:.28,start:true},{ms:7000,x:.85,y:.65,start:false}]};
	state.paths = {schema_version:1, camera:row.camera, visit_id:row.visit_id, path_version, next:null, items:[
		{member_id:'dog',anchor_id:'animal',simplified:false,points:[{ms:500,x:.4,y:.4,start:true}]}, track]};
	state.checks = 0;
	state.detail = row;
	await page.route(origin+'/api/camera-visits/entry?*',route => route.fulfill({json:row}));
	await page.route(origin+'/api/camera-visits/entry/paths?*',route => {
		state.checks++;
		const request = route.request();
		const params = new URL(request.url()).searchParams;
		if (request.headers().authorization || request.headers()['x-havencore-dashboard'] !== 'camera-visits' ||
			params.get('version') !== path_version || params.get('camera') !== row.camera) state.errors.push('paths');
		return route.fulfill({status:state.status, json:state.paths});
	});
	await first.press('Enter');
	await page.getByText(/The face was too blurry/).waitFor();
	await page.getByText(/Quality 0.97/).waitFor();
	const button = name => page.getByRole('button',{name, exact:typeof name === 'string'});
	if (withClip) {
		await button(/Load silent clip/).click();
		await page.waitForFunction(() => document.querySelector('video')?.readyState >= 1);
	}
	await button('Show object paths').press('Enter');
	await page.getByLabel('Tracked object').waitFor();
	return {page, state, button, panel:page.getByRole('region',{name:'Object paths'})};
}

test('measured paths keep breaks and single sightings readable without images', async t => {
	const {page, state, button, panel} = await measured(t);
	assert.equal(await panel.locator('line').count(),0);
	await panel.getByText(/1 of 1 · \+0.5s/).waitFor();
	await page.getByLabel('Tracked object').selectOption('track');
	assert.equal(await panel.locator('line').count(),3);
	assert.equal(await panel.locator('rect').count(),2);
	await panel.getByText(/7s span · 1 gap · Simplified/).waitFor();
	await page.getByRole('slider',{name:'Path position'}).press('ArrowRight');
	await panel.getByText(/2 of 5 · .*right and up/).waitFor();
	await cameraRender(page, 'object-path', panel.locator('svg:has(.marker)'));
	await page.getByText('Text path timeline').press('Enter');
	await button(/Gap · new start/).press('Enter');
	await panel.getByText(/4 of 5 · .*Gap/).waitFor();
	await button('Play path').press('Enter');
	await panel.getByText(/5 of 5/).waitFor();
	assert.equal(state.checks, 2);
	assert.equal(state.requests.some(path => path.includes('evidence')),false);
	state.paths.items = [];
	await button('Play path').click();
	await page.getByText(/No path available/).waitFor();
	assert.equal(await panel.locator('svg .marker').count(),0);
	await page.getByText(/Crossing · gate/).waitFor();
	state.status = 403;
	await button('Show object paths').click();
	await page.getByText(/Visit access denied/).waitFor();
	assert.equal(await page.locator('article').count(),0);
});

test('measured paths seek only same-member clip samples before its end and drop stale history', async t => {
	const {page, state, button, panel} = await measured(t,true);
	await button('Next point').press('Enter');
	await page.waitForFunction(() => Math.abs(document.querySelector('video').currentTime - .8) < .01);
	await page.getByText('Text path timeline').click();
	await button(/Gap · new start/).click();
	await panel.getByText(/outside the open clip/).waitFor();
	await page.getByLabel('Tracked object').selectOption('dog');
	await button(/0.5s · Start/).click();
	assert.equal(await page.locator('video').evaluate(video=>video.currentTime),.8);
	await page.getByLabel('Tracked object').selectOption('track');
	state.status = 409;
	await button('Play path').click();
	await page.getByText(/Visit changed or unavailable/).waitFor();
	assert.equal(await page.locator('video').count(),0);
	assert.equal(await page.evaluate(()=>window.released.length),1);
});

test('measured paths reject foreign anchors and malformed strokes', async t => {
	const {page, state, button, panel} = await measured(t);
	state.paths.items[1].anchor_id = 'sound';
	await page.getByLabel('Tracked object').selectOption('track');
	await button('Play path').click();
	await page.getByText(/Path unavailable/).waitFor();
	state.paths.items[1].anchor_id = 'person';
	state.paths.items[1].points[0].start = false;
	await button('Show object paths').click();
	await page.getByText(/Path unavailable/).waitFor();
	assert.equal(await panel.locator('svg .marker').count(),0);
});

test('measured paths release a withdrawn recording even while paused', async t => {
	const {page, state, panel} = await measured(t,true);
	state.detail.evidence = [];
	await page.getByText(/Evidence unavailable/).waitFor({timeout:20000});
	assert.equal(await panel.locator('svg .marker').count(),0);
	assert.equal(await page.locator('video').count(),0);
	assert.equal(await page.evaluate(()=>window.released.length),1);
	await page.getByText(/Crossing · gate/).waitFor();
});

test('two-pass report replaces Fluent in place and preserves only the same measured selection', async t => {
	const {page, first, state} = await activity(t, 1366, reportAt(1,'preliminary'));
	await page.clock.install();
	const slider = page.getByRole('slider',{name:'Path position'});
	const object = page.getByLabel('Tracked object');
	const sequence = page.getByRole('region',{name:'Visit sequence'});
	const name = sequence.getByRole('link',{name:'Robin'});
	const row = await first.elementHandle();
	assert.match(await first.innerText(), /Preliminary/);
	await first.press('Enter');
	await page.getByText('Preliminary report · 1 object track').waitFor();
	await page.getByText(/No face decision/).waitFor();
	assert.equal(await name.count(),0);
	await page.getByText('Show object paths').press('Enter');
	await slider.press('ArrowRight');
	assert.match(await slider.getAttribute('aria-valuetext'),/left/);
	await cameraRender(page, 'preliminary', first);
	async function advance(revision, stage, label, named = true) {
		state.report = reportAt(revision,stage,named);
		await page.clock.fastForward(10100);
		await page.getByText(new RegExp('^Revision ' + revision + ' ·')).waitFor();
		await object.waitFor();
		assert.equal(await row.evaluate(el => el.isConnected && el.ariaExpanded === 'true'),true);
		assert.match(await row.innerText(),label);
		await page.getByText('1 visit shown').waitFor();
	}
	await advance(2,'improved',/Improved/);
	await page.getByText('Improved report · 2 object tracks').waitFor();
	await sequence.getByText('3 observations').waitFor();
	await name.waitFor();
	assert.equal(await sequence.getByText('Person 1').count(),2);
	assert.equal(await object.inputValue(),'dog');
	assert.equal(await slider.inputValue(),'0');
	assert.equal(await object.evaluate(el => el === document.activeElement),true);
	await page.keyboard.press('ArrowDown');
	assert.equal(await object.inputValue(),'track');
	await slider.press('ArrowRight');
	assert.match(await slider.getAttribute('aria-valuetext'),/right/);
	await advance(3,'improved',/Improved/);
	assert.equal(await slider.inputValue(),'1');
	assert.equal(await slider.evaluate(el => el === document.activeElement),true);
	await advance(4,'mixed',/Mixed/);
	await page.getByText('Mixed report · 3 object tracks').waitFor();
	await sequence.getByText('Vehicle 1').waitFor();
	await cameraRender(page, 'mixed', page.getByText(/Mixed report/));
	await advance(5,'complete',/Complete/,false);
	await page.getByText('Complete report · 2 object tracks').waitFor();
	assert.equal(await object.inputValue(),'track');
	assert.equal(await sequence.getByRole('link').count(),0);
	assert.equal(await sequence.getByText('Vehicle 1').count(),0);
	assert.equal(await page.getByRole('button',{name:'Dismiss face'}).count(),0);
	assert.ok(!state.requests.some(path => path.includes('evidence')));
	assert.deepEqual(state.writes,[]);
});

test('two-pass closed reports improve after closure and recheck paths without a version change', async t => {
	const {page, first, state} = await activity(t,320,reportAt(2,'first_pass_only'));
	const refresh = page.getByRole('button',{name:'Refresh',exact:true});
	await first.press('Enter');
	await page.getByText(/First pass only report/).waitFor();
	await page.getByText(/Closed · No further activity/).waitFor();
	await page.getByText('Show object paths').press('Enter');
	const paths = page.getByRole('region',{name:'Object paths'});
	await paths.getByLabel('Tracked object').waitFor();
	state.report = reportAt(3,'complete');
	await refresh.press('Enter');
	await page.getByRole('link',{name:'Robin'}).waitFor();
	await paths.getByText(/Tracks changed/).waitFor();
	assert.equal(await refresh.evaluate(el => el === document.activeElement),true);
	await page.getByText(/No full crop available/).waitFor();
	state.report.paths.items = [];
	await refresh.press('Enter');
	await paths.getByText(/No path available/).waitFor();
	await page.getByText(/Crossing · gate/).waitFor();
	assert.equal(await paths.locator('svg .marker').count(),0);
	state.report = reportAt(4,'unknown_future_stage');
	delete state.report.visit.path_version;
	await refresh.press('Enter');
	await page.getByText(/Revision 4 ·/).waitFor();
	assert.equal(await page.getByText(/unknown_future_stage|report ·|Show object paths/).count(),0);
});

test('two-pass refresh rebuilds the filtered window and drops results revised during the read', async t => {
	const {page, first, state} = await activity(t,1366,reportAt(3,'complete'));
	const refresh = page.getByRole('button',{name:'Refresh',exact:true});
	const pageOf = (items,next=null) => ({json:{schema_version:1,items:items.map(summary),next}});
	await page.getByRole('button',{name:'Filters'}).click();
	await page.getByRole('combobox',{name:'Person',exact:true}).selectOption('sample');
	await page.getByLabel('Face outcome').selectOption('identified');
	await page.getByRole('button',{name:'Apply'}).press('Enter');
	await first.press('Enter');
	await page.getByRole('link',{name:'Robin'}).waitFor();
	await page.getByLabel('Activity type').selectOption('vehicle'); // unapplied draft
	const another = {...state.report.visit,visit_id:'recent'};
	state.list = params => params.has('after') ? pageOf([state.report.visit]) : pageOf([another],'fresh');
	await refresh.press('Enter');
	await page.getByText('2 visits shown').waitFor();
	assert.equal(await first.getAttribute('aria-expanded'),'true');
	const query = {camera:'demo_entry',limit:'25',person_id:'sample',outcome:'identified'};
	assert.deepEqual(state.queries.slice(-2),[query,{...query,after:'fresh'}]);
	assert.equal(await page.getByLabel('Activity type').inputValue(),'vehicle');
	let reads = 0;
	state.list = params => {
		if (params.has('after')) return pageOf([state.report.visit]);
		return ++reads === 1 ? pageOf([another],'new') : pageOf([another]);
	};
	await page.route(origin+'/api/camera-visits/entry?*',route => route.fulfill({json:reportAt(4,'complete',false).visit}));
	await refresh.press('Enter');
	await page.getByText(/Visit no longer in these results/).waitFor();
	await page.getByText('1 visit shown').waitFor();
	assert.equal(await first.count(),0);
	assert.equal(await page.getByRole('region',{name:'Visit sequence'}).count(),0);
	assert.equal(reads,2);
});

test('two-pass stale list cursor clears the selection and recovery starts on page one', async t => {
	const {page, first, state} = await activity(t,1366,reportAt(1,'preliminary'));
	await first.click();
	await page.getByRole('button',{name:'Load older visits'}).click();
	await page.getByText('2 visits shown').waitFor();
	assert.equal(await first.getAttribute('aria-expanded'),'true');
	state.list = params => params.has('after') ? {status:400} :
		{json:{schema_version:1,items:[summary(state.report.visit)],next:'obsolete'}};
	const refresh = page.getByRole('button',{name:'Refresh',exact:true});
	await refresh.click();
	await page.getByText(/History changed/).waitFor();
	assert.equal(await page.locator('article').count(),0);
	await refresh.click();
	await first.waitFor();
	assert.equal(state.queries.at(-1).after,undefined);
	assert.equal(await first.getAttribute('aria-expanded'),'false');
});

test('two-pass refresh keeps only the current crop, confirmation and grouping rights', async t => {
	const crop = {...entry.evidence[1],observation_id:'clear',review:{revision:1,proof:'a'.repeat(64)}};
	const report = reportAt(5,'complete');
	report.visit.evidence = [crop];
	report.visit.links = entry.links;
	const {page, first, state} = await activity(t,1366,report);
	await page.clock.install();
	await first.press('Enter');
	const button = name => page.getByRole('button',{name,exact:true});
	await button('Dismiss face').press('Enter');
	await button('Confirm dismissal').waitFor();
	await page.getByRole('button',{name:/Open drive/}).waitFor();
	state.report = reportAt(6,'complete');
	state.report.visit.evidence = [{...crop,review:{revision:2,proof:'b'.repeat(64)}}];
	await page.clock.fastForward(10100);
	await page.getByText(/Revision 6 ·/).waitFor();
	assert.equal(await button('Confirm dismissal').count(),0);
	assert.equal(await page.getByRole('button',{name:/Open drive/}).count(),0);
	assert.equal(await page.locator('article img').count(),1);
	await page.getByText('Split or merge').press('Enter');
	await page.getByLabel('Move to a new visit').selectOption('track');
	await button('Split visit').press('Enter');
	await button('Confirm split').waitFor();
	state.editable = false;
	state.report = reportAt(7,'first_pass_only');
	state.report.visit.evidence = [crop]; // orphaned owner, even with the old ID
	await page.clock.fastForward(10100);
	await page.getByText(/grouping is read-only/).waitFor();
	assert.equal(await page.getByRole('dialog').count(),0);
	assert.equal(await page.getByText('Split or merge').count(),0);
	assert.equal(await page.locator('article img, article a').count(),0);
	assert.equal(await button('Dismiss face').count(),0);
	assert.equal(await page.evaluate(() => window.released.length),1);
	assert.deepEqual(state.writes,[]);
});

test('two-pass clip stays paused on the same owner, camera withdrawal clears playback', async t => {
	const report = reportAt(3,'improved');
	report.visit.evidence = [entry.evidence[2]];
	const {page, first, state} = await activity(t,1366,report);
	await first.press('Enter');
	await page.getByRole('button',{name:/Load silent clip/}).click();
	await page.waitForFunction(() => document.querySelector('video')?.readyState >= 1);
	await page.getByText('Show object paths').press('Enter');
	const slider = page.getByLabel('Path position');
	await slider.press('ArrowRight');
	await page.waitForFunction(() => Math.abs(document.querySelector('video').currentTime - .8) < .01);
	state.report = reportAt(4,'complete');
	state.report.visit.evidence = [entry.evidence[2]];
	const refresh = page.getByRole('button',{name:'Refresh',exact:true});
	await refresh.press('Enter');
	await page.getByText(/Revision 4 ·/).waitFor();
	await slider.waitFor();
	assert.deepEqual(await page.locator('video').evaluate(v => [v.paused,v.currentTime]),[true,.8]);
	assert.equal(await slider.inputValue(),'1');
	assert.equal(await page.evaluate(() => window.released.length),0);
	await page.route(origin+'/api/camera-visits/access',route => route.fulfill({json:{schema_version:1,visit_cameras:['drive']}}));
	await refresh.press('Enter');
	await page.getByText(/Visit access denied/).waitFor();
	assert.equal(await page.locator('article, video, .marker').count(),0);
	assert.equal(await page.evaluate(() => window.released.length),1);
	assert.equal(await page.getByRole('heading',{name:'Camera visits'}).evaluate(el => el === document.activeElement),true);
});

test('two-pass refresh can recover a missing clip without retrying the transfer automatically', async t => {
	const report = reportAt(3,'complete');
	report.visit.evidence = [entry.evidence[2]];
	const {page, first, state} = await activity(t,1366,report);
	const load = page.getByRole('button',{name:/Load silent clip/});
	state.expired = true;
	await first.press('Enter');
	await load.click();
	await page.getByText(/Evidence unavailable/).waitFor();
	assert.equal(await load.count(),0);
	state.expired = false;
	await page.getByRole('button',{name:'Refresh',exact:true}).press('Enter');
	await load.waitFor();
	assert.equal(state.requests.filter(path => path.includes('/evidence/')).length,1);
	await load.press('Enter');
	await page.locator('video').waitFor();
	state.report.visit.evidence = [];
	await page.getByRole('button',{name:'Refresh',exact:true}).press('Enter');
	await page.getByText(/No saved clip/).waitFor();
	assert.equal(await page.locator('video').count(),0);
	assert.equal(await page.evaluate(() => window.released.length),1);
});

test('two-pass slow detail and path replies cannot replace a new selection or resurrect hidden data', {timeout:20000}, async t => {
	const {page, first, state} = await activity(t,1366,reportAt(1,'preliminary'));
	await page.getByRole('button',{name:'Load older visits'}).click();
	await page.locator('#visit-older').waitFor();
	await first.press('Enter');
	const refresh = page.getByRole('button',{name:'Refresh',exact:true});
	const old = state.report;
	const slow = pattern => new Promise(resolve => page.route(origin+pattern,route => resolve(route),{times:1}));
	const waiting = slow('/api/camera-visits/entry/paths?*');
	await page.getByText('Show object paths').press('Enter');
	const paths = await waiting;
	state.report = reportAt(3,'complete');
	await refresh.press('Enter');
	await page.getByLabel('Tracked object').waitFor();
	await paths.fulfill({json:old.paths});
	const slider = page.getByLabel('Path position');
	await slider.press('ArrowRight');
	assert.match(await slider.getAttribute('aria-valuetext'),/right/);
	const pending = slow('/api/camera-visits/entry?*');
	await refresh.press('Enter');
	const detail = await pending;
	await page.locator('#visit-older').press('Enter');
	await page.getByText(/Revision 6 ·/).waitFor();
	await detail.fulfill({json:old.visit});
	assert.equal(await first.getAttribute('aria-expanded'),'false');
	assert.equal(await page.locator('article a').count(),0);
	await first.press('Enter');
	await page.getByRole('link',{name:'Robin'}).waitFor();
	const hiding = slow('/api/camera-visits/entry?*');
	await refresh.press('Enter');
	const hidden = await hiding;
	await page.evaluate(() => window.dispatchEvent(new Event('pagehide')));
	await hidden.fulfill({json:state.report.visit});
	await page.getByText(/History cleared/).waitFor();
	assert.equal(await page.locator('article').count(),0);
});

test('two-pass path paging starts over after a concurrent publication and denial clears the report', async t => {
	const report = reportAt(3,'improved');
	const {page, first, state} = await activity(t,1366,report);
	const page1 = Array.from({length:16},(_,i) => {
		const id = 'a' + String(i).padStart(2,'0');
		report.visit.observations.push({...other.observations[0],id,member_id:id});
		return {...report.paths.items[0],member_id:id,anchor_id:id};
	});
	report.paths.items = page1;
	report.paths.next = 'a15';
	await first.press('Enter');
	await page.getByText('Show object paths').press('Enter');
	await page.route(origin+'/api/camera-visits/entry/paths?*',route => {
		const params = new URL(route.request().url()).searchParams;
		assert.equal(params.get('after'),'a15');
		assert.equal(params.get('version'),report.visit.path_version);
		state.report = reportAt(4,'complete');
		return route.fulfill({status:409});
	},{times:1});
	await page.getByText('More paths').press('Enter');
	await page.getByText(/Revision 4 ·/).waitFor();
	assert.equal(await page.locator('.marker').count(),0);
	await page.getByText('Show object paths').press('Enter');
	await page.getByLabel('Tracked object').waitFor();
	await page.route(origin+'/api/camera-visits/entry/paths?*',route => route.fulfill({status:403}));
	await page.getByText('Play path').press('Enter');
	await page.getByText(/Visit access denied/).waitFor();
	assert.equal(await page.locator('article').count(),0);
	assert.deepEqual(state.writes,[]);
});

test('two-pass refresh follows only new path cursors and resets a replaced measurement', async t => {
	const {page, first, state} = await activity(t,1366,reportAt(2,'improved'));
	await first.press('Enter');
	await page.getByText('Show object paths').press('Enter');
	const object = page.getByLabel('Tracked object');
	await object.selectOption('track');
	const slider = page.getByLabel('Path position');
	await slider.press('ArrowRight');
	const cursors = [];
	await page.route(origin+'/api/camera-visits/entry/paths?*',route => {
		const {visit,paths} = state.report;
		const params = new URL(route.request().url()).searchParams;
		assert.equal(params.get('version'),visit.path_version);
		cursors.push(params.get('after'));
		if (!params.has('after')) return route.fulfill({json:{...paths,items:paths.items.slice(0,16),next:paths.items[15].member_id}});
		return route.fulfill({json:{...paths,items:paths.items.slice(16)}});
	});
	for (const revision of [3,4]) {
		state.report = reportAt(revision,'complete');
		const {visit,paths} = state.report;
		for (let n = 15; n >= 0; n--) {
			const id = 'a' + revision + String(n).padStart(2,'0');
			visit.observations.unshift({...other.observations[0],id,member_id:id});
			paths.items.unshift({...paths.items[0],member_id:id,anchor_id:id});
		}
		if (revision === 4) paths.items.at(-1).points[1].x = .6;
		await page.getByRole('button',{name:'Refresh',exact:true}).press('Enter');
		await page.getByText(new RegExp('Revision ' + revision + ' ·')).waitFor();
		await page.getByText('First paths').waitFor();
		assert.equal(await object.inputValue(),'track');
		assert.equal(await slider.inputValue(),revision === 3 ? '1' : '0');
	}
	await page.getByText(/Measurements changed/).waitFor();
	assert.deepEqual(cursors,[null,'a315',null,'a415']);
});

test('two-pass explicit refresh wins a delayed poll and failed access clears an idle report', {timeout:20000}, async t => {
	const {page, first, state} = await activity(t,1366,reportAt(1,'preliminary'));
	await page.clock.install();
	await first.press('Enter');
	await page.getByText(/Preliminary report/).waitFor();
	const pending = new Promise(resolve => page.route(origin+'/api/camera-visits/entry?*',route => resolve(route),{times:1}));
	await page.clock.fastForward(10100);
	const obsolete = await pending;
	state.report = reportAt(3,'complete');
	await page.getByRole('button',{name:'Refresh',exact:true}).press('Enter');
	await page.getByRole('link',{name:'Robin'}).waitFor();
	await obsolete.fulfill({json:reportAt(2,'improved',false).visit});
	assert.match(await first.innerText(),/Complete/);
	await page.route(origin+'/api/camera-visits/entry?*',route => route.fulfill({status:401}));
	await page.clock.fastForward(10100);
	await page.getByText(/Visit access denied/).waitFor();
	assert.equal(await page.locator('article').count(),0);
	assert.equal(await page.getByRole('link',{name:'Robin'}).count(),0);
	assert.deepEqual(state.writes,[]);
});

async function recording(t, report = recorded(), width = 1366) {
	const {page, first, state} = await activity(t, width, report);
	await first.press('Enter');
	const panel = page.getByRole('region', {name:'Event recording'});
	const button = name => panel.getByRole('button', {name, exact:true});
	const slider = panel.getByRole('slider', {name:'Recording position'});
	const video = panel.locator('video');
	async function ready(ms) {
		await panel.locator('button[aria-disabled=false]').first().waitFor();
		await panel.locator('input[aria-valuetext="+' + ms / 1000 + 's"]').waitFor();
	}
	async function seek(ms) {
		await slider.fill(String(ms));
		await ready(ms);
	}
	async function open() {
		await button('Open recording').press('Enter');
		await ready(0);
	}
	return {page, panel, state, first, button, slider, video, open, ready, seek};
}

test('recording opens clean and seeks on the original clock, including gaps and adjacent parts', async t => {
	const {page, panel, state, button, slider, video, open, ready, seek} = await recording(t);
	assert.equal(state.requests.some(p => p.includes('recordings')),false);
	await open();
	assert.equal(state.annotated,false);
	assert.equal(await video.evaluate(v => v.muted && v.paused && v.videoWidth === 640),true);
	await slider.press('ArrowRight');
	await ready(100);
	await slider.press('ArrowRight');
	await ready(200);
	assert.equal(await video.evaluate(v => v.currentTime),.2);
	assert.equal(await panel.getByText(/Robin/).count(),0);
	assert.equal(state.requests.filter(p => p.endsWith('/parts/0')).length,1);
	assert.equal(state.requests.filter(p => p.endsWith('/original')).length,3);
	await seek(2000);
	await panel.getByText('Video gap · +2s to +2.3s').waitFor();
	assert.equal(await video.getAttribute('src'),null);
	await button('Play next part').press('Enter');
	await button('Pause').waitFor();
	await button('Pause').press('Space');
	assert.equal(await video.evaluate(v => v.videoWidth),240);
	await seek(4000);
	assert.equal(await video.evaluate(v => v.currentTime),1.7);
	await button('Play').press('Enter');
	await page.waitForFunction(() => document.querySelector('video')?.videoWidth === 640);
	await button('Pause').press('Enter');
	await seek(1800);
	await button('Play').press('Enter');
	await panel.getByText(/Video gap ·/).waitFor();
	assert.equal(await page.evaluate(() => window.released.length),4);
	await seek(0);
	await button('Close recording').press('Enter');
	assert.equal(await video.count(),0);
	assert.equal(await page.evaluate(() => window.released.length),5);
	assert.deepEqual(state.writes,[]);
});

test('recording overlays fit the displayed picture and use only the current measured stroke', async t => {
	const {page, panel, button, video, open, ready, seek} = await recording(t);
	await open();
	await seek(400);
	const url = await video.getAttribute('src');
	// Check the actual decoded image underneath the two overlay locations.
	assert.equal(await video.evaluate(v => {
		const c = document.createElement('canvas');
		c.width = v.videoWidth;
		c.height = v.videoHeight;
		const ctx = c.getContext('2d');
		ctx.drawImage(v,0,0);
		return ctx.getImageData(192,146,1,1).data[0] > 200 && ctx.getImageData(470,220,1,1).data[2] > 160;
	}),true);
	await button('Boxes').press('Space');
	await ready(400);
	const boxes = panel.locator('.box');
	assert.equal(await boxes.count(),2);
	assert.equal(await panel.getByText(/Robin/).count(),0);
	await button('Labels').press('Enter');
	await ready(400);
	await panel.getByText('Robin · 94% class confidence · 0.4s measured').waitFor();
	await panel.getByText('Possible cat · 87% class').waitFor();
	assert.equal(await video.getAttribute('src'),url);
	async function checkBox(left,top,width,height) {
		const image = await video.boundingBox();
		const box = await boxes.first().boundingBox();
		for (const [actual,expected] of [[box.x-image.x,left*image.width],[box.y-image.y,top*image.height],
			[box.width,width*image.width],[box.height,height*image.height]]) assert.ok(Math.abs(actual-expected) < 1);
	}
	await checkBox(.25,.25,.1,.5);
	await cameraRender(page, 'recording-labels', video);
	await page.setViewportSize({width:320,height:844});
	await checkBox(.25,.25,.1,.5);
	await seek(600);
	assert.equal(await boxes.count(),1);
	await seek(800);
	assert.equal(await boxes.count(),0);
	await seek(1000);
	assert.equal(await boxes.count(),1);
	assert.equal(await panel.getByText(/Robin/).count(),0);
	await seek(2300);
	await checkBox(0,0,.25,.25);
	await seek(200);
	await button('Boxes').press('Enter');
	await ready(200);
	assert.equal(await boxes.count(),0);
	await panel.getByText('Robin · 94%').waitFor();
	await button('Labels').press('Enter');
	await ready(200);
	assert.equal(await panel.getByText(/Robin/).count(),0);
});

test('recording path still keeps direction, breaks, measured offsets and a keyboard timeline', async t => {
	const {page, panel, state, button, video, open, ready} = await recording(t);
	await open();
	await button('Path overview').press('Enter');
	const subject = panel.getByLabel('Recorded subject');
	await ready(1000);
	await subject.press('ArrowDown');
	await ready(400);
	assert.equal(await panel.locator('svg rect').count(),1);
	await subject.press('ArrowUp');
	await ready(1000);
	assert.equal(await video.evaluate(v => v.paused && v.currentTime === 1),true);
	assert.equal(await panel.locator('polyline[marker-end]').count(),2);
	assert.equal(await panel.locator('svg rect').count(),3);
	await cameraRender(page,'recording-path',video);
	await panel.getByText('Recorded path timeline').press('Enter');
	await button('+0.4s · right · 30% across, 75% down').press('Enter');
	await ready(400);
	assert.equal(await video.evaluate(v => v.currentTime),.4);
	assert.equal(await panel.getByText(/Gap · new start/).count(),2);
	await panel.getByText(/\+2.3s · Gap/).press('Enter');
	await ready(2300);
	assert.equal(await video.evaluate(v => v.currentTime),0);
	assert.equal(await video.evaluate(v => v.videoWidth),240);
	state.report.paths.items = [];
	await button('Path overview').press('Enter');
	await ready(2300);
	await button('Path overview').press('Enter');
	await panel.getByText(/No matching measurements/).waitFor();
	assert.equal(await panel.locator('polyline').count(),0);
	await button('Play').press('Enter');
	await button('Pause').waitFor();
});

test('recording stays clean through delayed analysis and drops superseded media and names', async t => {
	const {page, panel, state, button, video, open, ready, seek} = await recording(t, recorded(3,'first_pass_only'), 320);
	await page.clock.install();
	await open();
	await button('Path overview').press('Enter');
	await panel.getByText(/No matching measurements/).waitFor();
	assert.equal(state.requests.includes('/entry/paths'),false);
	assert.equal(await panel.locator('polyline').count(),0);
	await button('Play').press('Enter');
	await button('Pause').waitFor();
	await button('Pause').press('Enter');
	state.report = recorded();
	await page.clock.fastForward(10100);
	await page.getByText(/Complete report/).waitFor();
	await button('Open recording').waitFor();
	assert.equal(await video.count(),0);
	assert.equal(await page.evaluate(() => window.released.length),1);
	await open();
	await seek(200);
	await button('Labels').press('Enter');
	await ready(200);
	await panel.getByText('Robin · 94%').waitFor();
	state.report.strokes[0].person_name = 'New profile';
	await page.clock.fastForward(9100);
	await panel.getByText(/measurements changed/).waitFor();
	assert.equal(await panel.getByText(/Robin|New profile/).count(),0);
	assert.equal(await video.count(),0);
	await open();
	await seek(200);
	await button('Labels').press('Enter');
	await panel.getByText('New profile · 94%').waitFor();
	state.report = recorded(5);
	delete state.report.visit.recording;
	await page.getByRole('button',{name:'Refresh', exact:true}).press('Enter');
	await page.getByText(/Revision 5 ·/).waitFor();
	assert.equal(await panel.count(),0);
	assert.equal(await page.evaluate(() => window.released.length),3);
});

test('recording checks history, clip and identity independently and releases on a denied seek', async t => {
	const fixture = recorded();
	fixture.clips = ['drive'];
	fixture.people = false;
	const {page, panel, state, button, open, ready, seek, slider} = await recording(t, fixture);
	const refresh = page.getByRole('button',{name:'Refresh',exact:true});
	await page.getByText(/Complete report/).waitFor();
	assert.equal(await panel.count(),0);
	fixture.clips = ['demo_entry'];
	await refresh.press('Enter');
	await open();
	await seek(400);
	await button('Labels').press('Enter');
	await ready(400);
	await panel.getByText('Possible cat · 87%').waitFor();
	assert.equal(await panel.getByText(/Robin/).count(),0);
	fixture.people = true;
	fixture.strokes[0].identity_observation_id = 'animal';
	await refresh.press('Enter');
	await open();
	await seek(400);
	await button('Labels').press('Enter');
	await ready(400);
	assert.equal(await panel.getByText(/Robin/).count(),0);
	fixture.failure = 403;
	await slider.press('ArrowRight');
	await page.getByText(/Visit access denied/).waitFor();
	assert.equal(await page.locator('article').count(),0);
	assert.equal(await page.evaluate(() => window.released.length),2);
	assert.deepEqual(state.writes,[]);
});

test('recording discards withdrawn paths, malformed coverage and failed annotation reads', async t => {
	const {page, panel, state, button, video, open, ready} = await recording(t);
	await page.clock.install();
	await open();
	await button('Path overview').press('Enter');
	await ready(1000);
	state.report.paths.items = [];
	await page.clock.fastForward(9100);
	await panel.getByText(/measurements changed/).waitFor();
	assert.equal(await video.count(),0);
	state.report.index.gaps = [];
	await button('Open recording').press('Enter');
	await panel.getByText(/Recording unavailable/).waitFor();
	assert.equal(await video.count(),0);
	state.report = recorded();
	state.report.strokes[0].samples[0].box[2] = 1.1;
	await open();
	await button('Boxes').press('Enter');
	await panel.getByText(/Measurements unavailable/).waitFor();
	assert.equal(await video.count(),0);
	await open();
	state.report.failure = 503;
	await page.clock.fastForward(9100);
	await panel.getByText(/Recording unavailable/).waitFor();
	assert.equal(await video.count(),0);
	assert.equal(await page.evaluate(() => window.released.length),3);
	await page.getByText(/Crossing · gate/).waitFor();
});

test('recording shows missing video, checks expiry locally and clears even a pending transfer on hide', async t => {
	const fixture = recorded();
	fixture.index.parts = [];
	fixture.index.gaps = [[0,6300]];
	const {page, panel, state, button, video, open} = await recording(t,fixture);
	await page.clock.install();
	await button('Open recording').press('Enter');
	await panel.getByText(/No video available/).waitFor();
	assert.equal(state.requests.some(p => p.includes('/parts/')),false);
	await button('Close recording').press('Enter');
	const refresh = page.getByRole('button',{name:'Refresh',exact:true});
	state.report = recorded(5);
	const expiry = new Date(await page.evaluate(() => Date.now()) + 6000).toISOString();
	state.report.visit.recording.expires_at = state.report.index.expires_at = expiry;
	await refresh.press('Enter');
	await page.getByText(/Revision 5 ·/).waitFor();
	await open();
	await page.clock.fastForward(6100);
	await panel.getByText('Recording expired.').waitFor();
	assert.equal(await video.count(),0);
	assert.equal(await page.evaluate(() => window.released.length),1);
	state.report = recorded(6);
	await refresh.press('Enter');
	await page.getByText(/Revision 6 ·/).waitFor();
	let intercepted;
	const transfer = new Promise(resolve => intercepted = resolve);
	await page.route('**/recordings/*/parts/**', route => intercepted(route));
	await button('Open recording').press('Enter');
	await panel.getByText(/Checking recording/).waitFor();
	const pending = await transfer;
	await page.evaluate(() => window.dispatchEvent(new Event('pagehide')));
	await page.getByText(/History cleared/).waitFor();
	await pending.fulfill({path:'tests/recording.mp4'});
	await page.getByRole('button',{name:'Resume history'}).waitFor();
	assert.equal(await panel.count(),0);
	assert.equal(await page.evaluate(() => window.released.length),1);
});

test('recording follows the measured pictures while playing and never labels a gap or later stroke', async t => {
	const {page, panel, button, video, open, ready} = await recording(t);
	await open();
	for (const option of ['Boxes','Labels']) {
		await button(option).press('Enter');
		await ready(0);
	}
	await video.evaluate(v => {
		const numbers = v.closest('section');
		const slider = numbers.querySelector('input');
		window.samples = {};
		function inspect() {
			const box = numbers.querySelector('.box');
			window.samples[slider.value] = [box?.style.left ?? '', numbers.innerText.includes('Robin')];
			if (v.src) requestAnimationFrame(inspect);
		}
		inspect();
	});
	await button('Play').press('Enter');
	await panel.getByText(/Video gap ·/).waitFor();
	const samples = await page.evaluate(() => window.samples);
	// Chromium may drop individual pictures. Check every reported position,
	// including both reliable runs and unmeasured time.
	const times = Object.keys(samples).map(Number);
	assert.ok(times.some(ms => ms >= 200 && ms < 800));
	assert.ok(times.some(ms => ms >= 1000 && ms < 1600));
	assert.ok(times.some(ms => ms >= 1600 && ms < 2000));
	for (const ms of times) {
		const named = ms >= 200 && ms < 800;
		const measured = named || (ms >= 1000 && ms < 1600);
		assert.deepEqual(samples[ms], [measured ? (5 + ms / 20) + '%' : '', named], 'at ' + ms);
	}
	assert.equal(await panel.locator('.box').count(),0);
	assert.equal(await panel.getByText(/Robin/).count(),0);
});

test('recording starts after a leading gap and drops a stale version before playing again', async t => {
	const report = recorded();
	report.index.parts.shift();
	report.index.gaps = [[0,2300]];
	const {page, panel, state, button, open, video} = await recording(t, report);
	await open();
	await panel.getByText('Video gap · +0s to +2.3s').waitFor();
	assert.equal(await video.getAttribute('src'),null);
	await button('Play next part').press('Enter');
	await button('Pause').waitFor();
	await button('Pause').press('Enter');
	state.report.failure = 409;
	await button('Play').press('Enter');
	await page.getByText(/Playback changed/).waitFor();
	assert.equal(await video.count(),0);
	await button('Open recording').waitFor();
	assert.equal(await page.evaluate(() => window.released.length),1);
});

// Opt in with fresh, generated agent responses. Keep the original clocks,
// versions and clip expiration, including the seek into the nineteenth part.
if (process.env.HAVEN_CAMERA_TEST_CLIENTS) for (const name of ['failed', 'late']) {
	test('recording from the recovered camera catalog · ' + name, async t => {
		const base = join(process.env.HAVEN_CAMERA_TEST_CLIENTS, 'dashboard-' + name);
		const [visit, {strokes, ...index}] = JSON.parse(readFileSync(base + '.json'));
		const report = {visit, index, strokes, people:false, clips:[visit.camera], file:i => base + '-' + i + '.mp4'};
		const {panel, state, button, video, open, ready, seek} = await recording(t, report);
		await open();
		await seek(400);
		assert.equal(await video.evaluate(v => v.muted && v.videoWidth === 512 && v.currentTime === .4), true);
		await button('Boxes').press('Space');
		await ready(400);
		const boxes = panel.locator('.box');
		if (name === 'late') {
			assert.equal(await boxes.count(), 1);
			await button('Labels').press('Space');
			await ready(400);
			await seek(92600);
			assert.equal(await video.evaluate(v => v.currentTime), 2.6);
			await panel.getByText('Possible dog · 94% class confidence · 0.1s measured').waitFor();
			await seek(92500);
			assert.equal(await boxes.count(), 0);
			await seek(400);
			assert.equal(await boxes.count(), 1);
		} else {
			assert.equal(await boxes.count(), 0);
			await seek(4900);
			assert.equal(await video.evaluate(v => v.currentTime), 4.9);
		}
		await button('Close recording').press('Enter');
		assert.deepEqual(state.writes, []);
	});
}
