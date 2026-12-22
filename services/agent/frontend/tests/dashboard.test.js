import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { fixtures } from './fixtures.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

// Serve the production build directly to the browser, with no dev proxy or live backend.
const origin = 'https://haven.test';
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
		'/permissions', '/people', '/people/sample', '/people/unknowns', '/people/detections', '/cameras',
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

test('review requires an eligible face and a loaded photo, then refreshes after confirmation', async t => {
	const {page} = await dashboard(t, 390);
	const requests = [];
	let confirmed = false;
	await page.route('**/face/detections?*', route => {
		requests.push(new URL(route.request().url()).search);
		return route.fulfill({json: confirmed ? [] : mixed});
	});
	let release;
	const loading = new Promise(resolve => { release = resolve; });
	await page.route('**/face/detections/sample/snapshot', async route => {
		await loading;
		return route.fulfill({path: 'build/mark.svg'});
	});
	await page.route('**/face/detections/sample/confirm', route => {
		requests.push(route.request().postDataJSON());
		confirmed = true;
		return route.fulfill({json: {detection_id:'sample', person_id:'sample', person_name:'Robin',
			embedding_contributed:false}});
	});
	await page.goto(origin + '/people/unknowns', {waitUntil:'domcontentloaded'});
	await page.getByText('Loading photo…').waitFor();
	assert.equal(await page.getByRole('button', {name:'Ignore', exact:true}).count(), 0);
	release();
	await page.getByText('Faces shown · 1').waitFor();
	await page.getByRole('combobox', {name:'Existing person'}).selectOption('sample');
	assert.equal(await page.locator('article').count(), 1);
	await page.getByRole('button', {name:'Confirm identity'}).click();
	await page.getByText('No faces to review.').waitFor();
	await page.getByText(/No reference photo was added/).waitFor();
	assert.deepEqual(requests, ['?unknowns_only=true&limit=100', {person_id:'sample'}, '?unknowns_only=true&limit=100']);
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
	let writes = 0;
	await page.route('**/face/detections/sample/snapshot', route => missing
		? route.fulfill({status:410}) : route.fulfill({path:'build/mark.svg'}));
	await page.route('**/face/detections/sample/reject', route => {
		writes++;
		return route.fulfill({status:410, json:{detail:'expired'}});
	});
	await page.goto(origin + '/people/detections');
	await page.getByText('Photo unavailable').waitFor();
	await page.getByText(/Needs review · 0/).waitFor();
	await page.locator('main nav').getByText('Needs review').click();
	await page.getByText(/Photo unavailable/).waitFor();
	await page.getByText('Faces shown · 0').waitFor();
	assert.equal(await page.locator('article').count(), 0);
	missing = false;
	await page.getByRole('button', {name:'Refresh'}).click();
	await page.getByRole('button', {name:'Ignore', exact:true}).click();
	await page.getByText(/event or photo changed/).waitFor();
	assert.equal(await page.locator('article').count(), 0);
	await page.getByRole('button', {name:'Refresh'}).click();
	await page.getByRole('button', {name:'Ignore', exact:true}).waitFor();
	assert.equal(writes, 1);
});

test('cleanup explains the wider scope even when no faces need review', async t => {
	const {page} = await dashboard(t, 320);
	await page.route('**/face/detections?*', route => route.fulfill({json:[]}));
	await page.goto(origin + '/people/unknowns');
	await page.getByText('No faces to review.').waitFor();
	const remove = page.getByRole('button', {name:'Delete all unlinked activity'});
	assert.ok(!await remove.isVisible());
	await page.getByText('Clean up activity').click();
	await page.getByText(/unreviewed faces and events without a face/).waitFor();
	const prompts = [];
	page.on('dialog', async dialog => {
		prompts.push(dialog.message());
		await dialog.accept(dialog.type() === 'prompt' ? 'wrong' : undefined);
	});
	await remove.click();
	await page.getByText(/confirmation text did not match/).waitFor();
	assert.match(prompts[0], /events outside this queue/);
	assert.match(prompts[1], /DELETE/);
});

test('new profile and ignore target only the selected open review', async t => {
	const {page} = await dashboard(t);
	const writes = [];
	const remaining = [face, {...face, id:'second'}];
	await page.route('**/face/detections?*', route => route.fulfill({json:remaining}));
	await page.route('**/face/detections/sample/confirm', route => {
		writes.push(route.request().postDataJSON());
		remaining.shift();
		return route.fulfill({json:{detection_id:'sample', person_id:'created', person_name:'River',
			embedding_contributed:true}});
	});
	await page.route('**/face/detections/second/reject', route => {
		writes.push(route.request().method());
		remaining.shift();
		return route.fulfill({json:{...closed, id:'second', review_state:'rejected'}});
	});
	await page.goto(origin + '/people/unknowns');
	await page.getByText('Faces shown · 2').waitFor();
	const first = page.locator('article').first();
	await first.getByRole('button', {name:'New person'}).click();
	await first.getByRole('textbox').fill('  River  ');
	await first.getByRole('button', {name:'Confirm identity'}).click();
	await page.getByText('Faces shown · 1').waitFor();
	await page.getByText('Confirmed as River. A reference photo was added.').waitFor();
	await page.getByRole('button', {name:'Ignore', exact:true}).click();
	await page.getByText('No faces to review.').waitFor();
	await page.getByText('Ignored. The event stays in Activity.').waitFor();
	assert.deepEqual(writes, [{name:'River'}, 'POST']);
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
	assert.ok(await button('Ignore').isDisabled());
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
	await page.locator('main nav').getByText('Activity').click();
	await page.getByRole('heading', {name:'Camera activity'}).waitFor();
	await page.waitForTimeout(1650);
	assert.equal(writes, 1);
	assert.equal(reads, 2);
});
