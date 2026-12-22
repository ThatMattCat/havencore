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
