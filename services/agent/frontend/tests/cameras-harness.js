// For the Cameras page tests: the page harness of dashboard.test.js and a
// small in-memory camera worker behind the dashboard's relay paths.
// Invented data only (fixtures-cameras.js). The browser never contacts a
// HavenCore instance.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { fixtures } from './fixtures.js';
import * as data from './fixtures-cameras.js';
import { countsOf, filtersOf, isWorth, kindsOf, levelFor, listed } from '../src/lib/cameras/list.js';

export const origin = 'https://haven.test';
export const ids = data.ids;
const API = '/api/camera-events/';

// Mirrors dashboard() in dashboard.test.js: the production build, fixtures
// for reads, and a failed test for any write or read a test did not expect.
export async function dashboard(browser, t, width = 1366, options = {}) {
	const page = await browser.newPage({viewport: {width, height: 844}, reducedMotion: 'reduce', ...options});
	page.setDefaultTimeout(4000);
	const failures = [];
	page.on('pageerror', error => failures.push(error.message));
	page.on('console', message => { if (message.type() === 'error' && !/Failed to load resource/.test(message.text())) failures.push('console: ' + message.text()); });
	await page.routeWebSocket('**', socket => {
		socket.onMessage(raw => {
			if (JSON.parse(raw).type === 'session') socket.send(JSON.stringify({type: 'session', session_id: 'synthetic'}));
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
			const key = pathname.slice(4);
			if (!fixtures[key]) failures.push('Missing fixture ' + pathname);
			return route.fulfill({json: fixtures[key] || {}});
		}
		const asset = pathname.startsWith('/_app/') || ['/mark.svg', '/haven.webp'].includes(pathname);
		return route.fulfill({path: 'build' + (asset ? pathname : '/index.html')});
	});
	t.after(async () => {
		await page.close();
		assert.deepEqual(failures, []);
	});
	return {page, failures};
}

const clone = value => structuredClone(value);

// A recorded test pattern stands in for every clip. Seeking needs Range answers.
let clip;
function video(route) {
	clip ??= readFileSync('tests/media/clip.webm');
	const range = /bytes=(\d+)-(\d*)/.exec(route.request().headers().range ?? '');
	const headers = {'content-type': 'video/webm', 'accept-ranges': 'bytes'};
	if (!range) return route.fulfill({status: 200, headers, body: clip});
	const start = +range[1], end = range[2] ? Math.min(+range[2], clip.length - 1) : clip.length - 1;
	return route.fulfill({status: 206, headers: {...headers, 'content-range': `bytes ${start}-${end}/${clip.length}`}, body: clip.subarray(start, end + 1)});
}

/**
 * Answer the camera worker's routes from memory. `state` holds the data,
 * every request (`reads` by path, `asked` with the query, `writes`), and
 * switches a test can set:
 *   refuse['DELETE events/<id>'] = {status, detail}   answer one route with an error
 *   away.add(id)       the event is on a share that is unavailable (503)
 *   down = true        the worker does not answer at all
 *   hold('GET cameras/porch/zones')   keep answers to a route back; returns release()
 *   frames.porch = 2   the camera has a new live picture (live.jpg answers 304 to its own ETag)
 *
 * The list is the worker's: `events/page` pages and filters (with the page's
 * own arithmetic from list.js, which the worker's tests hold to the same
 * numbers), `events/counts`, `events/changes` and `events/selection`.
 * `health.index.token` moves whenever a row does.
 */
export async function cameraService(page, change = {}) {
	const state = {
		health: clone(data.health), events: clone(data.events), zones: clone(data.zones), notes: clone(data.notes),
		available: clone(data.available), people: [{id: 'person-a', name: 'Resident A'}, {id: 'person-b', name: 'Resident B'}],
		reads: [], asked: [], writes: [], refuse: {}, away: new Set(), down: false, gates: {},
		// The live pictures: a camera's picture changes when its number does (0: none yet),
		// `frameAge` is what the worker says about its age, `pictures` every answer given.
		frames: {}, frameAge: 300, pictures: [],
		hold(key) {
			let release;
			state.gates[key] = new Promise(resolve => (release = resolve));
			return () => { delete state.gates[key]; release(); };
		},
		count: (path) => state.reads.filter(read => read === path).length,
		...change
	};
	const find = id => state.events.find(event => event.id === id);
	const json = (route, body, status = 200) => route.fulfill({status, json: body});

	// The worker's list rows as they are now, newest first, and a token for them.
	const rowsNow = () => state.events.map(event => ({...data.row(event), available: !state.away.has(event.id)})).sort((a, b) => (a.id < b.id ? 1 : -1));
	const snapshots = new Map(); // token -> Map(id -> the row as text)
	const texts = new Map(); // id -> its row's text, one copy for every snapshot that holds it
	const tokenOf = rows => {
		const hash = createHash('md5');
		const now = new Map();
		for (const row of rows) {
			let text = JSON.stringify(row);
			if (texts.get(row.id) === text) text = texts.get(row.id);
			else texts.set(row.id, text);
			now.set(row.id, text);
			hash.update(text);
		}
		const token = `harness-${rows.length}-${hash.digest('hex').slice(0, 12)}`;
		snapshots.set(token, now);
		if (snapshots.size > 50) snapshots.delete(snapshots.keys().next().value);
		return token;
	};
	const nameOf = id => state.health.cameras.find(cam => cam.id === id)?.name ?? id;
	const matching = (rows, params) => listed(rows, filtersOf(params), {nameOf}).matching;
	function counted(rows, params) {
		const counts = countsOf(rows, filtersOf(params), nameOf);
		// As the worker does: a place, a camera or a person that nothing matches is left out, not counted as 0.
		const {tag, cam, who} = counts.groups;
		for (const group of [tag, cam]) for (const key of Object.keys(group)) if (!group[key]) delete group[key];
		for (const key of Object.keys(who)) if (key.startsWith('is:') && !who[key]) delete who[key];
		return {...counts, token: tokenOf(rows)};
	}
	function pageOf(rows, params) {
		if (params.get('ids')) {
			const wanted = new Set(params.get('ids').split(','));
			return {events: rows.filter(row => wanted.has(row.id)), next: null, total: rows.length, token: tokenOf(rows)};
		}
		const before = params.get('before') ?? '';
		const limit = Math.max(1, Math.min(Number(params.get('limit') ?? 50), 500));
		const found = matching(rows, params).filter(row => !before || row.id < before);
		let end = Math.min(limit, found.length);
		if (params.get('days') === '1') while (end < found.length && found[end].id.slice(0, 8) === found[end - 1].id.slice(0, 8)) end += 1;
		const events = found.slice(0, end);
		return {
			events, next: end < found.length ? events.at(-1).id : null, total: rows.length, token: tokenOf(rows),
			...(params.get('counts') === '1' ? {counts: counted(rows, params)} : {})
		};
	}
	function changesOf(rows, params) {
		const token = tokenOf(rows);
		const since = params.get('since') ?? '';
		if (since === token) return {token, total: rows.length};
		const before = snapshots.get(since);
		if (!before) return {token, total: rows.length, reset: true};
		const match = new Set(matching(rows, params).map(row => row.id));
		const oldest = params.get('oldest') ?? '';
		const moved = rows.filter(row => before.get(row.id) !== JSON.stringify(row));
		return {
			token, total: rows.length,
			changed: moved.filter(row => match.has(row.id) && (!oldest || row.id >= oldest)),
			gone: [...[...before.keys()].filter(id => !rows.some(row => row.id === id)), ...moved.filter(row => !match.has(row.id)).map(row => row.id)].sort(),
			counts: counted(rows, params)
		};
	}
	function selectionOf(rows, body) {
		const except = new Set(body.except ?? []);
		const wanted = body.ids ? new Set(body.ids) : null;
		const params = new URLSearchParams(Object.entries(body.filter ?? {}).map(([key, value]) => [key, Array.isArray(value) ? value.join(',') : value === true ? '1' : String(value)]));
		const chosen = (wanted ? rows.filter(row => wanted.has(row.id)) : matching(rows, params)).filter(row => !except.has(row.id));
		const found = {events: chosen.length, bytes: 0, none: 0, flagged: 0, people: 0, recording: 0, unavailable: 0, judged: 0, right: 0};
		for (const row of chosen) {
			if (row.state === 'recording') found.recording += 1;
			else if (row.available === false) found.unavailable += 1;
			else {
				const level = levelFor(row);
				found.bytes += row.bytes ?? 0;
				found.none += level === 'none';
				found.flagged += level === 'notable' || level === 'concern';
				found.people += kindsOf(row).person > 0 || row.names?.length > 0;
				found.judged += ['none', 'notable', 'concern'].includes(level);
				found.right += row.feedback?.right === true;
			}
		}
		return {...found, ...(body.list ? {ids: chosen.map(row => row.id)} : {}), worth: chosen.filter(isWorth).length};
	}

	await page.route(origin + '/api/face/people', route => {
		const request = route.request();
		if (request.method() === 'GET') return json(route, state.people);
		const person = {id: 'person-' + (state.people.length + 1), ...request.postDataJSON()};
		state.people.push(person);
		state.writes.push({method: 'POST', path: 'face/people', body: request.postDataJSON()});
		return json(route, person);
	});

	await page.route(origin + API + '**', async route => {
		const request = route.request();
		const url = new URL(request.url());
		const path = url.pathname.slice(API.length);
		const method = request.method();
		const key = method + ' ' + path;
		if (method === 'GET') {
			state.reads.push(path);
			state.asked.push(path + url.search);
		}
		else state.writes.push({method, path, query: url.search, body: request.postDataJSON()});
		if (state.gates[key]) await state.gates[key];
		if (state.down) return json(route, {detail: 'Camera worker unavailable'}, 503);
		if (state.refuse[key]) return json(route, {detail: state.refuse[key].detail}, state.refuse[key].status);
		if (path === 'live.jpg') {
			const camera = url.searchParams.get('camera');
			if (!state.health.cameras.some(item => item.id === camera)) return json(route, {detail: 'No such camera'}, 404);
			if (state.frames[camera] === 0) return json(route, {detail: 'no picture yet'}, 503);
			const etag = `"${camera}-${state.frames[camera] ?? 1}-${url.searchParams.get('boxes') === 'false' ? 0 : 1}"`;
			const headers = {etag, 'cache-control': 'no-store', 'x-frame-age-ms': String(state.frameAge)};
			const same = request.headers()['if-none-match'] === etag;
			state.pictures.push({camera, status: same ? 304 : 200});
			return same ? route.fulfill({status: 304, headers})
				: route.fulfill({status: 200, headers: {...headers, 'content-type': 'image/svg+xml'}, body: readFileSync('build/mark.svg')});
		}
		if (path.endsWith('.jpg')) return route.fulfill({path: 'build/mark.svg'});
		if (path.endsWith('.mp4')) return video(route);

		const [, id, action] = path.match(/^events\/([^/]+)(?:\/(.+))?$/) ?? [];
		const [, camera, about] = path.match(/^cameras\/([^/]+)(?:\/(.+))?$/) ?? [];
		if (method === 'GET') {
			if (path === 'health') {
				const rows = rowsNow();
				return json(route, {...state.health, index: {events: rows.length, token: tokenOf(rows)}});
			}
			if (path === 'events') return json(route, rowsNow().slice(0, 500));
			if (path === 'events/page') return json(route, pageOf(rowsNow(), url.searchParams));
			if (path === 'events/counts') return json(route, counted(rowsNow(), url.searchParams));
			if (path === 'events/changes') return json(route, changesOf(rowsNow(), url.searchParams));
			if (path === 'notes') return json(route, state.notes);
			if (path === 'retag') return json(route, {running: false});
			if (path === 'cameras/available') return json(route, state.available);
			if (about === 'zones') return state.zones[camera] ? json(route, state.zones[camera]) : json(route, {detail: 'No such camera'}, 404);
			if (id && !action) {
				if (!find(id)) return json(route, {detail: 'No such event'}, 404);
				if (state.away.has(id)) return json(route, {detail: 'The share is unavailable'}, 503);
				return json(route, find(id));
			}
			return json(route, {detail: 'Not found'}, 404);
		}
		if (path === 'events/selection') return json(route, selectionOf(rowsNow(), request.postDataJSON()));
		const event = id ? find(id) : null;
		if (id && !event) return json(route, {detail: 'No such event'}, 404);
		if (event && method === 'DELETE') {
			state.events = state.events.filter(item => item !== event);
			return json(route, {deleted: id});
		}
		if (event && action === 'feedback') {
			event.feedback = {...request.postDataJSON(), at: data.at(id, 7200000)};
			return json(route, event.feedback);
		}
		if (event && action === 'verdict') return json(route, {result: 'judged'});
		if (event && action === 'retag') {
			event.analysis.zones = {...event.analysis.zones, revision: state.zones[event.camera].revision};
			return json(route, {result: 'tagged'});
		}
		if (event && action === 'analyse') return json(route, {queued: true});
		if (event && /^faces\/[^/]+\/enrol$/.test(action)) {
			const person = state.people.find(item => item.id === url.searchParams.get('person'));
			return json(route, {ok: true, name: person?.name ?? null});
		}
		if (path === 'record') return json(route, {camera: url.searchParams.get('camera'), recording_s: Number(url.searchParams.get('seconds'))});
		if (path === 'verdict') {
			if (state.health.verdict.job?.running) return json(route, {detail: 'Events are already being judged'}, 409);
			const job = {running: true, camera: null, force: false, notes_revision: state.notes.revision, started_at: new Date().toISOString(), total: state.events.length, done: 0, seconds: 0};
			state.health = {...state.health, verdict: {...state.health.verdict, job}};
			return json(route, job);
		}
		if (path === 'notes') {
			state.notes = {...state.notes, ...request.postDataJSON(), revision: state.notes.revision + 1};
			return json(route, state.notes);
		}
		if (camera && about === 'zones') {
			const {areas, lines} = request.postDataJSON();
			state.zones[camera] = {...state.zones[camera], areas, lines, revision: state.zones[camera].revision + 1};
			return json(route, state.zones[camera]);
		}
		if (camera && about === 'retag') return json(route, {running: false, total: 1, done: 1, seconds: 0.2, tagged: 1, unchanged: 0});
		if (path === 'cameras') {
			const device = state.available.find(item => item.device === url.searchParams.get('device'));
			device.added = device.device.replace('dev-', '');
			state.health.cameras.push({...clone(state.health.cameras[1]), id: device.added, name: device.name});
			return json(route, {id: device.added, name: device.name});
		}
		if (camera && method === 'DELETE') {
			state.health.cameras = state.health.cameras.filter(item => item.id !== camera);
			for (const device of state.available) if (device.added === camera) device.added = null;
			return json(route, {removed: camera});
		}
		return json(route, {detail: 'Not found'}, 404);
	});
	return state;
}

// --- For the Events list ------------------------------------------------
// The worker filters and pages, so the list follows a click or a key after
// a round trip, and only the rows near the screen are in the document.

/**
 * Wait until `read()` gives `expected`, and fail with the usual difference
 * when it does not in time. For anything that follows the worker's answer:
 * `await until(() => shown(page), [ids.NIGHT])`.
 */
export async function until(read, expected, message, ms = 4000) {
	const end = Date.now() + ms;
	let value;
	for (;;) {
		value = await read();
		try {
			assert.deepStrictEqual(value, expected);
			return value;
		} catch (error) {
			if (Date.now() > end) throw message ? new assert.AssertionError({message: `${message}: ${error.message}`, actual: value, expected, operator: 'deepStrictEqual'}) : error;
		}
		await new Promise(done => setTimeout(done, 25));
	}
}

/** The ids of the rows in the document, top to bottom. */
export const shown = page => page.locator('[data-event]').evaluateAll(list => list.map(el => el.dataset.event));

/**
 * Wait until the list is the one for the filters in the address, and the
 * rows on the screen are in the document. After a click on a chip, wait
 * for the address first, or use `until` with what the list should hold.
 *
 * The page hears from the browser which blocks are near the screen, a frame
 * or two after it scrolled; headless Chromium is sometimes a tenth of a
 * second late with that after a jump. So this does not count frames: it
 * waits until no block on the screen is an empty box, and the blocks have
 * been the same ones for three frames.
 */
export async function settled(page) {
	await page.waitForFunction(() => new Promise(done => {
		const list = document.querySelector('section.list');
		const quiet = () => list?.getAttribute('aria-busy') === 'false';
		if (!quiet()) return done(false);
		const pane = document.querySelector('.cameras.wide') ? list.querySelector('.pane-scroll') : list.closest('main');
		const blocks = () => {
			const view = pane.getBoundingClientRect();
			let which = '';
			for (const block of list.querySelectorAll('li.block')) {
				const out = block.dataset.block === 'out';
				const box = out ? block.getBoundingClientRect() : null;
				if (box?.height && box.bottom > view.top && box.top < view.bottom) return null; // an empty box on the screen
				which += out ? '0' : '1';
			}
			return which;
		};
		const started = performance.now();
		let was = blocks();
		let same = 0;
		const frame = () => {
			if (!quiet()) return done(false);
			const now = blocks();
			same = now !== null && now === was ? same + 1 : 0;
			was = now;
			if (same >= 3) return done(true);
			if (performance.now() - started > 1000) return done(false);
			requestAnimationFrame(frame);
		};
		requestAnimationFrame(frame);
	}));
}

/** The page reads the worker again at once, as when its tab comes back to the front. */
export async function poll(page) {
	const answered = page.waitForResponse(response => /camera-events\/events\/(changes|page)\?/.test(response.url()));
	await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
	await answered;
}

/** What scrolls the list: its own pane beside the event, the page's <main> on one pane. */
export const scrollerOf = page => page.evaluate(() => (document.querySelector('.cameras.wide') ? '.list .pane-scroll' : 'main'));

/**
 * Every row of the list, by scrolling it from the top to its end: the ids,
 * newest first. Older pages are read on the way, as for a person who scrolls.
 */
export async function walk(page) {
	const ids = await page.evaluate(async selector => {
		const pane = document.querySelector(selector);
		const frame = () => new Promise(done => requestAnimationFrame(done));
		// The rows of a block come a frame or two after it is near the screen: none on the screen may still be an empty box.
		const empty = () => {
			const view = pane.getBoundingClientRect();
			return [...document.querySelectorAll('.list li.block[data-block="out"]')].some(block => {
				const box = block.getBoundingClientRect();
				return box.height && box.bottom > view.top && box.top < view.bottom;
			});
		};
		const frames = async () => {
			await frame();
			await frame();
			for (let i = 0; i < 60 && empty(); i += 1) await frame();
		};
		const seen = new Set();
		const started = performance.now();
		pane.scrollTop = 0;
		await frames();
		for (let rest = 0; rest < 3 && performance.now() - started < 30000;) {
			for (const row of document.querySelectorAll('.list [data-event]')) seen.add(row.dataset.event);
			const end = pane.scrollTop + pane.clientHeight >= pane.scrollHeight - 2;
			// At the end with nothing more to read, for a few frames in a row: that was all.
			rest = end && !document.querySelector('.list-foot button') ? rest + 1 : 0;
			pane.scrollTop += pane.clientHeight * 0.9;
			await frames();
		}
		pane.scrollTop = 0;
		await frames();
		return [...seen];
	}, await scrollerOf(page));
	return ids.sort().reverse();
}

/** Scroll the list to its end, and wait for the page of older events that this brings, if one is left. */
export async function toEnd(page) {
	const selector = await scrollerOf(page);
	const before = await page.locator('.list-foot').innerText().catch(() => '');
	await page.locator(selector).evaluate(el => el.scrollTo(0, el.scrollHeight));
	if (/Load older|Reading older/.test(before)) await page.waitForFunction(was => { const foot = document.querySelector('.list-foot'); return !foot || (foot.innerText !== was && !/Reading older/.test(foot.innerText)); }, before);
}
