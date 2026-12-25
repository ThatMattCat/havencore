// For the Cameras page tests: the page harness of dashboard.test.js and a
// small in-memory camera worker behind the dashboard's relay paths.
// Invented data only (fixtures-cameras.js). The browser never contacts a
// HavenCore instance.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fixtures } from './fixtures.js';
import * as data from './fixtures-cameras.js';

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
			if (path === 'health') return json(route, state.health);
			if (path === 'events') return json(route, state.events.map(event => ({...data.row(event), available: !state.away.has(event.id)})));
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
