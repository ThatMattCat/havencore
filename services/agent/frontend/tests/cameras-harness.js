// For the Cameras page tests: the page harness of dashboard.test.js and a
// small in-memory camera worker behind the dashboard's relay paths.
// Invented data only (fixtures-cameras.js). The browser never contacts a
// HavenCore instance.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { fixtures, notifyDefaults } from './fixtures.js';
export { notifyDefaults };
import * as data from './fixtures-cameras.js';
import { corrections, feedbackProblem, rowShown, shouldOf, verdictShown } from './corrections-harness.js';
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
 * The sound test (`sound`, `sound/captures`): `sound` is what GET /sound says
 * (null is a worker without it, which answers 404), `captures` the stored
 * captures. Marks, notes and deletes change them, as in the worker.
 *
 * A delete moves the event to Recently deleted (`trash`, the last deleted
 * last; `bin(id)` puts one there without a request). `trashHours` is how
 * long it is kept: 0 removes at once, null is a worker without the feature.
 * `selections` holds every `events/selection` body; it is not a write.
 *
 * Jobs (`POST jobs`) run one at a time and only when the page looks: each
 * `GET jobs/<id>` moves the running job on by `jobStep` events (0 holds it
 * still, so a test can see its progress and stop it; `jobHoldAt = 2` holds
 * it once two of its events are done). `jobFail[id] = reason`
 * makes one event fail, `jobSkip[id] = 'busy'` skips one with that word,
 * `noVerdict.add(id)` makes the model give none. `forget()` is a worker that
 * restarted: every job is gone, and asking for one answers 404. `jobLimit`
 * is how many may wait. `started` holds the body of every job.
 *
 * The list is the worker's: `events/page` pages and filters (with the page's
 * own arithmetic from list.js, which the worker's tests hold to the same
 * numbers), `events/counts`, `events/changes` and `events/selection`.
 * `health.index.token` moves whenever a row does. `reindex()` is the index
 * built again: the next `events/changes` says `reset`. A `row` function in
 * `change` makes the list rows in place of the fixtures' own (tests/demo).
 */
/**
 * The agent's notification routes (/api/camera-notify) and the list of
 * speakers, as the Cameras pages ask them. `notify.settings` is what is
 * stored, `notify.marks` the decision per event id, `notify.decisions` and
 * `notify.days` the recent list. Every write is in `notify.writes`.
 * `notify.refuse['PUT settings']` answers a request with an error.
 */
async function notifyService(page, state) {
	const notify = state.notify = {
		settings: notifyDefaults(), phones: [], hintsReady: true, worker: 'ok', decisions: [], replayDecisions: [], days: [],
		marks: {}, replay: null, writes: [], asked: [], refuse: {}, down: false,
		players: [{name: 'Kitchen', player_id: 'p1', available: true, powered: true}], displays: [{name: 'Hall tablet', state: 'available'}],
		tests: {phone: {channel: 'phone', sent: 0, results: [], problem: 'No phone has Camera notifications turned on in Permissions.'},
			speaker: {channel: 'speaker', sent: 0, results: [], problem: 'No speaker or display is chosen.'}},
		...(state.notify ?? {})
	};
	const overview = () => ({
		settings: notify.settings, defaults: notifyDefaults(), mode: notify.settings.enabled ? 'live' : 'shadow',
		follower: {running: true, last_poll: '2027-01-12T14:09:58+00:00', worker: notify.worker, error: null},
		home: {zone: 'America/Los_Angeles', time: '06:10'}, fresh_minutes: 15,
		cameras: state.health.cameras.map(camera => ({id: camera.id, name: camera.name})),
		phones: notify.phones, hints_ready: notify.hintsReady, displays: notify.displays, replay: notify.replay, max_replay_days: 60
	});
	await page.route(origin + '/api/tts/players', route => route.fulfill({json: {players: notify.players}}));
	await page.route(origin + '/api/camera-notify**', async route => {
		const request = route.request();
		const url = new URL(request.url());
		const path = url.pathname.slice('/api/camera-notify'.length).replace(/^\//, '');
		const method = request.method();
		const key = `${method} ${path}`.trim();
		const answer = (body, status = 200) => route.fulfill({status, json: body});
		if (request.headers()['x-havencore-dashboard'] !== 'camera-notify') return answer({detail: 'Open Cameras, Settings from the HavenCore dashboard.'}, 403);
		if (method === 'GET') notify.asked.push(path + url.search);
		else notify.writes.push({method, path, body: request.postDataJSON()});
		if (notify.down) return answer({detail: 'The notifier is not running yet.'}, 503);
		if (notify.refuse[key]) return answer({detail: notify.refuse[key].detail}, notify.refuse[key].status);
		if (key === 'GET') return answer(overview());
		if (key === 'GET decisions') {
			const rows = url.searchParams.get('replay') === 'true' ? notify.replayDecisions : notify.decisions;
			const telling = entry => Object.values(entry.channels).some(found => found.send || !['below_level', 'channel_off', 'camera_off'].includes(found.reason));
			return answer({decisions: url.searchParams.get('everything') === 'true' ? rows : rows.filter(telling), days: notify.days});
		}
		if (key === 'GET events') {
			const wanted = (url.searchParams.get('ids') ?? '').split(',');
			return answer({events: Object.fromEntries(wanted.filter(id => notify.marks[id]).map(id => [id, notify.marks[id]]))});
		}
		if (key === 'PUT settings') {
			const body = request.postDataJSON();
			if (body.revision !== notify.settings.revision) return answer({detail: 'The settings were changed elsewhere. Load them again.'}, 409);
			notify.settings = {...body, revision: body.revision + 1};
			return answer({settings: notify.settings, mode: notify.settings.enabled ? 'live' : 'shadow'});
		}
		if (key === 'POST replay') {
			notify.replay = {
				ran_at: '2027-01-12T14:10:00+00:00', days: request.postDataJSON().days, events: 41, visits: 37,
				levels: {none: 36, notable: 3, concern: 2}, settings_revision: notify.settings.revision,
				channels: {
					phone: {would_send: 2, visits_told: 2, not_sent: {below_level: 38, visit_told: 1}, recipients: []},
					speaker: {would_send: 0, visits_told: 0, not_sent: {channel_off: 41}, recipients: []}
				},
				per_day: [{day: '2027-01-12', events: 41, phone: {send: 2, escalations: 0}, speaker: {send: 0, escalations: 0}}]
			};
			return answer(notify.replay);
		}
		if (key === 'POST test') return answer(notify.tests[request.postDataJSON().channel]);
		return answer({detail: 'Not Found'}, 404);
	});
}

export async function cameraService(page, change = {}) {
	const state = {
		health: clone(data.health), events: clone(data.events), zones: clone(data.zones), notes: clone(data.notes),
		available: clone(data.available), people: [{id: 'person-a', name: 'Resident A'}, {id: 'person-b', name: 'Resident B'}],
		sound: clone(data.sound), captures: clone(data.captures),
		reads: [], asked: [], writes: [], refuse: {}, away: new Set(), down: false, gates: {},
		// The live pictures: a camera's picture changes when its number does (0: none yet),
		// `frameAge` is what the worker says about its age, `pictures` every answer given.
		frames: {}, frameAge: 300, pictures: [],
		trash: [], trashHours: 24, selections: [], now: Date.parse('2027-01-12T14:10:00Z'),
		jobs: [], started: [], jobStep: 3, jobHoldAt: null, jobLimit: 4, jobFail: {}, jobSkip: {}, noVerdict: new Set(),
		forget() { state.jobs = []; },
		// The list's index was built again (a restart): no token from before is known, so events/changes answers "reset".
		epoch: 0,
		reindex() { state.epoch += 1; snapshots.clear(); },
		bin(id) { return discard(id); },
		hold(key) {
			let release;
			state.gates[key] = new Promise(resolve => (release = resolve));
			return () => { delete state.gates[key]; release(); };
		},
		count: (path) => state.reads.filter(read => read === path).length,
		...change
	};
	const find = id => state.events.find(event => event.id === id);
	// The list row of an event: the fixtures' own, or `row` from `change` (tests/demo has its own small pictures).
	const rowOf = event => (state.row ?? data.row)(event);
	const json = (route, body, status = 200) => route.fulfill({status, json: body});

	// --- Recently deleted ---------------------------------------------------
	// The home's clock is eight hours behind UTC (fixtures-cameras.js).
	const homeIso = ms => new Date(ms - 8 * 3600000).toISOString().slice(0, 19) + '-08:00';
	const shareAway = () => !!state.health.archive?.enabled && !state.health.archive.available;
	const kept = id => state.trash.find(item => item.event.id === id);
	const trashRow = item => ({...rowOf(item.event), stored: item.event.stored ?? 'local', deleted_at: homeIso(item.at), purge_at: homeIso(item.at + state.trashHours * 3600000)});
	function trashState() {
		if (state.trashHours === null) return null;
		const rows = state.trash.map(trashRow);
		const gib = stored => Math.round(rows.filter(row => row.stored === stored).reduce((sum, row) => sum + row.bytes, 0) / 2 ** 30 * 1000) / 1000;
		return {
			hours: state.trashHours, events: rows.length,
			local_events: rows.filter(row => row.stored === 'local').length, share_events: rows.filter(row => row.stored === 'share').length,
			local_gb: gib('local'), share_gb: gib('share'),
			next_purge_at: rows.length ? rows.map(row => row.purge_at).sort()[0] : null
		};
	}
	// Each is the worker's function of the same name: [result word, reason].
	function discard(id) {
		const event = find(id);
		if (!event) return ['missing', null];
		if (event.state === 'recording') return ['recording', 'This event is still being recorded.'];
		if (state.away.has(id)) return ['unavailable', 'The recordings share is unavailable.'];
		state.events = state.events.filter(item => item !== event);
		// One deleted after another: a second apart, so that the last deleted is first.
		if (state.trashHours > 0) state.trash.push({event, at: state.now + state.trash.length * 1000});
		return ['deleted', null];
	}
	function restore(id) {
		const item = kept(id);
		if (!item) return ['missing', null];
		if (item.event.stored === 'share' && shareAway()) return ['unavailable', 'The recordings share is unavailable.'];
		if (find(id)) return ['exists', 'An event of this name exists again.'];
		state.trash = state.trash.filter(other => other !== item);
		state.events.push(item.event);
		return ['restored', null];
	}
	function purge(id) {
		const item = kept(id);
		if (!item) return ['missing', null];
		if (item.event.stored === 'share' && shareAway()) return ['unavailable', 'The recordings share is unavailable.'];
		state.trash = state.trash.filter(other => other !== item);
		return ['removed', null];
	}
	const STATUS = {missing: 404, recording: 409, busy: 409, exists: 409, unavailable: 503, failed: 500};

	// --- Jobs ---------------------------------------------------------------
	const SKIPS = ['recording', 'unavailable', 'busy', 'missing', 'skipped', 'no_verdict', 'already_right', 'corrected', 'not_asked'];
	const told = ([result, reason], done) => (result === done ? ['ok', result, null] : SKIPS.includes(result) ? ['skipped', result, null] : ['failed', result, reason || 'The worker could not do it.']);
	const handlers = {
		delete: id => told(discard(id), 'deleted'),
		restore: id => told(restore(id), 'restored'),
		purge: id => told(purge(id), 'removed'),
		judge(id) {
			const event = find(id);
			if (!event) return ['skipped', 'missing', null];
			if (state.away.has(id)) return ['skipped', 'unavailable', null];
			if (!event.analysis) return ['skipped', 'skipped', null];
			if (state.noVerdict.has(id)) return ['failed', 'no_verdict', 'The model gave no verdict.'];
			return ['ok', 'judged', null];
		},
		right(id) {
			const event = find(id);
			if (!event) return ['skipped', 'missing', null];
			if (state.away.has(id)) return ['skipped', 'unavailable', null];
			if (!event.verdict?.level) return ['skipped', 'no_verdict', null];
			if (event.feedback?.right === true) return ['skipped', 'already_right', null];
			// The owner said what it should have been: a job over many events never takes that back.
			if (shouldOf(event)) return ['skipped', 'corrected', null];
			event.feedback = {right: true, note: event.feedback?.note ?? '', at: data.at(id, 7200000)};
			return ['ok', 'marked', null];
		}
	};
	const jobShown = (job, full = true) => ({
		id: job.id, action: job.action, state: job.state, running: job.state === 'waiting' || job.state === 'running',
		total: job.names.length, done: job.done, ok: job.ok, results: {...job.results}, skipped: {...job.skipped},
		failures: job.failures, left: job.names.length - job.done, stopped: job.stopped,
		created_at: homeIso(state.now), started_at: job.state === 'waiting' ? null : homeIso(state.now),
		finished_at: job.state === 'done' || job.state === 'stopped' ? homeIso(state.now) : null, seconds: job.done * 0.2,
		...job.about, ...(full ? {failed: job.failed.slice(0, 200)} : {})
	});
	const current = () => state.jobs.find(job => job.state === 'running') ?? null;
	function count(job, id, [kind, word, reason]) {
		job.done += 1;
		job.results[word] = (job.results[word] ?? 0) + 1;
		if (kind === 'ok') {
			job.ok += 1;
			job.touched.push(id);
		} else if (kind === 'skipped') job.skipped[word] = (job.skipped[word] ?? 0) + 1;
		else {
			job.failures += 1;
			job.failed.push({id, result: word, reason: reason || word});
		}
	}
	// The running job does a few more events; the next one that waits starts when it ends.
	function advance() {
		let job = current();
		if (!job) {
			job = state.jobs.find(item => item.state === 'waiting');
			if (job) job.state = 'running';
		}
		if (!job) return;
		for (let step = 0; step < state.jobStep && job.state === 'running'; step += 1) {
			if (job.stopping) job.stopped = 'Stopped. The remaining events were left as they are.';
			else if (state.jobHoldAt !== null && job.done >= state.jobHoldAt && job.done < job.names.length) break;
			else if (job.done < job.names.length) {
				const id = job.names[job.done];
				count(job, id, state.jobFail[id] ? ['failed', 'failed', state.jobFail[id]] : state.jobSkip[id] ? ['skipped', state.jobSkip[id], null] : handlers[job.action](id));
			}
			if (job.stopped || job.done >= job.names.length) job.state = job.stopped ? 'stopped' : 'done';
		}
	}
	function chosen(body) {
		const except = new Set(body.except ?? []);
		const rows = rowsNow();
		if (body.ids) {
			const wanted = new Set(body.ids);
			return rows.filter(row => wanted.has(row.id) && !except.has(row.id)).map(row => row.id);
		}
		return matching(rows, paramsOf(body.filter)).filter(row => !except.has(row.id)).map(row => row.id);
	}
	function submit(body) {
		const {action} = body;
		let names, about;
		if (['delete', 'judge', 'right'].includes(action)) {
			if (action === 'judge' && !state.health.verdict?.enabled) return [409, {detail: 'Verdicts are turned off (CAMERA_VERDICT)'}];
			if (!Array.isArray(body.ids) && (typeof body.filter !== 'object' || body.filter === null)) return [422, {detail: 'Send ids, or filter with what to leave out in except'}];
			names = chosen(body);
			about = {selection: body.ids ? 'ids' : 'filter'};
		} else if (['restore', 'purge'].includes(action)) {
			const held = state.trash.map(item => item.event.id);
			if (body.all === true) [names, about] = [held, {selection: 'all'}];
			else if (typeof body.job === 'string') {
				const source = state.jobs.find(job => job.id === body.job && job.action === 'delete');
				if (!source) return [404, {detail: 'No such delete job'}];
				[names, about] = [held.filter(id => source.touched.includes(id)), {selection: 'job', of: source.id}];
			} else if (Array.isArray(body.ids)) [names, about] = [held.filter(id => body.ids.includes(id)), {selection: 'ids'}];
			else return [422, {detail: 'Send ids, job or all'}];
		} else return [422, {detail: 'action is delete, restore, purge, judge or right'}];
		if (state.jobs.filter(job => job.state === 'waiting').length >= state.jobLimit) return [409, {detail: 'Too many jobs are waiting. Try again when one has finished.'}];
		const job = {
			id: `job${String(state.started.length + 1).padStart(9, '0')}`, action, names, about, state: current() ? 'waiting' : 'running',
			done: 0, ok: 0, results: {}, skipped: {}, failed: [], failures: 0, touched: [], stopping: false, stopped: null
		};
		state.jobs.push(job);
		state.started.push(body);
		return [200, jobShown(job)];
	}
	function jobsState() {
		const running = current();
		const last = state.jobs.findLast(job => job.state === 'done' || job.state === 'stopped');
		return {running: running ? jobShown(running, false) : null, waiting: state.jobs.filter(job => job.state === 'waiting').length, last: last ? jobShown(last, false) : null};
	}

	// The worker's list rows as they are now, newest first, and a token for them.
	// A row says what the owner corrected, and their level first (corrections-harness.js).
	const rowsNow = () => state.events.map(event => ({...rowShown(rowOf(event), event), available: !state.away.has(event.id)})).sort((a, b) => (a.id < b.id ? 1 : -1));
	const owner = corrections(event => data.at(event.id, 7200000));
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
		const token = `harness${state.epoch || ''}-${rows.length}-${hash.digest('hex').slice(0, 12)}`;
		snapshots.set(token, now);
		if (snapshots.size > 50) snapshots.delete(snapshots.keys().next().value);
		return token;
	};
	const nameOf = id => state.health.cameras.find(cam => cam.id === id)?.name ?? id;
	// A request body's `filter` as the query the list would send.
	const paramsOf = filter => new URLSearchParams(Object.entries(filter ?? {}).map(([key, value]) => [key, Array.isArray(value) ? value.join(',') : value === true ? '1' : String(value)]));
	const matching = (rows, params) => listed(rows, filtersOf(params), {nameOf}).matching;
	function counted(rows, params) {
		const counts = countsOf(rows, filtersOf(params), nameOf);
		// As the worker does: a place, a camera or a person that nothing matches is left out, not counted as 0.
		const {tag, cam, who} = counts.groups;
		for (const group of [tag, cam]) for (const key of Object.keys(group)) if (!group[key]) delete group[key];
		for (const key of Object.keys(who)) if (key.startsWith('is:') && !who[key]) delete who[key];
		// Only a worker that stores corrections counts them.
		if (!state.health.corrections) delete counts.corrected;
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
		const chosen = (wanted ? rows.filter(row => wanted.has(row.id)) : matching(rows, paramsOf(body.filter))).filter(row => !except.has(row.id));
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

	// --- The sound test -----------------------------------------------------
	// The worker's routes of the same paths: [status, answer].
	function soundAnswer(method, path, params, body) {
		if (!state.sound) return [404, {detail: 'Not Found'}];
		if (path === 'sound') return [200, {...state.sound, captures: data.heardUsage(state.captures, state.sound.settings.keep)}];
		const [, name, action] = path.match(/^sound\/captures(?:\/([^/]+)(?:\/(.+))?)?$/) ?? [];
		if (!name && method === 'DELETE') {
			const deleted = state.captures.length;
			state.captures = [];
			return [200, {deleted}];
		}
		if (!name) {
			if (params.get('class') && !state.sound.classes.includes(params.get('class'))) return [422, {detail: 'class is one of ' + state.sound.classes.join(', ')}];
			if (!['', 'right', 'wrong', 'unmarked'].includes(params.get('mark') ?? '')) return [422, {detail: 'mark is right, wrong or unmarked'}];
			return [200, data.heardPage(state.captures, params)];
		}
		const row = state.captures.find(item => item.id === name);
		if (!row) return [404, {detail: 'Not Found'}];
		if (!action && method === 'DELETE') {
			state.captures = state.captures.filter(item => item !== row);
			return [200, {deleted: name}];
		}
		if (!action && method === 'GET') return [200, row];
		if (action === 'mark' && method === 'POST') {
			const changes = {};
			if ('mark' in body) {
				if (body.mark !== null && !['right', 'wrong'].includes(body.mark)) return [422, {detail: 'mark is right, wrong or null'}];
				changes.mark = body.mark;
			}
			if ('note' in body) {
				if (body.note !== null && (typeof body.note !== 'string' || body.note.length > 500)) return [422, {detail: 'note is text of at most 500 characters'}];
				changes.note = (body.note ?? '').trim() || null;
			}
			if (!Object.keys(changes).length) return [422, {detail: 'Send mark, note or both'}];
			// A new object, as a capture.json read again is.
			const saved = {...row, ...changes};
			state.captures = state.captures.map(item => (item === row ? saved : item));
			return [200, saved];
		}
		return [404, {detail: 'Not Found'}];
	}

	await notifyService(page, state);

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
		else if (path === 'events/selection') state.selections.push(request.postDataJSON());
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
		if (path === 'sound' || path.startsWith('sound/')) {
			const [status, answer] = soundAnswer(method, path, url.searchParams, method === 'POST' ? request.postDataJSON() ?? {} : null);
			return json(route, answer, status);
		}

		const [, id, action] = path.match(/^events\/([^/]+)(?:\/(.+))?$/) ?? [];
		const [, camera, about] = path.match(/^cameras\/([^/]+)(?:\/(.+))?$/) ?? [];
		if (method === 'GET') {
			if (path === 'health') {
				const rows = rowsNow();
				return json(route, {...state.health, index: {events: rows.length, token: tokenOf(rows)}, trash: trashState(), jobs: jobsState()});
			}
			if (path === 'trash') return state.trashHours === null ? json(route, {detail: 'Not found'}, 404) : json(route, {...trashState(), rows: state.trash.map(trashRow).reverse()});
			if (path.startsWith('trash/')) return kept(path.slice(6)) ? json(route, trashRow(kept(path.slice(6)))) : json(route, {detail: 'Not in Recently deleted'}, 404);
			if (path === 'jobs') return json(route, {...jobsState(), jobs: state.jobs.map(job => jobShown(job, false)).reverse()});
			if (path.startsWith('jobs/')) {
				const job = state.jobs.find(item => item.id === path.slice(5));
				if (!job) return json(route, {detail: 'No such job. Jobs are forgotten when the worker restarts.'}, 404);
				advance();
				return json(route, jobShown(job));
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
				return json(route, {...find(id), verdict: verdictShown(find(id))});
			}
			return json(route, {detail: 'Not found'}, 404);
		}
		if (path === 'events/selection') return json(route, selectionOf(rowsNow(), request.postDataJSON()));
		if (path === 'jobs') {
			const [status, answer] = submit(request.postDataJSON());
			return json(route, answer, status);
		}
		const [, jobId] = path.match(/^jobs\/([^/]+)\/stop$/) ?? [];
		if (jobId) {
			const job = state.jobs.find(item => item.id === jobId);
			if (!job) return json(route, {detail: 'No such job'}, 404);
			if (job.state === 'waiting') [job.state, job.stopped] = ['stopped', 'Stopped before it began.'];
			else if (job.state === 'running') job.stopping = true;
			return json(route, jobShown(job));
		}
		const [, binned, back] = path.match(/^trash\/([^/]+)(\/restore)?$/) ?? [];
		if (binned) {
			const [result, reason] = back ? restore(binned) : method === 'DELETE' ? purge(binned) : ['missing', null];
			if (result === 'restored' || result === 'removed') return json(route, {[result]: binned});
			return json(route, {detail: reason ?? 'Not in Recently deleted'}, STATUS[result] ?? 500);
		}
		const event = id ? find(id) : null;
		if (id && !event) return json(route, {detail: 'No such event'}, 404);
		// The owner's corrections of one subject: "yes, them", "not them", "not a cat".
		const [, subject, what] = action?.match(/^subjects\/([^/]+)\/(identity|species)$/) ?? [];
		if (event && what) {
			const [status, answer] = owner.answer(event, method, subject, what, request.postDataJSON());
			return json(route, answer, status);
		}
		if (event && method === 'DELETE') {
			const [result, reason] = discard(id);
			if (result !== 'deleted') return json(route, {detail: reason ?? 'No such event'}, STATUS[result] ?? 500);
			const item = kept(id);
			return json(route, {deleted: id, trashed: !!item, purge_at: item ? trashRow(item).purge_at : null});
		}
		if (event && action === 'feedback') {
			const {should, ...said} = request.postDataJSON();
			const problem = feedbackProblem({...said, should});
			if (problem) return json(route, {detail: problem}, 422);
			// `level` is what the verdict said when the owner answered; it is never changed.
			event.feedback = {...said, ...(should ? {should} : {}), at: data.at(id, 7200000)};
			return json(route, {event: id, feedback: event.feedback, verdict: verdictShown(event)});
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
