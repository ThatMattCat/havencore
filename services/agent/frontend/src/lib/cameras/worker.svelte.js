// What the camera worker says about itself and its events, shared by the
// four Cameras views. One poll for all of them, none in a hidden tab.
//
// The list is the worker's: it filters, counts and pages (events/page), and
// this store holds the pages read so far for one set of filters. Each look
// at the worker's state brings a token that moves when any event does; only
// then are the changed rows asked for (events/changes), never the list again.
import { get } from './api.js';
import { PAGE, PAGE_MAX } from './list.js';

const EVERY = 4000;

class Worker {
	health = $state.raw(null);
	events = $state.raw([]); // the rows read so far for `query`, newest first
	loaded = $state(false); // the worker has answered at least once
	issue = $state(false); // it did not answer the last time
	/** What the worker counted for these filters: matched, worth, look, groups, days, people, cameras. */
	counts = $state.raw(null);
	more = $state(false); // older events match and are not read yet
	reading = $state(false); // a page is being read
	query = $state(''); // the filters the list is for, as the worker reads them
	listed = $state(false); // the list for `query` has arrived
	kept = $state.raw(null); // a row asked for by id (the open event) that the list does not hold

	get cameras() {
		return this.health?.cameras ?? [];
	}

	/** Every stored event, whatever the filters. */
	get total() {
		return this.health?.index?.events ?? this.counts?.total ?? this.events.length;
	}

	/** An event's list row: from the list, or the one held for the open event. */
	rowOf(id) {
		return this.events.find((row) => row.id === id) ?? (this.kept?.id === id ? this.kept : undefined);
	}

	/** A camera's name, or its id while the name is not known. */
	nameOf(id) {
		return this.cameras.find((c) => c.id === id)?.name ?? id;
	}
}

export const worker = new Worker();

const SEEN = 'havencore.cameras.count';
/** How many cameras the last visit saw (3 on a first visit): the size of what stands in for them while loading. */
export function expectedCameras() {
	if (worker.loaded) return worker.cameras.length;
	try {
		return Math.min(12, Math.max(0, Number(localStorage.getItem(SEEN) ?? 3) || 0));
	} catch {
		return 3;
	}
}
function remember(count) {
	try {
		localStorage.setItem(SEEN, String(count));
	} catch {
		// A browser without storage shows three rows while loading.
	}
}

const listeners = new Set();
/** Call `fn` after every successful refresh. Returns a function that stops it. */
export function onRefresh(fn) {
	listeners.add(fn);
	return () => listeners.delete(fn);
}

let token = ''; // the worker's token for the list as held
let next = null; // the cursor of the page after the last one read
let wantQuery = ''; // the filters asked for; `worker.query` follows when their list arrives
let wantKeep = ''; // the id of the row to hold whatever the filters say
let turn = 0; // a list for other filters was asked for since

const withQuery = (path, query) => (query ? `${path}${path.includes('?') ? '&' : '?'}${query}` : path);

// A row that did not change keeps its object, so the list redraws only the
// rows that did.
function merge(rows, changed, gone) {
	const drop = new Set(gone);
	const fresh = new Map(changed.map((row) => [row.id, row]));
	const out = [];
	for (const row of rows) {
		if (drop.has(row.id)) continue;
		const now = fresh.get(row.id);
		fresh.delete(row.id);
		out.push(now && JSON.stringify(now) !== JSON.stringify(row) ? now : row);
	}
	if (fresh.size) {
		out.push(...fresh.values());
		out.sort((a, b) => (a.id < b.id ? 1 : a.id > b.id ? -1 : 0));
	}
	return out;
}

function take(page, query) {
	worker.events = merge([], page.events ?? [], []);
	next = page.next ?? null;
	worker.more = !!next;
	if (page.counts) worker.counts = page.counts;
	token = page.token ?? '';
	worker.query = query;
	worker.listed = true;
}

let starting = null; // { query, promise }: the first page being read

/**
 * The first rows for these filters: as many as are held now, at least a page.
 * One request carries PAGE_MAX rows at most, so a longer list is read on from
 * there before any of it is shown: the rows in hand, and a selection of
 * them, stay as they are until all of them are back.
 */
function first(query) {
	if (starting?.query === query) return starting.promise;
	const mine = ++turn;
	const held = query === worker.query ? worker.events.length : 0;
	const size = Math.min(PAGE_MAX, Math.max(PAGE, held));
	worker.reading = true;
	const promise = (async () => {
		try {
			const page = await get(withQuery(`events/page?limit=${size}&days=1&counts=1`, query));
			while (mine === turn && page.next && page.events.length < held) {
				const rest = await get(withQuery(`events/page?limit=${Math.min(PAGE_MAX, held - page.events.length)}&days=1&before=${page.next}`, query));
				page.events = page.events.concat(rest.events ?? []);
				page.next = rest.next ?? null;
			}
			if (mine === turn) take(page, query);
		} finally {
			if (starting?.promise === promise) starting = null;
			if (mine === turn) worker.reading = false;
		}
	})();
	starting = { query, promise };
	return promise;
}

async function changes() {
	const query = worker.query;
	const mine = turn;
	// Rows older than the last page read are left for the page that brings
	// them. That page's cursor says where it ended, also when its last row
	// has left the list since.
	const found = await get(withQuery(`events/changes?since=${encodeURIComponent(token)}${next ? `&oldest=${next}` : ''}`, query));
	if (mine !== turn) return;
	if (found.reset) return first(query);
	token = found.token ?? token;
	if (found.changed || found.gone) worker.events = merge(worker.events, found.changed ?? [], found.gone ?? []);
	if (found.counts) worker.counts = found.counts;
}

let keptFor = ''; // the id last asked for by id

async function keep() {
	const id = wantKeep;
	keptFor = id;
	if (!id || worker.events.some((row) => row.id === id)) {
		if (worker.kept) worker.kept = null;
		return;
	}
	const found = await get(`events/page?ids=${id}`);
	if (id !== wantKeep) return;
	const row = found.events?.[0] ?? null;
	if (JSON.stringify(row) !== JSON.stringify(worker.kept)) worker.kept = row;
}

/** @param {boolean} all  Ask for the changed rows whatever the state says. */
async function once(all) {
	try {
		const health = await get('health');
		const moved = health.index ? health.index.token !== token : true;
		if (!worker.listed || wantQuery !== worker.query) {
			// Other filters may be asked for while their list is read: the last ones asked for win.
			do await first(wantQuery); while (wantQuery !== worker.query);
		} else if (all || moved) await changes();
		if (all || moved || wantKeep !== keptFor) await keep();
		if (!worker.loaded || health.cameras?.length !== worker.cameras.length) remember(health.cameras?.length ?? 0);
		worker.health = health;
		worker.loaded = true;
		worker.issue = false;
	} catch {
		worker.issue = true;
		return;
	}
	for (const fn of listeners) fn();
}

let running = null;
let again = false;
let wanted = false; // a caller asked for the list too

/**
 * Read the worker's state and what changed in its list now. One read runs
 * at a time; a call that arrives meanwhile is answered by one more read
 * after it, so it never gets an answer older than its own question. The
 * timer passes `false`: it asks for changes only when the worker's token
 * has moved.
 */
export function refresh(all = true) {
	wanted ||= all;
	if (running) {
		again = true;
		return running;
	}
	running = (async () => {
		do {
			const list = wanted;
			again = wanted = false;
			await once(list);
		} while (again);
	})().finally(() => (running = null));
	return running;
}

/**
 * Show the list for these filters (list.js queryOf), and hold the row of
 * `open` whatever they say. The rows in hand stay until the new ones arrive.
 */
export function show(query, open = '') {
	const changed = query !== wantQuery;
	const other = open !== wantKeep;
	wantQuery = query;
	wantKeep = open;
	if (!open) worker.kept = null;
	if (!watchers || document.hidden || !worker.loaded) return;
	// Other filters: their list at once, without a look at the worker's state first.
	if (changed) first(query).then(keep).catch(() => (worker.issue = true));
	else if (other) keep().catch(() => {});
}

let paging = null;
/** Read the next page of older events. Resolves when it is in the list. */
export function older(size = PAGE) {
	if (paging || !next || !worker.listed) return paging ?? Promise.resolve();
	const query = worker.query;
	const mine = turn;
	worker.reading = true;
	paging = (async () => {
		try {
			const page = await get(withQuery(`events/page?limit=${size}&days=1&before=${next}`, query));
			if (mine !== turn) return;
			worker.events = merge(worker.events, page.events ?? [], []);
			next = page.next ?? null;
			worker.more = !!next;
		} catch {
			worker.issue = true;
		} finally {
			paging = null;
			if (mine === turn) worker.reading = false;
		}
	})();
	return paging;
}

let watchers = 0;
let timer;
const tick = () => { if (!document.hidden) refresh(false); };
const shown = () => { if (!document.hidden) refresh(); };

/** Keep the state fresh while a Cameras view is mounted. Returns the stop function. */
export function watch() {
	if (!watchers++) {
		refresh();
		timer = setInterval(tick, EVERY);
		document.addEventListener('visibilitychange', shown);
	}
	return () => {
		if (--watchers) return;
		clearInterval(timer);
		document.removeEventListener('visibilitychange', shown);
	};
}
