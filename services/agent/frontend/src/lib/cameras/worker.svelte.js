// What the camera worker says about itself and its newest events, shared by
// the four Cameras views. One poll for all of them, none in a hidden tab.
import { get } from './api.js';
import { LIST_LIMIT } from './list.js';

const EVERY = 4000;
// The list is read with every look at the worker's state while that state
// moves, and at least this often while it does not.
const LIST_EVERY = 30000;

class Worker {
	health = $state.raw(null);
	events = $state.raw([]); // the newest rows, newest first, at most LIST_LIMIT
	loaded = $state(false); // the worker has answered at least once
	issue = $state(false); // it did not answer the last time

	get cameras() {
		return this.health?.cameras ?? [];
	}

	/** The worker lists no more than this, so older events may be missing. */
	get full() {
		return this.events.length >= LIST_LIMIT;
	}

	/** A camera's name, or its id while the name is not known. */
	nameOf(id) {
		return this.cameras.find((c) => c.id === id)?.name ?? id;
	}
}

export const worker = new Worker();

const listeners = new Set();
/** Call `fn` after every successful refresh. Returns a function that stops it. */
export function onRefresh(fn) {
	listeners.add(fn);
	return () => listeners.delete(fn);
}

// What in the worker's state tells that the list may have changed: an
// event opened or closed, an analysis, a verdict, a move to the share, a job.
function pulse(health) {
	return JSON.stringify([
		health.event, health.analysing, health.queued, health.counts,
		health.cameras?.map((cam) => [cam.id, cam.event, cam.counts?.events]),
		health.verdict && [health.verdict.queued, health.verdict.unanswered, health.verdict.job?.running, health.verdict.job?.done],
		health.archive && [health.archive.available, health.archive.archiving, health.archive.waiting, health.archive.share_events, health.archive.last_event],
		health.retag && [health.retag.running, health.retag.done],
		health.thumbs && [health.thumbs.running, health.thumbs.done]
	]);
}

// A row that did not change keeps its object, so the list redraws only the
// rows that did.
let known = new Map(); // id -> { text, row }
function settle(list) {
	const next = new Map();
	let same = list.length === worker.events.length;
	const rows = list.map((row, index) => {
		const text = JSON.stringify(row);
		const old = known.get(row.id);
		const kept = old?.text === text ? old.row : row;
		next.set(row.id, { text, row: kept });
		if (kept !== worker.events[index]) same = false;
		return kept;
	});
	known = next;
	return same ? worker.events : rows;
}

let beat = ''; // pulse() at the last list read
let listAt = 0; // when that was

/** @param {boolean} all  Read the list whatever the state says. */
async function once(all) {
	try {
		const health = await get('health');
		const now = pulse(health);
		if (all || !worker.loaded || now !== beat || Date.now() - listAt >= LIST_EVERY) {
			const list = await get(`events?limit=${LIST_LIMIT}`);
			worker.events = settle(Array.isArray(list) ? list : []);
			beat = now;
			listAt = Date.now();
		}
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
 * Read the worker's state and its list now. One read runs at a time; a call
 * that arrives meanwhile is answered by one more read after it, so it never
 * gets an answer older than its own question. The timer passes `false`: it
 * reads the list only when the state has moved, or after LIST_EVERY.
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
