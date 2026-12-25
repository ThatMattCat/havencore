// What the camera worker says about itself and its newest events, shared by
// the four Cameras views. One poll for all of them, none in a hidden tab.
import { get } from './api.js';

const EVERY = 4000;

class Worker {
	health = $state.raw(null);
	events = $state.raw([]); // the newest 100 rows, newest first
	loaded = $state(false); // the worker has answered at least once
	issue = $state(false); // it did not answer the last time

	get cameras() {
		return this.health?.cameras ?? [];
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

async function once() {
	try {
		const [health, list] = await Promise.all([get('health'), get('events?limit=100')]);
		worker.health = health;
		worker.events = Array.isArray(list) ? list : [];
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

/**
 * Read the worker's state now. One read runs at a time; a call that arrives
 * meanwhile is answered by one more read after it, so it never gets an
 * answer older than its own question.
 */
export function refresh() {
	if (running) {
		again = true;
		return running;
	}
	running = (async () => {
		do {
			again = false;
			await once();
		} while (again);
	})().finally(() => (running = null));
	return running;
}

let watchers = 0;
let timer;
const shown = () => { if (!document.hidden) refresh(); };

/** Keep the state fresh while a Cameras view is mounted. Returns the stop function. */
export function watch() {
	if (!watchers++) {
		refresh();
		timer = setInterval(shown, EVERY);
		document.addEventListener('visibilitychange', shown);
	}
	return () => {
		if (--watchers) return;
		clearInterval(timer);
		document.removeEventListener('visibilitychange', shown);
	};
}
