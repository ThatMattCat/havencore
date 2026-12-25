// The open event: its report, its camera's shapes and the actions on it.
// The Events page decides which event is open (from the address) and calls
// open() and close(); the parts of the event view read `opened`.
import { get, send, whyNot } from './api.js';
import { clockOf } from './format.js';
import { onRefresh, refresh, worker } from './worker.svelte.js';
import { fail, show } from '$lib/ui/toasts.svelte.js';

class Opened {
	id = $state(''); // the event asked for, '' when none
	detail = $state.raw(null); // its report
	zones = $state.raw(null); // the shapes drawn on its camera
	loading = $state(false);
	missing = $state(''); // why it cannot be shown
	said = $state(''); // the note being typed under "Was this right?"
	busy = $state(''); // the action in flight
}

export const opened = new Opened();

let turn = 0; // counts open() calls, so that a late answer is dropped
let saidStored = ''; // the saved note the field was last filled from
let preloaded = null; // a report read by probe(), for the open() that follows
let watching = null; // { id, seen, at } while a re-analysis is awaited

/**
 * Show one event. A newer call wins: the answer for an event that is no
 * longer the chosen one is dropped. Reading the same event again (after an
 * action or a change of state) keeps what is on screen until the answer is in.
 */
export async function open(id) {
	const mine = ++turn;
	const changed = id !== opened.id;
	if (changed) {
		opened.id = id;
		opened.detail = opened.zones = null;
		opened.missing = '';
		opened.loading = true;
	}
	let next = null, shapes = null, problem = null;
	try {
		next = preloaded?.id === id ? preloaded.detail : await get(`events/${id}`);
		shapes = await get(`cameras/${next.camera}/zones`).catch(() => null);
	} catch (error) {
		problem = error;
	}
	preloaded = null;
	if (mine !== turn) return;
	opened.loading = false;
	// A report on screen survives a read that failed for a moment, but not
	// the news that the event is gone.
	if (problem && !changed && opened.detail && problem.status !== 404) return;
	opened.detail = next;
	opened.zones = shapes;
	opened.missing = problem ? `This event ${whyNot(problem)}.` : '';
	// A note being typed survives a refresh of the same event.
	const stored = next?.feedback?.note ?? '';
	if (changed || opened.said === saidStored) opened.said = stored;
	saidStored = stored;
}

export function close() {
	turn += 1;
	opened.id = opened.missing = opened.said = '';
	opened.detail = opened.zones = null;
	opened.loading = false;
	saidStored = '';
}

/**
 * Before following a link to another event: can it be read? If not, the
 * open event stays and a toast says why. The report is kept for open().
 */
export async function probe(id) {
	try {
		preloaded = { id, detail: await get(`events/${id}`) };
		return true;
	} catch (error) {
		fail(`The event at ${clockOf(id)} ${whyNot(error)}.`);
		return false;
	}
}

async function act(name, run) {
	opened.busy = name;
	try {
		await run();
	} finally {
		opened.busy = '';
	}
}

/** Ask for this event's verdict again from its stored report. No video is read. */
export const judge = (id) => act('judge', async () => {
	try {
		const { result } = await send(`events/${id}/verdict?force=true`);
		await open(id);
		if (result === 'no_verdict') fail('The model gave no verdict this time.');
		else show('Judged again.');
	} catch (error) {
		fail(`Could not judge: ${error.message}`);
	}
});

/** The owner's "was this right?". It is stored on the event and changes nothing else. */
export const answer = (id, right) => act('answer', async () => {
	try {
		await send(`events/${id}/feedback`, { right, note: opened.said.trim() }, 'PUT');
		await open(id);
		refresh();
	} catch (error) {
		fail(`Could not save: ${error.message}`);
	}
});

/** Re-apply the camera's current shapes to this event. No video is read. */
export const retag = (id) => act('retag', async () => {
	try {
		await send(`events/${id}/retag`);
		await open(id);
		show('Tagged with the current shapes.');
	} catch (error) {
		fail(`Could not re-tag: ${error.message}`);
	}
});

/** Follow an analysis that was asked for, and read the event again when it ends. */
export function awaitAnalysis(id) {
	watching = { id, seen: false, at: Date.now() };
}

export const reanalyse = (id) => act('analyse', async () => {
	try {
		await send(`events/${id}/analyse`);
		awaitAnalysis(id);
		show('Re-analysis queued. This takes a minute or two.');
	} catch (error) {
		fail(`Could not queue re-analysis: ${error.message}`);
	}
});

/**
 * Delete one event. The worker refuses while the event is being moved or
 * re-tagged (409) and while its share is away (503): the event then stays
 * and a toast says why. True when it is gone.
 */
export async function remove(id) {
	let done = false;
	await act('delete', async () => {
		try {
			await send(`events/${id}`, null, 'DELETE');
			done = true;
			show('Event deleted.');
			refresh();
		} catch (error) {
			fail(`Not deleted: ${error.message}`);
		}
	});
	return done;
}

// After each refresh: read the open event again when its state moved, and
// notice the end of an awaited analysis.
onRefresh(async () => {
	const row = worker.events.find((e) => e.id === opened.id);
	if (row && opened.detail && row.state !== opened.detail.state) open(opened.id);
	if (!watching) return;
	const health = worker.health;
	if (health.analysing === watching.id) watching.seen = true;
	else if (watching.seen || (!health.queued && Date.now() - watching.at > 15000)) {
		const { id } = watching;
		watching = null;
		if (opened.id === id) {
			await open(id);
			show('Re-analysis finished.');
		}
	}
});
