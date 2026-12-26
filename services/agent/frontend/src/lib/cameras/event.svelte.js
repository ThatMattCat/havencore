// The open event: its report, its camera's shapes and the actions on it.
// The Events page decides which event is open (from the address) and calls
// open() and close(); the parts of the event view read `opened`.
import { get, send, whyNot } from './api.js';
import { LEVELS, clockOf } from './format.js';
import { trash } from './jobs.js';
import { linksOf, subjectsOf } from './subjects.js';
import { removeOne } from './work.svelte.js';
import { onRefresh, refresh, worker } from './worker.svelte.js';
import { fail, show } from '$lib/ui/toasts.svelte.js';

class Opened {
	id = $state(''); // the event asked for, '' when none
	detail = $state.raw(null); // its report
	zones = $state.raw(null); // the shapes drawn on its camera
	loading = $state(false);
	missing = $state(''); // why it cannot be shown
	problem = $state(''); // gone, share or worker: which kind of reason that is
	deleted = $state.raw(null); // a gone event's row in Recently deleted, while it can be brought back
	chain = $state.raw(null); // the visit it belongs to: { steps: [{ id, gap }], complete }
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
		opened.missing = opened.problem = '';
		opened.deleted = null;
		// Moving along a visit keeps its chain on screen.
		if (!opened.chain?.steps.some((step) => step.id === id)) opened.chain = null;
		opened.loading = true;
	}
	let next = null, shapes = null, problem = null, deleted = null;
	try {
		next = preloaded?.id === id ? preloaded.detail : await get(`events/${id}`);
		shapes = await get(`cameras/${next.camera}/zones`).catch(() => null);
	} catch (error) {
		problem = error;
		// Gone from the list: is it in Recently deleted? A worker that keeps nothing is not asked.
		if (error?.status === 404 && (!worker.health || worker.health.trash?.hours > 0)) deleted = await trash.one(id).catch(() => null);
	}
	preloaded = null;
	if (mine !== turn) return;
	opened.loading = false;
	// A report on screen survives a read that failed for a moment, but not
	// the news that the event is gone.
	if (problem && !changed && opened.detail && problem.status !== 404) return;
	opened.detail = next;
	opened.zones = shapes;
	opened.deleted = deleted;
	opened.missing = problem ? `This event ${whyNot(problem)}.` : '';
	opened.problem = !problem ? '' : problem.status === 404 ? 'gone' : problem.status === 503 && !/worker unavailable/i.test(problem.message) ? 'share' : 'worker';
	if (next) visit(next);
	// A note being typed survives a refresh of the same event.
	const stored = next?.feedback?.note ?? '';
	if (changed || opened.said === saidStored) opened.said = stored;
	saidStored = stored;
}

export function close() {
	turn += 1;
	opened.id = opened.missing = opened.problem = opened.said = '';
	opened.detail = opened.zones = opened.chain = opened.deleted = null;
	opened.loading = false;
	saidStored = '';
}

/** Read the open event again after it could not be shown, with the loading state. */
export function retry() {
	const id = opened.id;
	if (!id) return;
	opened.id = '';
	return open(id);
}

// --- The visit: the events linked to the open one on its camera ---------------
// A report names only its two neighbours, so the chain is walked outwards
// one report at a time, a few steps each way. What a report links to is
// kept, so that moving along a chain reads each report once.

const HOPS = 6;
const links = new Map(); // event id -> { before, after }

function linked(detail) {
	const found = linksOf(subjectsOf(detail.analysis));
	if (links.size > 200) links.clear();
	links.set(detail.id, found);
	return found;
}

async function linksAt(id) {
	if (links.has(id)) return links.get(id);
	try {
		return linked(await get(`events/${id}`));
	} catch {
		return null; // gone or away: the chain ends here as far as it can be shown
	}
}

async function visit(detail) {
	const mine = turn;
	const own = linked(detail);
	if (!own.before && !own.after) {
		opened.chain = null;
		return;
	}
	// `gap` is the time since the step before it ended.
	let steps = [
		...(own.before ? [{ id: own.before.event, gap: null }] : []),
		{ id: detail.id, gap: own.before?.gap_ms ?? null },
		...(own.after ? [{ id: own.after.event, gap: own.after.gap_ms }] : [])
	];
	// Keep a chain that is already shown for this visit until the new walk is done.
	if (!opened.chain?.steps.some((step) => step.id === detail.id)) opened.chain = { steps, complete: false };
	for (let hop = 0; hop < HOPS && own.before; hop++) {
		const first = steps[0];
		const before = (await linksAt(first.id))?.before;
		if (mine !== turn) return;
		if (!before || steps.some((step) => step.id === before.event)) break;
		steps = [{ id: before.event, gap: null }, { ...first, gap: before.gap_ms }, ...steps.slice(1)];
	}
	for (let hop = 0; hop < HOPS && own.after; hop++) {
		const after = (await linksAt(steps.at(-1).id))?.after;
		if (mine !== turn) return;
		if (!after || steps.some((step) => step.id === after.event)) break;
		steps = [...steps, { id: after.event, gap: after.gap_ms }];
	}
	opened.chain = { steps, complete: true };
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

/**
 * An action failed. When the worker says the event is not there (404), it
 * was deleted meanwhile: read it again, so that the view says so instead of
 * offering more actions on it.
 */
function failed(id, error, text) {
	fail(text);
	if (error?.status === 404 && opened.id === id) open(id);
}

/** The event's video is missing: read the report again, in case the whole event is gone. */
export function recheck(id) {
	if (opened.id === id) return open(id);
}

/** Ask for this event's verdict again from its stored report. No video is read. */
export const judge = (id) => act('judge', async () => {
	try {
		const { result } = await send(`events/${id}/verdict?force=true`);
		await open(id);
		if (result === 'no_verdict') fail('The model gave no verdict this time.');
		else show('Judged again.');
	} catch (error) {
		failed(id, error, `Could not judge: ${error.message}`);
	}
});

/**
 * The owner's "was this right?". It is stored on the event; the verdict
 * itself is not changed. `right` is true, false, or undefined to keep the
 * answer and save only the note. `should` (none, notable, concern) is what
 * the verdict should have been: the event then shows that level as the
 * owner's. `should` null takes that back and keeps "wrong" and the note.
 * The answer is sent whole, so a note saved later keeps the level.
 */
export const answer = (id, right, should) => act('answer', async () => {
	try {
		const stored = opened.detail?.feedback;
		const body = { right: right ?? stored?.right ?? null, note: opened.said.trim() };
		if (should) body.should = should;
		else if (should === undefined && body.right === false && stored?.should) body.should = stored.should;
		await send(`events/${id}/feedback`, body, 'PUT');
		await open(id);
		refresh();
		if (should) show(`Noted: it should have been ${LEVELS[should] ?? should}. This event now shows your answer.`);
		else if (should === null) show('Your correction was removed.');
		else if (right === undefined) show('Note saved.');
	} catch (error) {
		failed(id, error, `Could not save: ${error.message}`);
	}
});

/** Take the owner's answer and note off the event again. */
export const unanswer = (id) => act('answer', async () => {
	try {
		await send(`events/${id}/feedback`, { right: null, note: '' }, 'PUT');
		opened.said = '';
		await open(id);
		refresh();
		show('Your answer was removed.');
	} catch (error) {
		failed(id, error, `Could not remove: ${error.message}`);
	}
});

// --- Corrections ----------------------------------------------------------------
// The worker says in /health which corrections it accepts: `corrections`
// lists `should`, `identity` and `species`, and `animals` what an animal can
// be said to be. A worker that does not say so gets none of the controls.

/** Whether the worker accepts this correction: should, identity or species. */
export const accepts = (what) => worker.health?.corrections?.includes(what) ?? false;

/** What the owner can say an animal is, as the worker lists it. */
export const animals = () => worker.health?.animals ?? [];

// The worker judges the event again after a correction, unless the owner
// said what the level should be.
const judging = (found) => (found?.judging ? ' The event is being judged again.' : '');

/**
 * Correct one subject. `what` is identity (`{ name: null }` for "not this
 * person", `{ confirm: true }` for "yes, them") or species (`{ wrong: true }`
 * with `species` when the owner knows what it was). The worker stores the
 * owner's word on this event only: no face is enrolled. True when stored.
 */
export async function correct(id, subject, what, body, done) {
	let stored = false;
	await act('correct', async () => {
		try {
			const found = await send(`events/${id}/subjects/${subject}/${what}`, body, what === 'identity' ? 'POST' : 'PUT');
			stored = true;
			await open(id);
			refresh();
			show(done + judging(found));
		} catch (error) {
			failed(id, error, `Not corrected: ${error.message}`);
		}
	});
	return stored;
}

/** "Remove my correction": the subject says again what the analysis found. */
export const uncorrect = (id, subject, what) => act('correct', async () => {
	try {
		const found = await send(`events/${id}/subjects/${subject}/${what}`, undefined, 'DELETE');
		await open(id);
		refresh();
		show(`Your correction was removed.${judging(found)}`);
	} catch (error) {
		failed(id, error, `Not removed: ${error.message}`);
	}
});

/** Re-apply the camera's current shapes to this event. No video is read. */
export const retag = (id) => act('retag', async () => {
	try {
		await send(`events/${id}/retag`);
		await open(id);
		show('The current zones were applied.');
	} catch (error) {
		failed(id, error, `The zones were not applied: ${error.message}`);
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
		show('The video will be analysed again. This takes a minute or two.');
	} catch (error) {
		failed(id, error, `Not queued for analysis: ${error.message}`);
	}
});

/**
 * Delete one event. Where the worker keeps deleted events for a while, the
 * toast offers Undo. The worker refuses while the event is being moved or
 * re-tagged (409) and while its share is away (503): the event then stays
 * and a toast says why. True when it is gone.
 */
export async function remove(id) {
	let done = false;
	await act('delete', async () => {
		done = await removeOne(id);
	});
	return done;
}

/**
 * Bring the open event back from Recently deleted and show it again. When
 * it is no longer there the view says how things stand now.
 */
export const restore = (id) => act('restore', async () => {
	try {
		await trash.restore(id);
		show('Event restored.');
	} catch (error) {
		fail(error.status === 404 ? 'Not restored: the event is no longer in Recently deleted.' : `Not restored: ${error.message}`);
		if (error.status !== 404) return;
	}
	await refresh();
	if (opened.id === id) await retry();
});

// After each refresh: read the open event again when its state moved, and
// notice the end of an awaited analysis.
onRefresh(async () => {
	const row = worker.rowOf(opened.id);
	// Its state moved, or it has a newer verdict than the one on screen (a
	// correction is followed by one a few seconds later).
	const newer = Date.parse(row?.verdict?.at ?? '') > (Date.parse(opened.detail?.verdict?.at ?? '') || 0);
	if (row && opened.detail && (row.state !== opened.detail.state || newer)) open(opened.id);
	if (!watching) return;
	const health = worker.health;
	if (health.analysing === watching.id) watching.seen = true;
	else if (watching.seen || (!health.queued && Date.now() - watching.at > 15000)) {
		const { id } = watching;
		watching = null;
		if (opened.id === id) {
			await open(id);
			show('The video was analysed again.');
		}
	}
});
