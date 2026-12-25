// The worker's jobs as the Cameras pages show them: one progress toast with
// Stop for a job of more than six events, one result toast for every job,
// and Undo after a delete. A job runs in the worker, so it is followed from
// whichever view is open, and found again after a reload. The delete of one
// event, which needs no job, is here too.
import { busy as progress, fail, show } from '$lib/ui/toasts.svelte.js';
import { send } from './api.js';
import { SMALL_JOB } from './bulk.js';
import { ACTIONS, DELETE_AT_ONCE, follow, jobFlaws, jobWords, reasonOf, refusalWords, start, stop, trash } from './jobs.js';
import { refresh, worker } from './worker.svelte.js';

class Work {
	active = $state(0); // jobs this page follows now
	starting = $state(0); // requests to start one that have not been answered
	flaws = $state.raw({}); // event id -> why the last action left it as it was
}

export const work = new Work();

const followed = new Set(); // the jobs this page follows or has followed, by id

/** For an answer that arrives while a job runs: a dialog that was open when one started elsewhere. */
export const BUSY = 'Another job is running in the camera worker. Try again when it has ended.';

/** Does the worker keep a deleted event for a while (Recently deleted)? */
export const keeps = () => (worker.health?.trash?.hours ?? 0) > 0;

const wordsFor = (action) => (action === 'delete' && !keeps() ? DELETE_AT_ONCE : ACTIONS[action]);

/**
 * Ask the worker to start a job. When it refuses, a toast says why (too
 * many jobs wait, verdicts are off) and null comes back.
 * @param {'delete' | 'restore' | 'purge' | 'judge' | 'right'} action
 * @param {object} what  See jobs.js start().
 * @param {(error: any) => string} [refused]  Other words for a refusal; '' for the usual ones.
 */
export async function begin(action, what, refused) {
	work.starting += 1;
	try {
		const job = await start(action, what);
		followed.add(job.id);
		return job;
	} catch (error) {
		fail(refused?.(error) || refusalWords(action, error));
		return null;
	} finally {
		work.starting -= 1;
	}
}

/**
 * Follow a job to its end. More than six events: a progress toast with
 * Stop. Then one toast with what it did, the reason beside each event it
 * could not do (`work.flaws`), and the list read again.
 * @param {any} job  As the worker gave it.
 * @param {{ words?: { title: (count: number) => string, done: string, not?: string }, skipped?: { count: number, why: string }[],
 *   undo?: (ended: any) => (() => unknown) | null }} [how]
 *   `skipped` is what the page left out before it asked; `undo` gives the result toast its Undo.
 * @returns {Promise<any>} The job as it ended (state done, stopped, lost or unknown).
 */
export async function see(job, { words = wordsFor(job.action), skipped = [], undo } = {}) {
	followed.add(job.id);
	work.active += 1;
	work.flaws = {};
	let toast = null;
	if (job.total > SMALL_JOB) {
		toast = progress(words.title(job.total), {
			done: job.done ?? 0, total: job.total,
			stop: async () => {
				toast.update({ message: `${words.title(job.total)}: stopping after the event in hand`, stop: null });
				try {
					await stop(job.id);
				} catch {
					// The job ended meanwhile, or the worker is away: following it says which.
				}
			}
		});
	}
	let ended;
	try {
		ended = await follow(job, { progress: (now) => toast?.update({ done: now.done ?? 0 }) });
	} finally {
		work.active -= 1;
	}
	// A worker that stopped answering may still run it: it is taken up again when the worker says so.
	if (ended.state === 'unknown') followed.delete(job.id);
	const result = jobWords(ended, { ...words, skipped });
	work.flaws = jobFlaws(ended, words.not ?? words.done);
	const back = undo?.(ended) ?? null;
	const options = { ...(result.clean ? {} : { kind: 'bad' }), ...(back ? { undo: back } : {}) };
	if (toast) toast.finish(result.text, options);
	else show(result.text, options);
	await refresh();
	return ended;
}

/**
 * The Undo of a delete job: bring back what it moved to Recently deleted.
 * `what` is `{ ids }` where the page knows them, or `{ job }`.
 * Null when there is nothing to bring back, or no way to.
 */
export function undoOf(ended, what) {
	if (!keeps() || !(ended.ok > 0) || ended.state === 'unknown') return null;
	// A worker that restarted has forgotten the job, and with it which events the job moved.
	if (ended.state === 'lost' && !what.ids) return null;
	return async () => {
		const job = await begin('restore', what, (error) =>
			error?.status === 404 ? 'Undo is no longer possible here: the camera worker restarted. The events are in Recently deleted in Settings.' : '');
		if (job) await see(job);
	};
}

/**
 * A job runs in the worker that this page does not follow: it was started
 * before a reload, or somewhere else. Follow it to its result.
 * @param {any} found  `health.jobs.running`.
 */
export function adopt(found) {
	if (!found?.id || !found.running || followed.has(found.id) || work.starting || !ACTIONS[found.action]) return;
	see(found, found.action === 'delete' ? { undo: (ended) => undoOf(ended, { job: ended.id }) } : {});
}

/**
 * Delete one event, at once. Where the worker keeps it for a while the
 * toast offers Undo. A refusal (it is being recorded, moved or judged; its
 * share is away) leaves the event and says why. True when it is gone.
 */
export async function removeOne(id) {
	let answer;
	try {
		answer = await send(`events/${id}`, null, 'DELETE');
	} catch (error) {
		if (error.status === 404) {
			show('This event was already deleted.');
			refresh();
			return true;
		}
		fail(`Not deleted: ${error.message}`);
		work.flaws = { [id]: `Not deleted: ${reasonOf(error.message)}` };
		return false;
	}
	work.flaws = {};
	if (answer?.trashed) show('Event moved to Recently deleted.', { undo: () => restoreOne(id) });
	else show('Event deleted.');
	refresh();
	return true;
}

/** Bring one event back from Recently deleted. True when it is back. */
export async function restoreOne(id) {
	try {
		await trash.restore(id);
	} catch (error) {
		fail(error.status === 404 ? 'Not restored: the event is no longer in Recently deleted.' : `Not restored: ${error.message}`);
		await refresh();
		return false;
	}
	show('Event restored.');
	await refresh();
	return true;
}
