// Jobs in the camera worker: one action over many events that runs there
// and goes on when this page is closed. Start one, follow it, stop it, and
// say what it did. Recently deleted is here too: what a delete can still
// bring back. No framework, so tests can use it.
import { get, send } from './api.js';
import { many, timeOf } from './list.js';

/** Time between two looks at a running job. */
export const POLL_MS = 400;

/**
 * Each action in the page's words: the title of its progress, what it did
 * to an event ("9 events judged again", "2 not judged again"), and its name
 * for "… did not start".
 */
export const ACTIONS = {
	delete: { name: 'The delete', title: (count) => `Deleting ${many(count, 'event')}`, done: 'moved to Recently deleted', not: 'deleted' },
	restore: { name: 'The restore', title: (count) => `Restoring ${many(count, 'event')}`, done: 'restored' },
	purge: { name: 'Removing for good', title: (count) => `Removing ${many(count, 'deleted event')} for good`, done: 'removed for good', not: 'removed' },
	judge: { name: 'Judging again', title: (count) => `Judging ${many(count, 'event')} again`, done: 'judged again' },
	right: { name: 'Marking right', title: (count) => `Marking ${many(count, 'verdict')} right`, done: 'marked right' }
};
/** A delete where the worker keeps nothing (its hours are 0): the event is gone at once. */
export const DELETE_AT_ONCE = { ...ACTIONS.delete, done: 'deleted' };

/**
 * Start a job. `what` names the events: `{ ids }` or `{ filter, except }`
 * for delete, judge and right; `{ ids }`, `{ job }` (what a delete job
 * moved) or `{ all: true }` for restore and purge.
 * @param {'delete' | 'restore' | 'purge' | 'judge' | 'right'} action
 * @param {object} what
 */
export const start = (action, what) => send('jobs', { action, ...what });

/** Stop a job after the event in hand. */
export const stop = (id) => send(`jobs/${id}/stop`);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * Follow a job to its end and return it as it ended. A worker that
 * restarted has forgotten the job: it comes back with state `lost`. A
 * worker that cannot be reached is asked again, a little later each time
 * (a restart takes a quarter of a minute); after `patience` failed looks in
 * a row the job comes back with state `unknown`, still running there for
 * all this page knows.
 * @param {any} job  As `start` returned it, or as the worker's state names it.
 * @param {{ progress?: (job: any) => void, every?: number, patience?: number, wait?: (ms: number) => Promise<void> }} [options]
 */
export async function follow(job, { progress, every = POLL_MS, patience = 8, wait = sleep } = {}) {
	let now = job;
	let missed = 0;
	progress?.(now);
	while (now.running) {
		await wait(every * (1 + missed));
		try {
			now = await get(`jobs/${job.id}`);
			missed = 0;
		} catch (error) {
			if (error?.status === 404) return { ...now, running: false, state: 'lost' };
			if (++missed >= patience) return { ...now, running: false, state: 'unknown' };
			continue;
		}
		progress?.(now);
	}
	return now;
}

/** The filters of the list as the worker's `filter`: the query as an object. */
export const filterOf = (query) => Object.fromEntries(new URLSearchParams(query));

/** Why the worker left an event as it was, in the words of a result line. */
export const SKIPPED = {
	recording: 'being recorded',
	busy: 'in use by the worker just then',
	unavailable: 'on the share, which is unavailable',
	missing: 'no longer there',
	skipped: 'never analysed',
	no_verdict: 'no verdict to confirm',
	already_right: 'already marked right',
	corrected: 'you said what the verdict should have been',
	not_asked: 'the model is not answering'
};

// A sentence loses its capital inside another one. A name such as OSError keeps it.
const lower = (text) => (/^[A-Z][a-z ]/.test(text) ? text.charAt(0).toLowerCase() + text.slice(1) : text);
const bare = (text) => text.replace(/[.\s]+$/, '');
const n = (value) => value.toLocaleString('en');
/** The worker's reason as part of a sentence: its first sentence, without the capital and the full stop. */
export const reasonOf = (text) => bare(lower((text || 'the worker could not do it').split(/\.\s/)[0]));
const leftWords = (left, noun) => `${many(left, noun)} ${left === 1 ? 'was' : 'were'} left as ${left === 1 ? 'it is' : 'they are'}`;

/**
 * What a job did, in sentences: "9 events moved to Recently deleted. 2 not
 * deleted: the event could not be moved (23:12, 23:14). 1 skipped: being
 * recorded. Stopped: 30 events were left as they are."
 * @param {any} job  As it ended (see `follow`).
 * @param {{ done: string, not?: string, noun?: string, skipped?: { count: number, why: string }[] }} words
 *   `done` as in "judged again"; `not` as in "judged" for "2 not judged";
 *   `skipped` is what the page left out before it asked, in the same words.
 */
export function jobWords(job, { done, not = done, noun = 'event', skipped = [] }) {
	const left = job.left ?? 0;
	// A job that was not seen to its end did at least what it had done at the last look.
	const unseen = (job.state === 'lost' || job.state === 'unknown') && left > 0;
	const parts = [`${unseen ? 'At least ' : ''}${many(job.ok ?? 0, noun)} ${done}.`];
	/** @type {Map<string, string[]>} */
	const reasons = new Map();
	for (const item of job.failed ?? []) {
		const reason = reasonOf(item.reason);
		reasons.set(reason, [...(reasons.get(reason) ?? []), item.id]);
	}
	let listed = 0;
	for (const [reason, ids] of reasons) {
		listed += ids.length;
		const times = ids.slice(0, 4).map(timeOf).join(', ') + (ids.length > 4 ? ` and ${n(ids.length - 4)} more` : '');
		parts.push(`${n(ids.length)} not ${not}: ${reason} (${times}).`);
	}
	// The worker lists the first failures by id and only counts the rest.
	if ((job.failures ?? 0) > listed) parts.push(`${n(job.failures - listed)} more not ${not}.`);
	/** @type {Map<string, number>} */
	const why = new Map();
	for (const item of skipped) if (item.count) why.set(item.why, (why.get(item.why) ?? 0) + item.count);
	for (const [word, count] of Object.entries(job.skipped ?? {})) {
		const words = SKIPPED[word] ?? word.replaceAll('_', ' ');
		if (count) why.set(words, (why.get(words) ?? 0) + count);
	}
	for (const [words, count] of why) parts.push(`${n(count)} skipped: ${words}.`);
	if (job.state === 'lost') parts.push(`The camera worker restarted before the job ended.${left ? ` Up to ${leftWords(left, noun)}.` : ''}`);
	else if (job.state === 'unknown') parts.push('The camera worker stopped answering. The job may still be running there.');
	else if (job.stopped) parts.push(`${bare(job.stopped.split(/\.\s/)[0])}${left ? `: ${leftWords(left, noun)}` : ''}.`);
	const failed = job.failures ?? 0;
	return {
		text: parts.join(' '),
		ok: job.ok ?? 0,
		failed,
		clean: failed === 0 && job.state === 'done'
	};
}

/** The reason beside each row a job could not do: id -> words. */
export const jobFlaws = (job, not) =>
	Object.fromEntries((job.failed ?? []).map((item) => [item.id, `Not ${not}: ${reasonOf(item.reason)}`]));

/** Why a job did not start, from the worker's refusal: "The delete did not start: too many jobs are waiting. Try again when one has finished." */
export function refusalWords(action, error) {
	const reason = bare(lower(error?.message || 'the camera worker did not answer'));
	return `${ACTIONS[action]?.name ?? 'The job'} did not start: ${reason}.`;
}

/** "24 hours", "1 hour", "30 minutes": how long a deleted event is kept. */
export function keptFor(hours) {
	if (!(hours > 0)) return '';
	if (hours < 1) return many(Math.max(1, Math.round(hours * 60)), 'minute');
	return many(Math.round(hours * 10) / 10, 'hour');
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
/** "Dec 25" from an event id. */
export const dayOfId = (id) => `${MONTHS[Number(id.slice(4, 6)) - 1] ?? ''} ${Number(id.slice(6, 8))}`.trim();

/** Recently deleted. */
export const trash = {
	list: () => get('trash'),
	/** One deleted event's row, or null when it is not there. */
	async one(id) {
		try {
			return await get(`trash/${id}`);
		} catch (error) {
			if (error?.status === 404) return null;
			throw error;
		}
	},
	restore: (id) => send(`trash/${id}/restore`),
	/** Remove one for good, now. */
	purge: (id) => send(`trash/${id}`, null, 'DELETE')
};
