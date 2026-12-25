// Actions on several events at once: what a delete would remove, and one
// request per event through the shared runner, a few at a time. The worker
// has no route for several events yet, so every action here is the
// one-event route in a loop. No framework, so tests can use it.
import { failures, run, tally } from '../bulk/runner.js';
import { isPending, kindsOf, levelFor, many, timeOf } from './list.js';

/** A job this small shows no progress, only its result. */
export const SMALL_JOB = 6;
/** Requests in flight at once. Judging asks the chat model, so it goes slower. */
export const AT_ONCE = { delete: 4, right: 4, judge: 2 };

/** "about 1.1 GB", "about 340 MB", "under 1 MB". */
export function sizeWords(bytes) {
	if (bytes >= 1e9) return `about ${(bytes / 1e9).toFixed(1)} GB`;
	if (bytes >= 1e6) return `about ${Math.round(bytes / 1e6)} MB`;
	return bytes > 0 ? 'under 1 MB' : 'nothing';
}

/**
 * What deleting these rows would do. An event that is being recorded and
 * one on a share that is away cannot be deleted: they are left out and
 * counted.
 * @param {readonly any[]} rows
 */
export function deletePlan(rows) {
	const recording = rows.filter((e) => e.state === 'recording');
	const away = rows.filter((e) => e.state !== 'recording' && e.available === false);
	const go = rows.filter((e) => e.state !== 'recording' && e.available !== false);
	const level = (e) => levelFor(e);
	return {
		go, recording, away,
		bytes: go.reduce((sum, e) => sum + (e.bytes ?? 0), 0),
		none: go.filter((e) => level(e) === 'none').length,
		flagged: go.filter((e) => level(e) === 'notable' || level(e) === 'concern').length,
		people: go.filter((e) => kindsOf(e).person > 0 || e.names?.length).length
	};
}

/** The confirmation's list of facts: what is in the selection that the owner might not expect. */
export function deleteFacts(plan) {
	const n = (value) => value.toLocaleString('en');
	return [
		{ label: 'Video and pictures', value: sizeWords(plan.bytes) },
		{ label: 'No concern', value: n(plan.none) },
		{ label: 'Notable or concern', value: n(plan.flagged), warn: plan.flagged > 0 },
		{ label: 'With a person in them', value: n(plan.people), warn: plan.people > 0 },
		...(plan.recording.length ? [{ label: 'Skipped: being recorded', value: n(plan.recording.length), warn: true }] : []),
		...(plan.away.length ? [{ label: 'Skipped: on the share, which is unavailable', value: n(plan.away.length), warn: true }] : [])
	];
}

/** The rows an action applies to, and those it must leave out. */
export const applies = {
	/** A verdict can be confirmed once there is one. */
	right: (e) => ['none', 'notable', 'concern'].includes(levelFor(e)),
	/** A finished event whose report can be read. */
	judge: (e) => !isPending(e) && e.available !== false
};

/**
 * One request per item, `size` at a time. An item whose request fails gets
 * the reason as its status; the run goes on with the rest. After `stopped()`
 * turns true no further request is sent.
 * @template {{ id: string }} T
 * @param {readonly T[]} items
 * @param {(item: T) => Promise<{ ok: boolean, status: string } | void>} one  Throws with the reason when refused.
 * @param {{ size: number, progress?: (done: number, total: number) => void, stopped?: () => boolean }} options
 */
export function each(items, one, { size, progress, stopped = () => false }) {
	return run(items, {
		size, progress,
		send: (chunk) => Promise.all(chunk.map(async (item) => {
			if (stopped()) return { id: item.id, ok: false, status: 'stopped before it was reached' };
			try {
				return { id: item.id, ok: true, status: 'done', ...(await one(item)) };
			} catch (error) {
				return { id: item.id, ok: false, status: error?.message || 'the request failed' };
			}
		}))
	});
}

const lower = (text) => text.charAt(0).toLowerCase() + text.slice(1);

/**
 * What happened to everything, in sentences: "9 events deleted. 2 not
 * deleted: the share is unavailable (23:12, 23:14). 1 skipped: being
 * recorded."
 * @param {import('../bulk/runner.js').Outcome} outcome
 * @param {{ done: string, skipped?: { count: number, why: string }[] }} words  `done` as in "deleted", "judged again".
 */
export function resultWords(outcome, { done, skipped = [] }) {
	const counts = tally(outcome);
	const parts = [`${many(counts.ok, 'event')} ${done}.`];
	for (const { reason, ids } of failures(outcome, (status) => status)) {
		const times = ids.slice(0, 4).map(timeOf).join(', ') + (ids.length > 4 ? ` and ${ids.length - 4} more` : '');
		parts.push(`${ids.length.toLocaleString('en')} not ${done}: ${lower(reason)} (${times}).`);
	}
	for (const { count, why } of skipped) if (count) parts.push(`${count.toLocaleString('en')} skipped: ${why}.`);
	return { text: parts.join(' '), ok: counts.ok, failed: counts.failed, clean: counts.failed === 0 };
}

/** The reason beside each row that an action left as it was: id -> words. */
export const flaws = (outcome, done) =>
	Object.fromEntries(outcome.results.filter((result) => !result.ok).map((result) => [result.id, `Not ${done}: ${lower(result.status)}`]));
