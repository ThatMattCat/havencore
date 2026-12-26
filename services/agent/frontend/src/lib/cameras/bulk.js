// Actions on several events at once: what a delete would remove and how it
// asks, and which rows an action applies to. The actions themselves run as
// jobs in the worker (jobs.js). No framework, so tests can use it.
import { isPending, kindsOf, levelFor, many } from './list.js';

/** A job this small shows no progress, only its result. */
export const SMALL_JOB = 6;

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
		count: go.length,
		skipped: { recording: recording.length, unavailable: away.length },
		bytes: go.reduce((sum, e) => sum + (e.bytes ?? 0), 0),
		none: go.filter((e) => level(e) === 'none').length,
		flagged: go.filter((e) => level(e) === 'notable' || level(e) === 'concern').length,
		people: go.filter((e) => kindsOf(e).person > 0 || e.names?.length).length
	};
}

/**
 * The same for a selection the page does not hold row by row ("all that
 * match"), from the worker's answer to `events/selection`.
 * @param {{ events: number, bytes: number, none: number, flagged: number, people: number, recording: number, unavailable: number }} found
 */
export function planOf(found) {
	const skipped = { recording: found.recording ?? 0, unavailable: found.unavailable ?? 0 };
	return {
		count: Math.max(0, (found.events ?? 0) - skipped.recording - skipped.unavailable),
		skipped,
		bytes: found.bytes ?? 0, none: found.none ?? 0, flagged: found.flagged ?? 0, people: found.people ?? 0
	};
}

/** The confirmation's list of facts: what is in the selection that the owner might not expect. */
export function deleteFacts(plan) {
	const n = (value) => value.toLocaleString('en');
	const skipped = plan.skipped ?? { recording: plan.recording?.length ?? 0, unavailable: plan.away?.length ?? 0 };
	return [
		{ label: 'Video and pictures', value: sizeWords(plan.bytes) },
		{ label: 'No concern', value: n(plan.none) },
		{ label: 'Notable or concern', value: n(plan.flagged), warn: plan.flagged > 0 },
		{ label: 'With a person in them', value: n(plan.people), warn: plan.people > 0 },
		...(skipped.recording ? [{ label: 'Skipped: being recorded', value: n(skipped.recording), warn: true }] : []),
		...(skipped.unavailable ? [{ label: 'Skipped: on the share, which is unavailable', value: n(skipped.unavailable), warn: true }] : [])
	];
}

/**
 * The question before a delete. `kept` is how long a deleted event can be
 * brought back ("24 hours", jobs.js keptFor); '' when the worker keeps
 * nothing and the delete is for good.
 * @param {number} count @param {string} kept
 */
export function deleteWords(count, kept) {
	const one = count === 1;
	return {
		title: `Delete ${many(count, 'event')}?`,
		confirm: `Delete ${many(count, 'event')}`,
		text: kept
			? [`${one ? 'It leaves' : 'They leave'} the list now. ${one ? 'Its' : 'Their'} video and pictures are removed from storage after ${kept}; until then you can bring ${one ? 'it' : 'them'} back from Recently deleted in Settings.`]
			: [
				`${one ? 'Its video, pictures and report are' : 'Their video, pictures and reports are'} removed from storage.`,
				'This is permanent. A deleted event cannot be restored.'
			]
	};
}

/** Why nothing of a selection can be deleted. */
export const cannotDelete = (count, skipped) =>
	count === 1
		? `This event cannot be deleted: ${skipped.recording ? 'it is being recorded' : 'it is on the share, which is unavailable'}.`
		: `None of the ${count.toLocaleString('en')} selected events can be deleted: they are being recorded, or on the share, which is unavailable.`;

/** The rows an action applies to, and those it must leave out. */
export const applies = {
	/** A verdict can be confirmed once there is one. */
	right: (e) => ['none', 'notable', 'concern'].includes(levelFor(e)),
	/** A finished event whose report can be read. */
	judge: (e) => !isPending(e) && e.available !== false
};

/**
 * Why "Right" has nothing to mark: every selected verdict is marked right
 * already, or the owner said what it should have been, which stays.
 * @param {number} marked  Already marked right. @param {number} corrected  With the owner's own level.
 */
export function rightNothing(marked, corrected) {
	const n = (count) => count.toLocaleString('en');
	if (!corrected) return marked === 1 ? 'This verdict is already marked right.' : `All ${n(marked)} verdicts are already marked right.`;
	if (!marked) return corrected === 1 ? 'You said what this verdict should have been. Your answer stays.' : `You said what all ${n(corrected)} verdicts should have been. Your answers stay.`;
	return `Nothing to mark: ${n(marked)} already marked right, and ${n(corrected)} where you said what the verdict should have been.`;
}
