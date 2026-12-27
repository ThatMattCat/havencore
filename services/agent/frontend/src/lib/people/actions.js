/**
 * What a bulk action on a People list may touch, and the words for its
 * confirmation and result. No framework and no markup, so the wording is
 * tested once and any component can show it.
 */

import { failures, tally } from '../bulk/runner.js';

/** @typedef {import('../bulk/runner.js').Outcome} Outcome */

/**
 * "1 photo" or "3 photos".
 * @param {number} count
 * @param {string} one
 * @param {string} [many]
 */
export function plural(count, one, many = `${one}s`) {
	return `${count} ${count === 1 ? one : many}`;
}

/**
 * The words of one confirmation dialog. `title` states exactly how many
 * items and what kind. `confirm` labels the button that goes ahead.
 * @typedef {{ title: string, lines: string[], confirm: string, destructive: boolean }} Confirmation
 */

/**
 * @param {number} count
 * @param {string} person  The profile the photos belong to.
 * @returns {Confirmation}
 */
export function confirmDeletePhotos(count, person) {
	return {
		title: `Delete ${plural(count, 'reference photo')} of ${person}?`,
		lines: [
			`This removes ${count === 1 ? 'this photo' : `these ${count} photos`} and ` +
				`${count === 1 ? 'its embedding' : 'their embeddings'} from the index.`,
			'This cannot be undone.',
		],
		confirm: `Delete ${plural(count, 'photo')}`,
		destructive: true,
	};
}

/**
 * @param {number} count
 * @param {string} level
 * @returns {Confirmation}
 */
export function confirmAccess(count, level) {
	return {
		title: `Set ${plural(count, 'person', 'people')} to ${level}?`,
		lines: [
			`This changes the access level of ${count === 1 ? 'this profile' : `these ${count} profiles`} to ${level}. ` +
				'Notes and photos stay as they are.',
		],
		confirm: `Set ${plural(count, 'profile')} to ${level}`,
		destructive: false,
	};
}

/** Why a delete of one reference photo did not happen. @param {string} status */
export function photoFailure(status) {
	return { protected: 'Is the primary photo', unconfirmed: 'Could not be confirmed' }[status] ?? 'Not deleted';
}

/** Why one profile kept its access level. @param {string} status */
export function accessFailure(status) {
	return { missing: 'No longer exists', unconfirmed: 'Could not be confirmed' }[status] ?? 'Not changed';
}

/**
 * The words of a result, after a run that may have stopped early.
 * @param {Outcome} outcome
 * @param {object} words
 * @param {string} words.done       Past participle: "Deleted", "Set".
 * @param {string} words.one        The item's noun: "reference photo".
 * @param {string} [words.many]
 * @param {(status: string) => string} words.describe
 * @param {string} [words.suffix]   Text after the count, such as " to Guest".
 * @param {string} [words.gone]     The status of an item that was already gone, such as "missing".
 *   It needs nothing more, so it is not a failure, but it is not counted as done by this action.
 * @returns {{ headline: string, failed: { reason: string, ids: string[] }[], notes: string[], clean: boolean }}
 *   `clean` is true when nothing is left to do and nothing stays selected.
 */
export function result(outcome, { done, one, many, describe, suffix = '', gone }) {
	const counts = tally(outcome);
	const noun = (/** @type {number} */ count) => plural(count, one, many);
	const absent = gone ? outcome.results.filter((item) => item.ok && item.status === gone).length : 0;
	const did = counts.ok - absent;
	const notes = [];
	if (absent) notes.push(`${noun(absent)} ${absent === 1 ? 'was' : 'were'} already gone.`);
	if (counts.unknown) {
		notes.push(
			`The reply for ${noun(counts.unknown)} was lost or could not be verified. ` +
				`${counts.unknown === 1 ? 'It' : 'They'} may have changed. Refresh and check before trying again.`,
		);
	}
	if (counts.skipped) notes.push(`${noun(counts.skipped)} ${counts.skipped === 1 ? 'was' : 'were'} not sent.`);
	const clean = counts.ok === counts.total;
	if (!clean) notes.push('Everything that is not done stays selected.');
	return {
		headline:
			clean && !absent ? `${done} ${noun(did)}${suffix}.` : `${done} ${did} of ${noun(counts.total)}${suffix}.`,
		failed: failures(outcome, describe),
		notes,
		clean,
	};
}

/** The status an item gets when a job was stopped before the item was sent. */
export const STOPPED = 'stopped';

/**
 * Move the items a stopped job never sent from the answers to `skipped`,
 * so a result says they were not sent and not that they failed.
 * @param {Outcome} outcome
 * @param {string} [mark]  The status those items carry.
 * @returns {Outcome}
 */
export function settle(outcome, mark = STOPPED) {
	const held = new Set(outcome.results.filter((item) => !item.ok && item.status === mark).map((item) => item.id));
	if (!held.size) return outcome;
	return {
		...outcome,
		results: outcome.results.filter((item) => !held.has(item.id)),
		skipped: [...held, ...outcome.skipped],
		stopped: true,
	};
}

const lower = (/** @type {string} */ text) => text.charAt(0).toLowerCase() + text.slice(1);

/**
 * A result as one line for a toast: what was done, what failed and why,
 * what was skipped. "Set 2 of 3 profiles to Guest. 1 not changed: no longer
 * exists. 1 skipped: already Guest. Everything that is not done stays
 * selected."
 * @param {ReturnType<typeof result>} outcome
 * @param {object} words
 * @param {string} words.not  As in "not deleted", "not changed".
 * @param {{ count: number, why: string }[]} [words.skipped]  Items the action left out before it ran.
 */
export function resultText(outcome, { not, skipped = [] }) {
	const parts = [outcome.headline];
	for (const group of outcome.failed) parts.push(`${group.ids.length.toLocaleString('en')} ${not}: ${lower(group.reason)}.`);
	for (const { count, why } of skipped) if (count) parts.push(`${count.toLocaleString('en')} skipped: ${why}.`);
	parts.push(...outcome.notes);
	return parts.join(' ');
}

/**
 * What setting one access level on the selected profiles would do: which
 * of them change, from what, and which have the level already.
 * @param {readonly { id: string, access_level: string }[]} people  The selected profiles.
 * @param {string} level  The level to set, or '' while none is chosen.
 * @returns {{ change: string[], same: string[], from: [string, number][] }}
 *   `from` counts the profiles that change by the level they have now, in first-seen order.
 */
export function accessPlan(people, level) {
	/** @type {Map<string, number>} */
	const from = new Map();
	const moving = people.filter((person) => person.access_level !== level);
	for (const person of moving) from.set(person.access_level, (from.get(person.access_level) ?? 0) + 1);
	return {
		change: moving.map((person) => person.id),
		same: people.filter((person) => person.access_level === level).map((person) => person.id),
		from: [...from],
	};
}

/**
 * The facts of the access level confirmation: how many profiles go from
 * which level to which, and how many have it already. Before a level is
 * chosen, what the selection holds now.
 * @param {ReturnType<typeof accessPlan>} plan
 * @param {string} level  '' while none is chosen.
 * @param {(level: string) => string} words  A level as a person reads it.
 * @returns {{ label: string, value: string, warn?: boolean }[]}
 */
export function accessFacts(plan, level, words) {
	const n = (/** @type {number} */ value) => value.toLocaleString('en');
	if (!level) return plan.from.map(([now, count]) => ({ label: `${words(now)} now`, value: n(count) }));
	return [
		...plan.from.map(([now, count]) => ({ label: `${words(now)} to ${words(level)}`, value: n(count) })),
		...(plan.same.length ? [{ label: `Already ${words(level)}, left as they are`, value: n(plan.same.length) }] : []),
	];
}

/**
 * What deleting the selected reference photos leaves of a gallery.
 * @param {readonly { id: string }[]} images  Every photo of the profile.
 * @param {readonly string[]} ids  The photos to delete.
 * @returns {{ ids: string[], total: number, left: number }}
 */
export function photoPlan(images, ids) {
	const wanted = new Set(ids);
	const go = images.filter((image) => wanted.has(image.id));
	return {
		ids: go.map((image) => image.id),
		total: images.length,
		left: images.length - go.length,
	};
}

/**
 * The facts of a delete of reference photos: how many of how many, and
 * what recognition of the person rests on afterwards.
 * @param {ReturnType<typeof photoPlan>} plan
 * @param {string} person
 * @returns {{ label: string, value: string, warn?: boolean }[]}
 */
export function photoFacts(plan, person) {
	const n = (/** @type {number} */ value) => value.toLocaleString('en');
	return [
		{ label: 'Reference photos deleted', value: `${n(plan.ids.length)} of ${n(plan.total)}` },
		plan.left
			? { label: `Recognition of ${person} then rests on`, value: plural(plan.left, 'photo') }
			: { label: `No reference photo remains: ${person} will not be recognised`, value: '0 photos', warn: true },
	];
}

/**
 * @param {string} person
 * @returns {Confirmation}
 */
export function confirmDeleteProfile(person) {
	return {
		title: `Delete the profile of ${person}?`,
		lines: [
			'This permanently removes the profile, its reference photos and their entries in the face index. ' +
				`The cameras will no longer recognise ${person}.`,
			'This cannot be undone.',
		],
		confirm: 'Delete profile',
		destructive: true,
	};
}
