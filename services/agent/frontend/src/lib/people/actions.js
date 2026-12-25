/**
 * What a bulk action on a People list may touch, and the words for its
 * confirmation and result. No framework and no markup, so the wording is
 * tested once and any component can show it.
 */

import { failures, tally } from '../bulk/runner.js';

/** @typedef {import('../bulk/runner.js').Outcome} Outcome */

/**
 * A detection as an action sees it. A loaded row and a key from the
 * "all matching" list both reduce to this.
 * @typedef {object} Key
 * @property {string} id
 * @property {number | null} revision  null when the server sent no row version.
 * @property {boolean} linked          The detection has a profile.
 * @property {boolean} open            The detection waits in Needs review.
 */

/** Faces a person can check as crops before one label or dismissal. */
export const MAX_REVIEW = 100;

/**
 * @param {{ id: string, revision?: number | null, person_id?: string | null }} row
 * @param {boolean} open  The caller's own needs-review test for this row.
 * @returns {Key}
 */
export function keyOf(row, open) {
	return {
		id: row.id,
		revision: Number.isSafeInteger(row.revision) ? /** @type {number} */ (row.revision) : null,
		linked: row.person_id != null,
		open,
	};
}

/**
 * Split selected detections by what each action may do with them.
 *
 * Delete takes rows without a profile, as the scoped cleanup does. A named
 * sighting has no delete today and is kept. Label and Ignore take open
 * reviews only. A row that already has a name keeps its single review.
 *
 * @param {readonly Key[]} keys
 * @returns {{ remove: Key[], review: Key[], named: number, closed: number }}
 *   `named` rows are kept by Delete. `closed` rows are skipped by Label and Ignore.
 */
export function split(keys) {
	const remove = keys.filter((key) => !key.linked && key.revision !== null);
	const review = keys.filter((key) => key.open);
	return {
		remove,
		review,
		named: keys.filter((key) => key.linked).length,
		closed: keys.length - review.length,
	};
}

/**
 * "1 face" or "3 faces".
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
 * @param {number} count  Events that will be deleted.
 * @param {number} named  Selected events that have a name and are kept.
 * @returns {Confirmation}
 */
export function confirmDeleteEvents(count, named = 0) {
	const lines = [
		`This permanently removes ${count === 1 ? 'this event' : `these ${count} events`} and ` +
			`${count === 1 ? 'its snapshot' : 'their snapshots'}. A snapshot that another event still uses stays.`,
		'This cannot be undone.',
	];
	if (named) {
		lines.push(
			`${plural(named, 'selected event has', 'selected events have')} a name and will be kept. ` +
				'Named sightings expire on their own.',
		);
	}
	return {
		title: `Delete ${plural(count, 'face event')}?`,
		lines,
		confirm: `Delete ${plural(count, 'event')}`,
		destructive: true,
	};
}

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
				`${count === 1 ? 'its embedding' : 'their embeddings'} from the index. ` +
				'Automatic photos that were learned from them are removed too.',
			'This cannot be undone.',
		],
		confirm: `Delete ${plural(count, 'photo')}`,
		destructive: true,
	};
}

/**
 * @param {number} count
 * @param {number} more  Faces that stand for more photos of the same visit.
 * @returns {Confirmation}
 */
export function confirmIgnore(count, more = 0) {
	const lines = [
		`${count === 1 ? 'This face leaves' : `These ${count} faces leave`} Needs review and ` +
			`${count === 1 ? 'stays' : 'stay'} in Face events as ignored. No reference photos are added.`,
		'You can undo each one in Face events.',
	];
	if (more) lines.push(groupNote(more));
	return { title: `Ignore ${plural(count, 'face')}?`, lines, confirm: `Ignore ${plural(count, 'face')}`, destructive: false };
}

/**
 * @param {number} count
 * @param {string} name     The profile's name.
 * @param {boolean} create  The profile does not exist yet.
 * @param {number} more     Faces that stand for more photos of the same visit.
 * @returns {Confirmation}
 */
export function confirmLabel(count, name, create, more = 0) {
	const lines = [
		create
			? `This creates the profile ${name} and labels ${count === 1 ? 'this face' : `these ${count} faces`} with it.`
			: `This labels ${count === 1 ? 'this face' : `these ${count} faces`} as ${name}.`,
		'No reference photos are added. You can undo each label in Face events.',
	];
	if (more) lines.push(groupNote(more));
	return {
		title: `Label ${plural(count, 'face')} as ${name}?`,
		lines,
		confirm: `Label ${plural(count, 'face')}`,
		destructive: false,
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

/** @param {number} more */
function groupNote(more) {
	return (
		`${plural(more, 'face stands', 'faces stand')} for several photos of one visit. ` +
		'Only the photo shown changes. Use Related appearances for the others.'
	);
}

/** Why a delete of one detection did not happen. @param {string} status */
export function eventFailure(status) {
	return (
		{
			changed: 'Changed after it was listed',
			linked: 'Has a name, so it was kept',
			unconfirmed: 'Could not be confirmed',
		}[status] ?? 'Not deleted'
	);
}

/** Why a delete of one reference photo did not happen. @param {string} status */
export function photoFailure(status) {
	return (
		{
			protected: 'Is the primary photo, or an automatic primary depends on it',
			unconfirmed: 'Could not be confirmed',
		}[status] ?? 'Not deleted'
	);
}

/** Why one profile kept its access level. @param {string} status */
export function accessFailure(status) {
	return { missing: 'No longer exists', unconfirmed: 'Could not be confirmed' }[status] ?? 'Not changed';
}

/** Why one face was not previewed or reviewed. @param {string} status */
export function reviewFailure(status) {
	return (
		{
			404: 'No longer exists',
			409: 'Changed or already reviewed',
			410: 'Photo is no longer available',
			unverified: 'Photo could not be verified',
		}[status] ?? 'Could not be confirmed'
	);
}

/**
 * The words of a result, after a run that may have stopped early.
 * @param {Outcome} outcome
 * @param {object} words
 * @param {string} words.done       Past participle: "Deleted", "Ignored", "Labeled".
 * @param {string} words.one        The item's noun: "face event".
 * @param {string} [words.many]
 * @param {(status: string) => string} words.describe
 * @param {string} [words.suffix]   Text after the count, such as " as Robin".
 * @returns {{ headline: string, failed: { reason: string, ids: string[] }[], notes: string[], clean: boolean }}
 *   `clean` is true when every item is done and nothing stays selected.
 */
export function result(outcome, { done, one, many, describe, suffix = '' }) {
	const counts = tally(outcome);
	const noun = (/** @type {number} */ count) => plural(count, one, many);
	const notes = [];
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
		headline: clean ? `${done} ${noun(counts.ok)}${suffix}.` : `${done} ${counts.ok} of ${noun(counts.total)}${suffix}.`,
		failed: failures(outcome, describe),
		notes,
		clean,
	};
}
