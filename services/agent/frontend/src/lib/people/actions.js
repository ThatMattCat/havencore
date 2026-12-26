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
 * A detection row built from a key of the "all matching" list, for the
 * checks that compare a review preview with the row it was opened from.
 * Only an open key is a review candidate, and an open key has no profile.
 * @param {{ id: string, revision: number, open: boolean, outcome: string, review_state: string }} item
 */
export function rowOf(item) {
	return {
		id: item.id,
		revision: item.revision,
		outcome: item.outcome,
		review_state: item.review_state,
		person_id: null,
		person_name: null,
		// The stored review flag. The preview checks the photo itself again.
		review_eligible: item.open,
		snapshot_available: item.open,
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
 * @param {number} more   Faces that stand for more photos of the same visit.
 * @returns {Confirmation}
 */
export function confirmDeleteEvents(count, named = 0, more = 0) {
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
	if (more) {
		lines.push(
			`${plural(more, 'face stands', 'faces stand')} for several photos of one visit. ` +
				'Only the photo shown is deleted, so the visit stays in Needs review with its next photo.',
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

/** Why the last review of one face was not undone. @param {string} status */
export function undoFailure(status) {
	return (
		{
			404: 'No longer exists',
			409: 'Changed since it was listed',
			410: 'Photo is no longer available',
			unverified: 'Has no review to undo',
		}[status] ?? 'Could not be confirmed'
	);
}

/**
 * @param {number} count  Faces whose last review will be undone.
 * @returns {Confirmation}
 */
export function confirmUndo(count) {
	return {
		title: `Undo the review of ${plural(count, 'face')}?`,
		lines: [
			`${count === 1 ? 'This face goes' : `These ${count} faces go`} back to what ` +
				`${count === 1 ? 'it was' : 'they were'} before the last review: an ignored face returns to Needs review ` +
				'and a label is taken off.',
			'Profiles stay saved. No reference photos are added.',
		],
		confirm: `Undo ${plural(count, 'review')}`,
		destructive: false,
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

/**
 * What deleting the selected detections would do, for the confirmation's
 * list of facts. `row` may be a loaded row or one built with `rowOf`.
 * @param {readonly { key: Key, row: { outcome?: string, review_state?: string, appearances?: number } }[]} entries
 */
export function deletePlan(entries) {
	const go = entries.filter(({ key }) => !key.linked && key.revision !== null);
	return {
		items: go.map(({ key }) => ({ id: key.id, revision: /** @type {number} */ (key.revision) })),
		named: entries.filter(({ key }) => key.linked).length,
		waiting: go.filter(({ key }) => key.open).length,
		ignored: go.filter(({ row }) => row.review_state === 'rejected').length,
		noFace: go.filter(({ row }) => row.outcome === 'no_face').length,
		grouped: go.filter(({ row }) => (row.appearances ?? 0) > 1).length,
	};
}

/**
 * The facts of a delete confirmation: what is in the selection that the
 * owner might not expect, and what is skipped and why.
 * @param {ReturnType<typeof deletePlan>} plan
 * @returns {{ label: string, value: string, warn?: boolean }[]}
 */
export function deleteFacts(plan) {
	const n = (/** @type {number} */ value) => value.toLocaleString('en');
	return [
		{ label: 'Events and their snapshots', value: n(plan.items.length) },
		...(plan.noFace ? [{ label: 'Without a usable face', value: n(plan.noFace) }] : []),
		...(plan.ignored ? [{ label: 'Ignored faces', value: n(plan.ignored) }] : []),
		...(plan.waiting ? [{ label: 'Faces that still wait for a review', value: n(plan.waiting), warn: true }] : []),
		...(plan.grouped ? [{ label: 'Best photo of a visit with more photos', value: n(plan.grouped), warn: true }] : []),
		...(plan.named ? [{ label: 'Skipped: named faces, which are never deleted here', value: n(plan.named), warn: true }] : []),
	];
}

const lower = (/** @type {string} */ text) => text.charAt(0).toLowerCase() + text.slice(1);

/**
 * A result as one line for a toast: what was done, what failed and why,
 * what was skipped. "Deleted 29 of 30 face events. 1 not deleted: changed
 * after it was listed. 1 skipped: has a name. Everything that is not done
 * stays selected."
 * @param {ReturnType<typeof result>} outcome
 * @param {object} words
 * @param {string} words.not  As in "not deleted", "not labeled".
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
 * @param {readonly { id: string, source: string }[]} images  Every photo of the profile.
 * @param {readonly string[]} ids  The photos to delete.
 * @returns {{ ids: string[], total: number, left: number, automatic: number }}
 */
export function photoPlan(images, ids) {
	const wanted = new Set(ids);
	const go = images.filter((image) => wanted.has(image.id));
	return {
		ids: go.map((image) => image.id),
		total: images.length,
		left: images.length - go.length,
		automatic: go.filter((image) => image.source === 'detection_auto').length,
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
		...(plan.automatic ? [{ label: 'Of them learned automatically', value: n(plan.automatic) }] : []),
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
			'Face events stay in Face events and lose this name. This cannot be undone.',
		],
		confirm: 'Delete profile',
		destructive: true,
	};
}
