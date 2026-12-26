/**
 * Words and small sums for the People lists: a camera's short name, the
 * identity chip and status pill of a detection, and the counts beside the
 * Face events filter chips. No framework and no markup.
 */

import { historyQuery } from './filters.js';

/** @typedef {import('../bulk/filters.js').Values} Values */

/** camera.front_duo_3_clear -> front_duo_3 @param {string} entity */
export const cameraName = (entity) => entity.replace(/^camera\./, '').replace(/_(clear|fluent|main|sub)$/, '');

/**
 * Which identity chip a detection gets. `faceless` is the page's own
 * "no usable face" test for the row.
 * @param {{ person_id?: string | null, person_name?: string | null, review_state?: string, outcome?: string }} d
 * @param {boolean} faceless
 * @returns {'recognised' | 'unknown' | 'noface'}
 */
export function whoOf(d, faceless) {
	if (d.person_name?.trim() || d.person_id || d.review_state === 'confirmed' || d.outcome === 'identified') return 'recognised';
	return faceless ? 'noface' : 'unknown';
}

/**
 * The status pill's tone: mint once a person confirmed it, amber while it
 * waits for a review, plain otherwise.
 * @param {{ review_state?: string }} d
 * @param {boolean} review  The row waits in Needs review.
 */
export function statusTone(d, review) {
	if (d.review_state === 'confirmed') return 'ok';
	return review && d.review_state !== 'rejected' ? 'warn' : '';
}

const STATES = ['auto', 'confirmed', 'rejected', 'pending'];
const OUTCOMES = ['identified', 'unknown', 'uncertain', 'no_face'];
/** The address parameters behind each group of Face events chips. */
const GROUPS = { state: ['state'], outcome: ['outcome'], camera: ['camera'], person: ['who', 'person'] };

/**
 * A chip's count is what it would show with the other groups as they are,
 * so each group is counted with its own filter left out. Groups that have
 * nothing set share one query.
 * @param {Values} values  Values read with the HISTORY schema.
 * @returns {Record<'state' | 'outcome' | 'camera' | 'person', string>}  Per group, the facets query as JSON.
 */
export function facetQueries(values) {
	const result = /** @type {any} */ ({});
	for (const [group, keys] of Object.entries(GROUPS)) {
		result[group] = JSON.stringify(historyQuery({ ...values, ...Object.fromEntries(keys.map((key) => [key, ''])) }));
	}
	return result;
}

/**
 * The facets replies as counts for FilterChips. A group whose reply is
 * missing gets no counts. A fixed option nothing matches counts 0.
 * @param {Partial<Record<'state' | 'outcome' | 'camera' | 'person', any>>} replies  One facets reply per group.
 * @returns {Record<string, Record<string, number>>}
 */
export function historyCounts(replies) {
	const fill = (/** @type {string[]} */ keys, /** @type {Record<string, number>} */ counts) =>
		Object.fromEntries(keys.map((key) => [key, counts?.[key] ?? 0]));
	/** @type {Record<string, Record<string, number>>} */
	const counts = {};
	if (replies.state) counts.state = fill(STATES, replies.state.review_states);
	if (replies.outcome) counts.outcome = fill(OUTCOMES, replies.outcome.outcomes);
	if (replies.camera) counts.camera = { ...replies.camera.cameras };
	if (replies.person) counts.person = { ...replies.person.people, named: replies.person.linked ?? 0, unnamed: replies.person.unlinked ?? 0 };
	return counts;
}

/**
 * Give every listed option a count, so one that matches nothing shows 0.
 * @param {Record<string, number> | undefined} counts
 * @param {readonly { value: string }[]} options
 */
export function zeroed(counts, options) {
	return counts ? { ...Object.fromEntries(options.map((option) => [option.value, 0])), ...counts } : undefined;
}

/**
 * What the "More" chip says is set: how many of the dates and the quality.
 * @param {Values} values
 */
export function moreSummary(values) {
	const set = (values.from || values.to ? 1 : 0) + (values.quality ? 1 : 0);
	return set ? String(set) : '';
}

/**
 * The days a list is narrowed to, for the chip that opens the date fields.
 * @param {{ from?: string, to?: string }} values
 */
export function daysSummary(values) {
	const day = (value) => new Date(value + 'T00:00').toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
	if (values.from && values.to) return values.from === values.to ? day(values.from) : `${day(values.from)} – ${day(values.to)}`;
	if (values.from) return `from ${day(values.from)}`;
	return values.to ? `to ${day(values.to)}` : '';
}

/**
 * The count beside each chip of a list that is filtered where it is shown:
 * what the chip would show with the other filters as they are.
 * @template T
 * @param {readonly T[]} rows
 * @param {Record<string, string>} values
 * @param {Record<string, readonly string[]>} options  Chip values by filter key.
 * @param {(row: T, values: Record<string, string>) => boolean} matches
 * @returns {Record<string, Record<string, number>>}
 */
export function localCounts(rows, values, options, matches) {
	/** @type {Record<string, Record<string, number>>} */
	const counts = {};
	for (const [key, list] of Object.entries(options)) {
		counts[key] = Object.fromEntries(list.map((option) => [option, rows.filter((row) => matches(row, { ...values, [key]: option })).length]));
	}
	return counts;
}

/** Access levels in the order a person reads them: the default, "not set", last. */
export const LEVELS = ['resident', 'guest', 'blocked', 'unknown'];

const LEVEL_WORDS = { resident: 'Resident', guest: 'Guest', blocked: 'Blocked', unknown: 'Not set' };
const LEVEL_TONES = { resident: 'ok', guest: 'warn', blocked: 'bad' };

/** An access level in words. `unknown` is the level of a profile nobody has given one. @param {string} level */
export const accessLabel = (level) => LEVEL_WORDS[level] ?? level;

/** The status pill's tone for an access level. @param {string} level */
export const accessTone = (level) => LEVEL_TONES[level] ?? '';

/** Where a reference photo came from. @param {string} source */
export function sourceLabel(source) {
	return (
		{
			upload: 'Approved upload',
			guided: 'Approved capture',
			detection_auto: 'Automatic',
			detection_confirmed: 'Approved event',
			agent_enroll: 'Camera enrollment',
			camera_event: 'Named camera event',
		}[source] ?? source
	);
}

/**
 * How long ago, in one short unit: "40s ago", "3h ago", "12d ago".
 * @param {string | null | undefined} iso
 * @param {number} [now]
 */
export function ago(iso, now = Date.now()) {
	const time = Date.parse(iso ?? '');
	if (!Number.isFinite(time)) return '';
	const s = Math.max(0, Math.floor((now - time) / 1000));
	if (s < 60) return `${s}s ago`;
	if (s < 3600) return `${Math.floor(s / 60)}m ago`;
	if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
	return `${Math.floor(s / 86400)}d ago`;
}
