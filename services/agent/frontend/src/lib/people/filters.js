/**
 * The filters of each People list, as schemas for `$lib/bulk/filters.js`.
 * Face events are filtered by the server. The review queue, a gallery and
 * the directory are short lists that are filtered where they are shown.
 * No framework and no markup.
 */

/** @typedef {import('../bulk/filters.js').Field} Field */
/** @typedef {import('../bulk/filters.js').Values} Values */

/**
 * Quality steps as half-open ranges, so each face is in exactly one of
 * `low` and `usable`. 0.40 is the service's default floor for a usable
 * face and 0.65 its default floor for learning from one.
 * @type {Record<string, { min?: number, below?: number }>}
 */
export const QUALITY = {
	low: { below: 0.4 },
	usable: { min: 0.4 },
	good: { min: 0.65 },
};

const quality = { key: 'quality', kind: 'choice', values: Object.keys(QUALITY) };
const from = { key: 'from', kind: 'date' };
const to = { key: 'to', kind: 'date' };

/** Face events. `limit` is the page size and never narrows the list. @type {readonly Field[]} */
export const HISTORY = [
	{ key: 'camera', kind: 'text', max: 255 },
	{ key: 'who', kind: 'choice', values: ['named', 'unnamed'] },
	{ key: 'person', kind: 'id' },
	{ key: 'outcome', kind: 'choice', values: ['identified', 'unknown', 'no_face', 'uncertain'] },
	{ key: 'state', kind: 'choice', values: ['auto', 'confirmed', 'rejected', 'pending'] },
	quality,
	from,
	to,
	{ key: 'limit', kind: 'choice', values: ['20', '50', '100', '200'], fallback: '50' },
];

/** Needs review. @type {readonly Field[]} */
export const QUEUE = [{ key: 'camera', kind: 'text', max: 255 }, quality, from, to];

/** One person's gallery. @type {readonly Field[]} */
export const GALLERY = [
	{
		key: 'source',
		kind: 'choice',
		values: ['upload', 'guided', 'detection_auto', 'detection_confirmed', 'agent_enroll', 'camera_event'],
	},
	quality,
];

/** The people directory. @type {readonly Field[]} */
export const DIRECTORY = [
	{ key: 'q', kind: 'text', max: 200 },
	{ key: 'access', kind: 'choice', values: ['unknown', 'resident', 'guest', 'blocked'] },
	// With or without reference photos. A profile without any is never recognised.
	{ key: 'photos', kind: 'choice', values: ['some', 'none'] },
];

/**
 * The first instant of a local calendar day, or of the day after it.
 * @param {string} day  YYYY-MM-DD
 * @param {number} [offset]  Days to add.
 * @returns {Date}
 */
export function dayStart(day, offset = 0) {
	const [year, month, date] = day.split('-').map(Number);
	return new Date(year, month - 1, date + offset);
}

/**
 * The instants a from/to pair covers: from the start of the earlier day up
 * to, but not including, the start of the day after the later one. Days
 * entered in the wrong order are swapped.
 * @param {string} first
 * @param {string} last
 * @returns {{ after: Date | null, before: Date | null }}
 */
export function dayRange(first, last) {
	const [start, end] = first && last && first > last ? [last, first] : [first, last];
	return { after: start ? dayStart(start) : null, before: end ? dayStart(end, 1) : null };
}

/** @param {number | null | undefined} score @param {string} step */
export function inQuality(score, step) {
	const range = QUALITY[step];
	if (!range) return true;
	if (typeof score !== 'number') return false;
	return (range.min === undefined || score >= range.min) && (range.below === undefined || score < range.below);
}

/** @param {string | null | undefined} iso @param {string} first @param {string} last */
export function inDays(iso, first, last) {
	const { after, before } = dayRange(first, last);
	if (!after && !before) return true;
	const time = Date.parse(iso ?? '');
	if (!Number.isFinite(time)) return false;
	return (!after || time >= after.getTime()) && (!before || time < before.getTime());
}

/**
 * Face event filters as the query the face service understands. A chosen
 * person already implies a name, so `who` is left out then.
 * @param {Values} values  Values read with the HISTORY schema.
 * @returns {Record<string, string | number | boolean>}
 */
export function historyQuery(values) {
	/** @type {Record<string, string | number | boolean>} */
	const query = {};
	if (values.camera) query.camera = values.camera;
	if (values.person) query.person_id = values.person;
	else if (values.who) query.linked = values.who === 'named';
	if (values.outcome) query.outcome = values.outcome;
	if (values.state) query.review_state = values.state;
	const range = QUALITY[values.quality];
	if (range?.min !== undefined) query.min_quality = range.min;
	if (range?.below !== undefined) query.below_quality = range.below;
	const { after, before } = dayRange(values.from, values.to);
	if (after) query.captured_after = after.toISOString();
	if (before) query.captured_before = before.toISOString();
	return query;
}

/** @param {Values} values @returns {number} */
export function pageSize(values) {
	return Number(values.limit) || 50;
}

/**
 * @param {{ camera: string, quality_score?: number | null, captured_at?: string | null }} row
 * @param {Values} values  Values read with the QUEUE schema.
 */
export function matchesQueue(row, values) {
	return (
		(!values.camera || row.camera === values.camera) &&
		inQuality(row.quality_score, values.quality) &&
		inDays(row.captured_at, values.from, values.to)
	);
}

/**
 * @param {{ source: string, quality_score?: number | null }} image
 * @param {Values} values  Values read with the GALLERY schema.
 */
export function matchesGallery(image, values) {
	return (!values.source || image.source === values.source) && inQuality(image.quality_score, values.quality);
}

/**
 * @param {{ name: string, access_level: string, image_count?: number }} person
 * @param {Values} values  Values read with the DIRECTORY schema.
 */
export function matchesPerson(person, values) {
	return (
		(!values.access || person.access_level === values.access) &&
		(!values.photos || (person.image_count ?? 0) > 0 === (values.photos === 'some')) &&
		(!values.q || person.name.toLocaleLowerCase().includes(values.q.toLocaleLowerCase()))
	);
}
