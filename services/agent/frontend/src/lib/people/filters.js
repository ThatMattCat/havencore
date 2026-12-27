/**
 * The filters of each People list, as schemas for `$lib/bulk/filters.js`.
 * A gallery and the directory are short lists that are filtered where
 * they are shown. No framework and no markup.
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

/** One person's gallery. @type {readonly Field[]} */
export const GALLERY = [
	{
		key: 'source',
		kind: 'choice',
		values: ['upload', 'guided', 'detection_confirmed', 'agent_enroll', 'camera_event'],
	},
	{ key: 'quality', kind: 'choice', values: Object.keys(QUALITY) },
];

/** The people directory. @type {readonly Field[]} */
export const DIRECTORY = [
	{ key: 'q', kind: 'text', max: 200 },
	{ key: 'access', kind: 'choice', values: ['unknown', 'resident', 'guest', 'blocked'] },
	// With or without reference photos. A profile without any is never recognised.
	{ key: 'photos', kind: 'choice', values: ['some', 'none'] },
];

/** @param {number | null | undefined} score @param {string} step */
export function inQuality(score, step) {
	const range = QUALITY[step];
	if (!range) return true;
	if (typeof score !== 'number') return false;
	return (range.min === undefined || score >= range.min) && (range.below === undefined || score < range.below);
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
