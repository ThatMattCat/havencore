/**
 * Words and small sums for the People lists: the counts beside the filter
 * chips, an access level and the source of a reference photo. No framework
 * and no markup.
 */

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
			detection_confirmed: 'Approved event',
			agent_enroll: 'Camera enrollment',
			camera_event: 'Named camera event',
		}[source] ?? source
	);
}
