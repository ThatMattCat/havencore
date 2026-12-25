// The words of the shared badges and chips. No framework, so tests can read them.

export const LEVEL_WORDS = { concern: 'Concern', notable: 'Notable', none: 'No concern', unknown: 'No verdict' };

/**
 * An identity chip's text.
 * @param {'recognised' | 'carried' | 'unknown' | 'noface' | 'unchecked'} who
 * @param {string} [name]
 * @param {boolean} [bare]  Only the state, beside a heading that has the name.
 */
export function whoWords(who, name = '', bare = false) {
	switch (who) {
		case 'recognised': return bare || !name ? 'Recognised' : name;
		case 'carried': return bare || !name ? 'Carried over' : `${name}, carried over`;
		case 'unknown': return 'Unknown';
		case 'noface': return 'No usable face';
		default: return 'Not checked';
	}
}
