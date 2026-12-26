// The Events view's state in the address: the open event, the filters and
// the search.
// /cameras?event=<id>&level=notable,concern&has=person&who=unknown&tag=at_door&cam=front&look=1&corrected=1&q=parcel&fold=0
// No framework, so tests can use it.
import { read, write } from '../ui/chips.js';
import { GROUPS } from './list.js';

export { listed } from './list.js';

/**
 * @typedef {object} Filters
 * @property {Record<string, string[]>} chosen  The pressed chips, by group: level, has, who, tag, cam.
 * @property {boolean} look   Only what is worth a look.
 * @property {boolean} corrected  Only the events the owner corrected.
 * @property {string} q       The search.
 * @property {boolean} fold   Fold runs of quiet events. On unless the address says `fold=0`.
 */

const MAX_VALUES = 20;

/** @param {URLSearchParams} params @returns {Filters} */
export function readFilters(params) {
	const chosen = read(GROUPS, params);
	// Cameras and people are not known when the address is read, so their
	// values are taken as they come, within reason.
	for (const [group, values] of Object.entries(chosen)) {
		chosen[group] = values.filter((value) => value.length <= 100).slice(0, MAX_VALUES);
		if (!chosen[group].length) delete chosen[group];
	}
	return {
		chosen,
		look: params.get('look') === '1',
		corrected: params.get('corrected') === '1',
		q: (params.get('q') ?? '').slice(0, 100),
		fold: params.get('fold') !== '0'
	};
}

/** The open event's id, or '' when none is. Ids are letters, digits, _ and -. */
export function readEvent(params) {
	const id = params.get('event') ?? '';
	return /^[A-Za-z0-9_-]{1,120}$/.test(id) ? id : '';
}

/**
 * The address for these filters and this open event, keeping the page's
 * other parameters. A filter at its default leaves the address.
 * @param {URL} url @param {Partial<Filters> & { event?: string }} change
 */
export function href(url, change) {
	const next = new URL(url);
	const now = { ...readFilters(url.searchParams), event: readEvent(url.searchParams), ...change };
	const set = (key, value) => (value ? next.searchParams.set(key, value) : next.searchParams.delete(key));
	set('event', now.event);
	write(GROUPS, now.chosen, next.searchParams);
	set('look', now.look ? '1' : '');
	set('corrected', now.corrected ? '1' : '');
	set('q', now.q.trim() ? now.q : '');
	set('fold', now.fold ? '' : '0');
	next.searchParams.delete('quiet'); // the list before folding had this
	return next.pathname + next.search;
}

/** The address with every filter and the search removed. The open event and the folding stay. */
export const cleared = (url) => href(url, { chosen: {}, look: false, corrected: false, q: '' });
