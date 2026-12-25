// The Events view's state in the address: the open event and the filters.
// /cameras?event=<id>&cam=<camera>&level=<verdict>&quiet=1
// No framework, so tests can use it.
import { isEmpty, levelOf } from './format.js';

export const LEVEL_VALUES = ['concern', 'notable', 'none', 'unknown'];

/**
 * @typedef {object} Filters
 * @property {string} cam     A camera's id, or '' for all.
 * @property {string} level   One of LEVEL_VALUES, or '' for any verdict.
 * @property {boolean} quiet  Show events with nothing moving too.
 */

/** @param {URLSearchParams} params @returns {Filters} */
export function readFilters(params) {
	const level = params.get('level') ?? '';
	return {
		cam: (params.get('cam') ?? '').slice(0, 100),
		level: LEVEL_VALUES.includes(level) ? level : '',
		quiet: params.get('quiet') === '1'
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
	set('cam', now.cam);
	set('level', now.level);
	set('quiet', now.quiet ? '1' : '');
	return next.pathname + next.search;
}

/**
 * The rows the list shows for these filters, and what the filter line says.
 * The open event stays in the list when "nothing moving" would hide it.
 * @param {readonly any[]} events @param {Filters} filters @param {string} [open]
 */
export function listed(events, filters, open = '') {
	const matching = events.filter(
		(e) => (!filters.cam || e.camera === filters.cam) && (!filters.level || (levelOf(e.verdict) || 'unknown') === filters.level)
	);
	const empty = matching.filter(isEmpty).length;
	const shown = filters.quiet ? matching : matching.filter((e) => !isEmpty(e) || e.id === open);
	return { matching, empty, shown };
}
