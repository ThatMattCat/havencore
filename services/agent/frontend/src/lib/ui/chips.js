/**
 * Filter chips: several groups, each with the options chosen in it. Within
 * a group the choices are "or", between groups "and". No framework and no
 * markup, so a page, a store or a test can use it.
 *
 * @typedef {Record<string, readonly string[]>} Chosen   Group id to chosen option values.
 * @typedef {{ id: string, options: readonly { value: string }[], open?: boolean }} Group
 *   `open` groups take any value from the address (people, cameras: their
 *   options arrive later than the address is read).
 * @typedef {(item: any, group: string, option: string) => boolean} Test
 *   Does this item fall under this option of this group?
 */

/** Choose or drop one option. @param {Chosen} chosen @returns {Chosen} */
export function toggle(chosen, group, option) {
	const now = chosen[group] ?? [];
	const next = now.includes(option) ? now.filter((value) => value !== option) : [...now, option];
	const { [group]: _, ...rest } = chosen;
	return next.length ? { ...rest, [group]: next } : rest;
}

/** Is any filter set? @param {Chosen} chosen */
export const any = (chosen) => Object.values(chosen).some((values) => values.length > 0);

/**
 * Does an item pass every group, leaving out the group `except`?
 * @param {any} item @param {Chosen} chosen @param {Test} test @param {string} [except]
 */
export function passes(item, chosen, test, except) {
	for (const [group, values] of Object.entries(chosen)) {
		if (group === except || !values.length) continue;
		if (!values.some((option) => test(item, group, option))) return false;
	}
	return true;
}

/**
 * The count beside each chip: how many items it would show with the other
 * groups as they are.
 * @param {readonly any[]} items @param {readonly Group[]} groups @param {Chosen} chosen @param {Test} test
 * @returns {Record<string, Record<string, number>>}
 */
export function counts(items, groups, chosen, test) {
	const result = {};
	for (const group of groups) {
		const pool = items.filter((item) => passes(item, chosen, test, group.id));
		result[group.id] = Object.fromEntries(
			group.options.map((option) => [option.value, pool.filter((item) => test(item, group.id, option.value)).length])
		);
	}
	return result;
}

/**
 * Read the chosen options from a query string: one parameter per group,
 * values separated by commas. Unknown values are dropped, so an old or
 * edited link still opens a working list.
 * @param {readonly Group[]} groups @param {URLSearchParams} params @returns {Chosen}
 */
export function read(groups, params) {
	const chosen = {};
	for (const group of groups) {
		const allowed = new Set(group.options.map((option) => option.value));
		const values = [...new Set((params.get(group.id) ?? '').split(',').map((value) => value.trim()).filter(Boolean))]
			.filter((value) => group.open || allowed.has(value));
		if (values.length) chosen[group.id] = values;
	}
	return chosen;
}

/**
 * Write them back. A group with nothing chosen leaves the address.
 * @param {readonly Group[]} groups @param {Chosen} chosen @param {URLSearchParams} [params]
 */
export function write(groups, chosen, params = new URLSearchParams()) {
	for (const group of groups) {
		const values = chosen[group.id] ?? [];
		if (values.length) params.set(group.id, values.join(','));
		else params.delete(group.id);
	}
	return params;
}

/**
 * Whether FilterChips has kept the last counts under this name (its
 * `remember`). A browser that has never shown the page has none, and a
 * count's place is then one digit wide until the count is there.
 * @param {string} name
 */
export function remembers(name) {
	try {
		return localStorage.getItem('havencore.chips.' + name) !== null;
	} catch {
		return true;
	}
}
