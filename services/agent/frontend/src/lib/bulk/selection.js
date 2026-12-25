/**
 * An explicit selection of row IDs. No framework and no markup: each
 * function takes a selection and returns a new one, so a rune, a store or
 * a test can hold it.
 *
 * `order` is always the IDs a person can select right now, in the order
 * they are shown. Rows that cannot be selected are left out of it.
 *
 * @typedef {object} Selection
 * @property {ReadonlySet<string>} ids  Every selected ID, shown or not.
 * @property {string | null} anchor     Where a shift-click range starts.
 * @property {{ total: number, truncated: boolean } | null} matching
 *   Set while the selection is exactly "all rows matching the filter".
 */

/** @returns {Selection} */
export function none() {
	return { ids: new Set(), anchor: null, matching: null };
}

/**
 * Select or deselect one row. It becomes the start of the next range.
 * @param {Selection} selection
 * @param {string} id
 * @returns {Selection}
 */
export function toggle(selection, id) {
	const ids = new Set(selection.ids);
	if (!ids.delete(id)) ids.add(id);
	return { ids, anchor: id, matching: null };
}

/**
 * Shift-click. Every row from the last clicked row to this one takes the
 * state this row is about to get. Without a usable start it is a plain toggle.
 * @param {Selection} selection
 * @param {string} id
 * @param {readonly string[]} order
 * @returns {Selection}
 */
export function range(selection, id, order) {
	const from = selection.anchor === null ? -1 : order.indexOf(selection.anchor);
	const to = order.indexOf(id);
	if (from < 0 || to < 0 || from === to) return toggle(selection, id);
	const select = !selection.ids.has(id);
	const ids = new Set(selection.ids);
	for (const key of order.slice(Math.min(from, to), Math.max(from, to) + 1)) {
		if (select) ids.add(key);
		else ids.delete(key);
	}
	return { ids, anchor: id, matching: null };
}

/**
 * Add every row that is shown. Rows selected earlier and now hidden stay.
 * @param {Selection} selection
 * @param {readonly string[]} order
 * @returns {Selection}
 */
export function all(selection, order) {
	return { ids: new Set([...selection.ids, ...order]), anchor: null, matching: null };
}

/**
 * The "select all" checkbox. With every shown row selected it clears the
 * shown rows and keeps the hidden ones. Otherwise it selects the shown rows.
 * @param {Selection} selection
 * @param {readonly string[]} order
 * @returns {Selection}
 */
export function toggleAll(selection, order) {
	return summary(selection, order).header === 'all' ? without(selection, order) : all(selection, order);
}

/**
 * Replace the selection with every row the current filter matches.
 * `truncated` says the server held some back, so `total` exceeds the IDs.
 * @param {readonly string[]} ids
 * @param {number} total
 * @param {boolean} truncated
 * @returns {Selection}
 */
export function matching(ids, total, truncated) {
	return { ids: new Set(ids), anchor: null, matching: { total, truncated } };
}

/**
 * Drop IDs, for example the rows an action just finished.
 * @param {Selection} selection
 * @param {Iterable<string>} ids
 * @returns {Selection}
 */
export function without(selection, ids) {
	const left = new Set(selection.ids);
	for (const id of ids) left.delete(id);
	return keep(selection, left);
}

/**
 * Keep only IDs that are also in `ids`, for example the rows that failed
 * or the rows that still exist after a reload.
 * @param {Selection} selection
 * @param {Iterable<string>} ids
 * @returns {Selection}
 */
export function only(selection, ids) {
	const wanted = new Set(ids);
	return keep(selection, new Set([...selection.ids].filter((id) => wanted.has(id))));
}

/** @param {Selection} selection @param {Set<string>} ids @returns {Selection} */
function keep(selection, ids) {
	if (ids.size === selection.ids.size) return selection;
	return {
		ids,
		anchor: selection.anchor !== null && ids.has(selection.anchor) ? selection.anchor : null,
		matching: null,
	};
}

/**
 * What a "select all" checkbox and a count line need to say.
 * @param {Selection} selection
 * @param {readonly string[]} order
 * @returns {{ count: number, shown: number, hidden: number, header: 'all' | 'some' | 'none' }}
 *   `shown` and `hidden` split the selected rows by whether they are in
 *   `order`. `header` is `all` when every shown row is selected.
 */
export function summary(selection, order) {
	const shown = order.filter((id) => selection.ids.has(id)).length;
	const count = selection.ids.size;
	return {
		count,
		shown,
		hidden: count - shown,
		header: order.length > 0 && shown === order.length ? 'all' : count > 0 ? 'some' : 'none',
	};
}
