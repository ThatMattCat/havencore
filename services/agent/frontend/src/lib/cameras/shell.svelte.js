// What the Cameras pages share besides the worker's state: how the Events
// view is laid out right now, and which events are known to be linked.

/**
 * `wide`: list and event side by side. `solo`: one pane, and an event is open
 * in it. `theatre`: the wide player, with the list put away to give the open
 * event the width. `full`: the player has the screen, the browser's full
 * screen or expanded over the page.
 */
export const shell = $state({ wide: false, solo: false, theatre: false, full: false });

/**
 * Events linked into one visit, by event id: { previous, next }. List rows
 * do not carry their links yet, so the page learns them from every report
 * it opens. A row that has `linked` from the worker does not need this.
 * @type {Record<string, { previous?: string, next?: string }>}
 */
export const links = $state({});

/** Note the links of an opened event's report. */
export function learn(detail) {
	const tie = (id, side, other) => {
		if (links[id]?.[side] !== other) links[id] = { ...links[id], [side]: other };
	};
	for (const subject of detail?.analysis?.subjects ?? []) {
		const before = subject.continues_from?.event;
		const after = subject.continues_in?.event;
		if (before) {
			tie(detail.id, 'previous', before);
			tie(before, 'next', detail.id);
		}
		if (after) {
			tie(detail.id, 'next', after);
			tie(after, 'previous', detail.id);
		}
	}
}

/**
 * Where a row stands in its visit, for the bracket at its left edge: 's'
 * the newest (the top row), 'e' the oldest, 'm' between, '' when not linked.
 */
export function linkOf(event) {
	const link = event.linked ?? links[event.id];
	if (!link?.previous && !link?.next) return '';
	return link.previous && link.next ? 'm' : link.previous ? 's' : 'e';
}
