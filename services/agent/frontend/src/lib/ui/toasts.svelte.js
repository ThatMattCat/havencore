// One queue of toasts for the whole dashboard. Toasts.svelte, mounted once in
// the root layout, shows it. Rules are those of the design's section 4.5:
// at most three, a result leaves after 7 s (10 s when it offers Undo), a
// failure stays until dismissed, progress stays until its job ends.

const LIMIT = 3;
const LIFE = 7000;
const LIFE_UNDO = 10000;

/**
 * @typedef {object} Toast
 * @property {number} id
 * @property {string} message
 * @property {'ok' | 'bad' | 'busy'} kind
 * @property {(() => unknown) | null} undo      Offers "Undo"; also answers Ctrl Z.
 * @property {{ label: string, run: () => unknown } | null} action   One more button.
 * @property {(() => unknown) | null} stop      Offers "Stop" on a progress toast.
 * @property {number | null} done
 * @property {number | null} total
 * @property {number} life                      Milliseconds on screen. 0 stays.
 */

/** @type {Toast[]} */
export const toasts = $state([]);
const timers = new Map();
let next = 1;

/** Stop a toast's clock while it is hovered or focused. */
export function hold(id) {
	clearTimeout(timers.get(id));
	timers.delete(id);
}

/** Start its clock again. */
export function release(id) {
	const item = toasts.find((toast) => toast.id === id);
	if (!item?.life || timers.has(id)) return;
	timers.set(id, setTimeout(() => dismiss(id), item.life));
}

export function dismiss(id) {
	hold(id);
	const index = toasts.findIndex((toast) => toast.id === id);
	if (index >= 0) toasts.splice(index, 1);
}

/**
 * Show a toast. Returns a handle to change or remove it.
 * @param {string} message  A sentence in plain words, with the reason when something failed.
 * @param {Partial<Omit<Toast, 'id' | 'message' | 'life'>> & { stay?: boolean }} [options]
 */
export function show(message, options = {}) {
	const kind = options.kind ?? 'ok';
	const id = next++;
	toasts.push({
		id, message, kind,
		undo: options.undo ?? null, action: options.action ?? null, stop: options.stop ?? null,
		done: options.done ?? null, total: options.total ?? null,
		life: options.stay || kind !== 'ok' ? 0 : options.undo ? LIFE_UNDO : LIFE
	});
	// Older ones leave first.
	while (toasts.length > LIMIT) dismiss(toasts[0].id);
	release(id);
	return {
		id,
		/** Change the message or the progress of a toast that is still shown. */
		update(patch) {
			const item = toasts.find((toast) => toast.id === id);
			if (item) Object.assign(item, patch);
		},
		dismiss: () => dismiss(id),
		/** Replace a progress toast with the result of its job. */
		finish(result, resultOptions = {}) {
			dismiss(id);
			return show(result, resultOptions);
		}
	};
}

/** A failure: stays until dismissed. Say what failed and why. */
export const fail = (message, options = {}) => show(message, { ...options, kind: 'bad' });

/** Progress of a job: stays until finish() or dismiss(). Jobs of six items or fewer need none. */
export const busy = (message, options = {}) => show(message, { ...options, kind: 'busy' });

/** Run the newest Undo on offer. True when there was one. */
export async function undoLast() {
	const item = toasts.findLast((toast) => toast.undo);
	if (!item) return false;
	const { undo } = item;
	dismiss(item.id);
	await undo();
	return true;
}
