// A bulk job on a People page, as the shared toasts show it: progress with
// Stop while it runs (more than six items), then one sentence that says what
// happened to everything. A job runs in the page, so closing the tab stops
// it where it is; what was done stays done.
import { busy, fail, show } from '$lib/ui/toasts.svelte.js';

/** A job this small shows no progress, only its result. */
export const SMALL_JOB = 6;

/**
 * Run `work` under a progress toast.
 * @template T
 * @param {string} title  "Deleting 25 reference photos"
 * @param {number} total  Steps the progress counts.
 * @param {(job: { progress: (done: number, total?: number) => void, stopped: () => boolean }) => Promise<T>} work
 *   `stopped()` turns true once Stop was pressed: send nothing further.
 * @param {number} [items]  Items in the job, when that is not the number of steps.
 * @returns {Promise<T>}
 */
export async function withProgress(title, total, work, items = total) {
	let stopping = false;
	let toast = null;
	if (items > SMALL_JOB) {
		toast = busy(title, {
			done: 0, total,
			stop: () => {
				stopping = true;
				toast.update({ message: `${title}: stopping after the request that is under way`, stop: null });
			}
		});
	}
	try {
		return await work({ progress: (done) => toast?.update({ done }), stopped: () => stopping });
	} finally {
		toast?.dismiss();
	}
}

/**
 * Show a job's result. A result with something left undone stays until it is
 * dismissed, and can offer the list of what failed.
 * @param {string} text
 * @param {object} [options]
 * @param {boolean} [options.clean]          Nothing failed and nothing is left to do.
 * @param {(() => unknown) | null} [options.details]  Opens the list of failed items.
 * @param {(() => unknown) | null} [options.undo]     Takes the job back; also answers Ctrl Z.
 */
export function report(text, { clean = true, details = null, undo = null } = {}) {
	const options = { undo, action: details ? { label: 'Show details', run: details } : null };
	return clean ? show(text, options) : fail(text, options);
}
