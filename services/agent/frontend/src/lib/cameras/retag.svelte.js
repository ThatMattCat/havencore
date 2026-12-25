// Applying a camera's saved shapes to its stored events: one job of the
// worker, followed from wherever the owner goes. Its progress is a toast, its
// end one sentence. The worker has no way to stop the job, so the toast
// offers none.
import { get, send } from './api.js';
import { busy, fail, show } from '$lib/ui/toasts.svelte.js';

const EVERY = 500;
const plural = (n, word) => `${n.toLocaleString('en')} ${word}${n === 1 ? '' : 's'}`;

/** The camera whose stored events are being tagged now, or ''. */
export const retag = $state({ camera: '' });

/** The job's end in words: `{ text, bad }`. */
export function resultOf(job) {
	const failed = (job.failed ?? 0) + (job.missing ?? 0);
	const parts = [`${job.tagged ?? 0} changed`, `${job.unchanged ?? 0} already right`];
	if (job.skipped) parts.push(`${job.skipped} without an analysis`);
	if (job.busy) parts.push(`${job.busy} busy (they are tagged when their analysis finishes)`);
	if (job.unavailable) parts.push(`${job.unavailable} on the share could not be reached: apply again when the share is back`);
	if (failed) parts.push(`${failed} failed`);
	return {
		text: `The zones were applied to ${plural(job.total ?? 0, 'stored event')}${job.seconds === undefined ? '' : ` in ${job.seconds} s`}: ${parts.join(', ')}.`,
		bad: !!(job.unavailable || failed)
	};
}

const progress = (job) => `Applying the zones: ${(job.done ?? 0).toLocaleString('en')} of ${(job.total ?? 0).toLocaleString('en')} stored events…`;

/**
 * Start the job for one camera and follow it to its end. Resolves when it
 * has ended or was lost; never throws.
 * @param {string} camera @param {string} name  The camera's name, for the words.
 */
export async function applyToStored(camera, name) {
	if (retag.camera) return;
	retag.camera = camera;
	let toast = null;
	let job = null;
	try {
		job = await send(`cameras/${camera}/retag`);
		while (job.running) {
			const patch = { message: progress(job), done: job.done ?? 0, total: job.total || null };
			if (toast) toast.update(patch);
			else toast = busy(patch.message, patch);
			await new Promise((done) => setTimeout(done, EVERY));
			job = await get('retag');
		}
		const result = resultOf(job);
		toast?.dismiss();
		if (result.bad) fail(result.text);
		else show(result.text);
	} catch (error) {
		toast?.dismiss();
		fail(job
			? `Lost sight of applying the zones on ${name}: ${error.message}. It may still be running.`
			: `The zones were not applied to ${name}'s stored events: ${error.message}.`);
	} finally {
		retag.camera = '';
	}
}
