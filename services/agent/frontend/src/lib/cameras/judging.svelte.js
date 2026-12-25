// "Judge stored events again" runs in the worker for a minute or more. Its
// progress is one toast that stays while the owner moves about the Cameras
// views, and ends in the result.
import { busy } from '$lib/ui/toasts.svelte.js';

let toast = null;
let started = ''; // the followed job's start, to tell it from an older answer

const words = (job) => (job.total ? `Judging stored events again: ${job.done ?? 0} of ${job.total}` : 'Judging stored events again');

/** The job's result in a sentence, and whether it is a failure. */
export function resultOf(job) {
	if (job?.stopped) return { bad: true, text: `Judging stopped after ${job.done ?? 0} of ${job.total ?? 0} events. ${job.stopped}` };
	if (job?.finished_at) return { bad: false, text: `Judged ${job.done} of ${job.total} stored events in ${job.seconds} s.` };
	return { bad: false, text: 'Judging stored events has ended.' };
}

/** The last run in a few words, for the notes panel: "85 of 85 in 48 s". */
export function lastRun(job) {
	if (!job || job.running || !(job.finished_at || job.stopped)) return null;
	return job.stopped ? { bad: true, text: `Last run stopped at ${job.done ?? 0} of ${job.total ?? 0}. ${job.stopped}` }
		: { bad: false, text: `Last run: ${job.done} of ${job.total} in ${job.seconds} s` };
}

/**
 * Take the worker's `verdict.job`, each time it is read and from the answer
 * to the request that starts one.
 */
export function followJob(job) {
	if (job?.running) {
		const patch = { message: words(job), done: job.done ?? 0, total: job.total || null };
		if (toast && started === job.started_at) toast.update(patch);
		else {
			toast?.dismiss();
			toast = busy(patch.message, patch);
			started = job.started_at;
		}
	} else if (toast && job && (!job.started_at || job.started_at >= started)) {
		// An answer about an older job, read before this one started, is not its end.
		const result = resultOf(job);
		toast.finish(result.text, result.bad ? { kind: 'bad' } : {});
		toast = null;
	}
}
