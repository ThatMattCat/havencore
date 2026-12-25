/**
 * Label, ignore or undo several face reviews through the bulk routes. No
 * framework, no markup and no network code: the caller passes in how to
 * send a chunk, how to build one review command and how to check a
 * preview or a receipt, which are the single review's own functions.
 *
 * Every face still gets its own preview, its own command bound to that
 * preview, and its own receipt.
 */

import { run } from '../bulk/runner.js';

/** @typedef {import('../bulk/runner.js').Outcome} Outcome */
/** @typedef {import('../bulk/runner.js').Result} Result */
/** @typedef {{ id: string, [key: string]: any }} Preview */
/** @typedef {{ id: string, name: string }} Profile */

/**
 * Fetch the single review preview of each face, a chunk per request.
 * A face is `ok` when the server sent a preview and `check` accepts it.
 * @param {readonly string[]} ids
 * @param {object} options
 * @param {(ids: string[]) => Promise<{ results: { id: string, status: number, preview?: Preview }[] }>} options.send
 * @param {(preview: Preview) => boolean} options.check
 * @param {number} options.size
 * @param {(done: number, total: number) => void} [options.progress]
 * @returns {Promise<Outcome>}  Each ok result carries its preview as `detail`.
 */
export function previews(ids, { send, check, size, progress }) {
	return run(ids, {
		size,
		progress,
		key: (id) => id,
		send: async (chunk) => {
			const reply = await send(chunk);
			return reply.results.map((item) => {
				const ok = item.status === 200 && !!item.preview && item.preview.id === item.id && check(item.preview);
				// A preview that fails the check came back as 200. Say why it is unusable.
				const status = item.status === 200 && !ok ? 'unverified' : String(item.status);
				return { id: item.id, ok, status, detail: ok ? item.preview : undefined };
			});
		},
	});
}

/**
 * Apply one action to several previewed faces.
 *
 * A new profile is created by the first label the server accepts, sent on
 * its own. The other faces are then labeled with that profile's ID. A
 * label that fails therefore never leaves an empty profile behind, and a
 * name that is already taken fails without creating anything.
 *
 * A receipt that does not pass `verified` makes its chunk unknown and
 * stops the run, like a lost reply.
 *
 * @param {object} job
 * @param {readonly Preview[]} job.previews
 * @param {'label' | 'dismiss' | 'undo'} job.action
 * @param {Profile | null} [job.person]  The existing profile of a label.
 * @param {string} [job.name]            The new profile's name, for a label without `person`.
 * @param {(preview: Preview, action: string, person?: Profile, name?: string) => any} job.command
 * @param {(preview: Preview, command: any, target: string | null, receipt: any) => boolean} job.verified
 * @param {(items: { id: string, command: any }[]) => Promise<{ results: { id: string, status: number, receipt?: any }[] }>} job.send
 * @param {number} job.size
 * @param {(done: number, total: number) => void} [job.progress]
 * @returns {Promise<Outcome & { person: Profile | null }>}
 *   `person` is the profile the labels went to. Each ok result carries its receipt as `detail`.
 */
export async function review({ previews: faces, action, person = null, name, command, verified, send, size, progress }) {
	const total = faces.length;
	const labeling = action === 'label';
	/** @type {Outcome} */
	const outcome = { results: [], unknown: [], skipped: [], stopped: false };
	const settled = () => outcome.results.length + outcome.unknown.length;
	let profile = labeling ? person : null;

	/** @param {Preview[]} chunk @returns {Promise<Result[]>} */
	async function post(chunk) {
		const items = chunk.map((face) => ({
			id: face.id,
			command: command(face, action, profile ?? undefined, labeling && !profile ? name : undefined),
		}));
		const reply = await send(items);
		if (reply.results.length !== items.length) throw new Error('Incomplete reply');
		return reply.results.map((item, index) => {
			if (item.id !== items[index].id) throw new Error('Reordered reply');
			if (item.status !== 200) return { id: item.id, ok: false, status: String(item.status) };
			const target = labeling ? (profile?.name ?? name?.trim() ?? null) : null;
			if (!verified(chunk[index], items[index].command, target, item.receipt)) throw new Error('Unverified receipt');
			return { id: item.id, ok: true, status: '200', detail: item.receipt };
		});
	}

	/** @param {Outcome} part */
	function add(part) {
		outcome.results.push(...part.results);
		outcome.unknown.push(...part.unknown);
		outcome.skipped.push(...part.skipped);
		outcome.stopped ||= part.stopped;
	}

	progress?.(0, total);
	const queue = [...faces];
	while (labeling && !profile && queue.length && !outcome.stopped) {
		const part = await run([/** @type {Preview} */ (queue.shift())], { size: 1, send: post });
		add(part);
		const created = part.results[0];
		if (created?.ok) {
			const receipt = /** @type {any} */ (created.detail);
			profile = { id: receipt.person_id, name: receipt.person_name };
		}
		progress?.(settled(), total);
	}
	if (outcome.stopped) {
		outcome.skipped.push(...queue.map((face) => face.id));
	} else if (queue.length) {
		const base = settled();
		add(await run(queue, { size, send: post, progress: (done) => progress?.(base + done, total) }));
	}
	return { ...outcome, person: profile };
}
