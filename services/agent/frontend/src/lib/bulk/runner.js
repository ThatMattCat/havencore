/**
 * Send a selection to the server a chunk at a time and keep an answer for
 * every item. No framework and no markup.
 *
 * A chunk whose reply is lost, refused whole or incomplete is unknown: the
 * server may have applied it. The run stops there. Later chunks are never
 * sent and nothing is retried, so a second attempt is always a person's
 * decision made after looking at the list again.
 *
 * @typedef {object} Result
 * @property {string} id
 * @property {boolean} ok       The item is now in the state that was asked for.
 * @property {string} status    The server's word for what happened to it.
 * @property {unknown} [detail] Anything else the caller wants to keep, such as a receipt.
 *
 * @typedef {object} Outcome
 * @property {Result[]} results  Items that got an answer, in the order they were sent.
 * @property {string[]} unknown  Items of the chunk that stopped the run.
 * @property {string[]} skipped  Items that were never sent.
 * @property {boolean} stopped   Whether the run ended before the last chunk.
 */

/**
 * @template T
 * @param {readonly T[]} items
 * @param {object} options
 * @param {number} options.size                            Items per request.
 * @param {(chunk: T[]) => Promise<Result[]>} options.send  One request. Throws when the reply cannot be trusted.
 * @param {(item: T) => string} [options.key]              The item's ID. `item.id` when omitted.
 * @param {(done: number, total: number) => void} [options.progress]
 *   Called before the first request and after every chunk with the items settled so far.
 * @returns {Promise<Outcome>}
 */
export async function run(items, { size, send, key = (item) => /** @type {any} */ (item).id, progress }) {
	if (!Number.isInteger(size) || size < 1) throw new RangeError('Chunk size must be a positive whole number');
	/** @type {Outcome} */
	const outcome = { results: [], unknown: [], skipped: [], stopped: false };
	progress?.(0, items.length);
	for (let start = 0; start < items.length; start += size) {
		const chunk = items.slice(start, start + size);
		const ids = chunk.map(key);
		if (outcome.stopped) {
			outcome.skipped.push(...ids);
			continue;
		}
		try {
			const answers = new Map((await send(chunk)).map((result) => [result.id, result]));
			if (answers.size !== ids.length || !ids.every((id) => answers.has(id))) throw new Error('Incomplete reply');
			outcome.results.push(...ids.map((id) => /** @type {Result} */ (answers.get(id))));
		} catch {
			outcome.unknown.push(...ids);
			outcome.stopped = true;
		}
		progress?.(Math.min(start + size, items.length), items.length);
	}
	return outcome;
}

/**
 * Counts for a result line.
 * @param {Outcome} outcome
 * @returns {{ total: number, ok: number, failed: number, unknown: number, skipped: number }}
 */
export function tally(outcome) {
	const ok = outcome.results.filter((result) => result.ok).length;
	return {
		total: outcome.results.length + outcome.unknown.length + outcome.skipped.length,
		ok,
		failed: outcome.results.length - ok,
		unknown: outcome.unknown.length,
		skipped: outcome.skipped.length,
	};
}

/**
 * The items to leave selected: everything that is not known to be done.
 * @param {Outcome} outcome
 * @returns {string[]}
 */
export function unfinished(outcome) {
	return [
		...outcome.results.filter((result) => !result.ok).map((result) => result.id),
		...outcome.unknown,
		...outcome.skipped,
	];
}

/**
 * Failed items grouped by the reason a person will read, in first-seen order.
 * @param {Outcome} outcome
 * @param {(status: string) => string} describe
 * @returns {{ reason: string, ids: string[] }[]}
 */
export function failures(outcome, describe) {
	/** @type {Map<string, string[]>} */
	const groups = new Map();
	for (const result of outcome.results) {
		if (result.ok) continue;
		const reason = describe(result.status);
		groups.set(reason, [...(groups.get(reason) ?? []), result.id]);
	}
	return [...groups].map(([reason, ids]) => ({ reason, ids }));
}
