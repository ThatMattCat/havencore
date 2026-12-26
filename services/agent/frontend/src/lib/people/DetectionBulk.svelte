<script>
	// A selectable list of face detections with its bulk actions: label,
	// ignore, undo a review and delete. The page owns the rows and the
	// selection and gives the cards (PickCard) as children. Every action goes
	// through the chunked routes; its progress and result are toasts, and
	// whatever is not done stays selected and says why on its card.
	import Undo2 from '@lucide/svelte/icons/undo-2';
	import Tag from '@lucide/svelte/icons/tag';
	import { EyeOff, Trash2 } from '$lib/icons';
	import { BULK_LIMITS, deleteDetections, previewReviews, submitReviews } from '$lib/api';
	import { reviewCommand, uuid, verifiedReceipt } from '$lib/faceReview';
	import * as selection from '$lib/bulk/selection.js';
	import { run } from '$lib/bulk/runner.js';
	import {
		MAX_REVIEW, STOPPED, confirmDeleteEvents, confirmUndo, deleteFacts, deletePlan, eventFailure, keyOf, plural,
		result, resultText, reviewFailure, rowOf, settle, split, undoFailure
	} from '$lib/people/actions.js';
	import { previews, review } from '$lib/people/review.js';
	import { report, withProgress } from '$lib/people/jobs.js';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import { fail } from '$lib/ui/toasts.svelte.js';
	import BulkFaceReview from './BulkFaceReview.svelte';
	import BulkResult from './BulkResult.svelte';
	import SelectList from './SelectList.svelte';

	let {
		rows, // rows that can be selected now, in the order shown
		open, // (row) => boolean: the row waits in Needs review
		picked, // the selection
		onpick, // (selection) => void
		noun = 'events',
		label,
		total = null, // rows the filters match, when the list is paged
		matching = null, // () => Promise<{ total, truncated, items }>: keys of every matching row
		busy = false,
		ondone, // () => void: something may have changed, so read the list again
		what,
		tools,
		children
	} = $props();

	const CHUNK = 10; // faces per preview or review request
	const NOT_SENT = '0';
	// What is known about each selected row, kept after the row leaves the page.
	const known = new Map();
	let dialog = $state.raw(null);
	let details = $state.raw(null);
	let working = $state(false);
	let job = $state('');
	let flaws = $state.raw({});

	const n = (value) => value.toLocaleString('en');
	const name = (row) => [row.camera?.replace(/^camera\./, ''),
		row.captured_at && new Date(row.captured_at).toLocaleString(), row.id.slice(0, 8)].filter(Boolean).join(' · ');
	const entry = (row) => ({ key: keyOf(row, open(row)), row, label: name(row) });

	const shown = $derived(new Map(rows.map((row) => [row.id, row])));
	const order = $derived(rows.map((row) => row.id));
	const entries = $derived([...picked.ids].map((id) => (shown.has(id) ? entry(shown.get(id)) : known.get(id))).filter(Boolean));
	const parts = $derived(split(entries.map((item) => item.key)));
	// A review that is closed can be taken back: an ignored face, a label.
	const reviewed = $derived(entries.filter((item) => !item.key.open && ['rejected', 'confirmed'].includes(item.row.review_state)));
	const remove = { label: 'Delete', icon: Trash2, danger: true, run: () => askDelete() };
	const actions = $derived(parts.review.length || !reviewed.length
		? [{ label: 'Label', icon: Tag, run: () => askReview('label') }, { label: 'Ignore', icon: EyeOff, run: () => askReview('dismiss') }, remove]
		: [{ label: 'Undo review', icon: Undo2, run: askUndo }, remove]);

	$effect(() => {
		for (const row of rows) if (picked.ids.has(row.id)) known.set(row.id, entry(row));
	});

	const find = (id) => entries.find((item) => item.key.id === id);
	const describe = (id) => (shown.has(id) ? name(shown.get(id)) : (known.get(id)?.label ?? id.slice(0, 8)));

	// The Delete key with nothing selected asks about the focused card alone.
	function askDelete(id = null) {
		if (job) return;
		const chosen = id ? [entry(shown.get(id))] : entries;
		const plan = deletePlan(chosen);
		if (!plan.items.length) {
			return fail(chosen.length === 1
				? 'This face has a name, so it cannot be deleted here. Named sightings expire on their own.'
				: `None of the ${n(chosen.length)} selected ${noun} can be deleted: named faces are never deleted here. They expire on their own.`);
		}
		dialog = { kind: 'delete', plan, words: confirmDeleteEvents(plan.items.length, 0, plan.grouped) };
	}

	function askReview(kind) {
		if (job) return;
		const faces = parts.review.slice(0, MAX_REVIEW).map((key) => find(key.id).row);
		if (!faces.length) {
			return fail(`None of the ${n(entries.length)} selected ${noun} waits for a review. Only a face in Needs review can be ${kind === 'label' ? 'labeled' : 'ignored'} here.`);
		}
		dialog = { kind, rows: faces, held: parts.review.length - faces.length };
	}

	function askUndo() {
		if (job) return;
		const faces = reviewed.slice(0, MAX_REVIEW);
		dialog = {
			kind: 'undo', ids: faces.map((item) => item.key.id), words: confirmUndo(faces.length),
			facts: [
				{ label: 'Ignored faces', value: n(faces.filter((item) => item.row.review_state === 'rejected').length) },
				{ label: 'Labeled or confirmed faces', value: n(faces.filter((item) => item.row.review_state === 'confirmed').length) },
				...(entries.length > reviewed.length ? [{ label: 'Skipped: no review to undo', value: n(entries.length - reviewed.length), warn: true }] : []),
				...(reviewed.length > faces.length ? [{ label: `Left selected: ${MAX_REVIEW} are handled at a time`, value: n(reviewed.length - faces.length), warn: true }] : [])
			]
		};
	}

	async function selectMatching() {
		working = true;
		try {
			const reply = await matching();
			for (const item of reply.items) {
				known.set(item.id, { key: { id: item.id, revision: item.revision, linked: item.linked, open: item.open }, row: rowOf(item), label: item.id.slice(0, 8) });
			}
			onpick(selection.matching(reply.items.map((item) => item.id), reply.total, reply.truncated));
		} catch {
			fail(`Could not select the matching ${noun}. Nothing changed. Try again.`);
		}
		working = false;
	}

	/**
	 * Run one job, then say what happened to everything in one toast. What is
	 * done leaves the selection; what is not stays selected and says why.
	 */
	async function work(kind, title, steps, items, start, words, text) {
		job = kind;
		flaws = {};
		let outcome;
		try {
			outcome = settle(settle(await withProgress(title, steps, start, items)), NOT_SENT);
		} catch {
			job = '';
			fail('Could not finish. Some items may have changed. Refresh and check before trying again.');
			ondone();
			return null;
		}
		const said = result(outcome, words);
		const done = outcome.results.filter((item) => item.ok).map((item) => item.id);
		flaws = Object.fromEntries(outcome.results.filter((item) => !item.ok).map((item) => [item.id, words.describe(item.status)]));
		for (const id of done) known.delete(id);
		onpick(selection.without(picked, done));
		job = '';
		report(resultText(said, text), {
			clean: said.clean,
			details: said.failed.length ? () => (details = said) : null,
			undo: text.undo && done.length ? () => undo(done) : null
		});
		ondone();
		return outcome;
	}

	function removeEvents() {
		const { plan } = dialog;
		dialog = null;
		return work('delete', `Deleting ${plural(plan.items.length, 'face event')}`, plan.items.length, plan.items.length, ({ progress, stopped }) => run(plan.items, {
			size: BULK_LIMITS.events,
			progress,
			send: async (chunk) => (stopped()
				? chunk.map(({ id }) => ({ id, ok: false, status: STOPPED }))
				: (await deleteDetections(chunk)).results.map(({ id, status }) => ({ id, status, ok: status === 'deleted' || status === 'missing' })))
		}), { done: 'Deleted', one: 'face event', describe: eventFailure, gone: 'missing' }, {
			not: 'not deleted',
			skipped: [{ count: plan.named, why: 'named faces are never deleted here' }]
		});
	}

	// After Stop no request is sent: each face left answers "not sent".
	const sender = (stopped) => (items) => (stopped()
		? { results: items.map(({ id }) => ({ id, status: 0 })) }
		: submitReviews(items));

	function applyReview({ faces, person, name: typed, goal }) {
		const { kind } = dialog;
		dialog = null;
		const labeling = kind === 'label';
		let target = goal;
		return work(kind, `${labeling ? 'Labeling' : 'Ignoring'} ${plural(faces.length, 'face')}`, faces.length, faces.length, async ({ progress, stopped }) => {
			const done = await review({
				previews: faces, action: kind, person, name: typed, size: CHUNK, progress,
				command: reviewCommand, verified: verifiedReceipt, send: sender(stopped)
			});
			target = done.person?.name ?? goal;
			return done;
		}, {
			done: labeling ? 'Labeled' : 'Ignored', one: 'face', describe: reviewFailure,
			get suffix() { return labeling ? ` as ${target}` : ''; }
		}, { not: labeling ? 'not labeled' : 'not ignored', undo: true });
	}

	/** Take back the last review of each face: a fresh preview, then its undo. */
	function undo(ids) {
		if (job) return fail('Another action is running. Try again when it is done.');
		const count = ids.length;
		return work('undo', `Undoing ${plural(count, 'review')}`, count * 2, count, async ({ progress, stopped }) => {
			const read = await previews(ids, {
				size: CHUNK, progress,
				check: (preview) => Number.isSafeInteger(preview.revision) && preview.actions?.includes('undo') && uuid(preview.undo?.request_id),
				send: (chunk) => (stopped() ? { results: chunk.map((id) => ({ id, status: 0 })) } : previewReviews(chunk))
			});
			const faces = read.results.filter((item) => item.ok).map((item) => item.detail);
			const done = faces.length
				? await review({
					previews: faces, action: 'undo', size: CHUNK, progress: (settled) => progress(count + settled),
					command: reviewCommand, verified: verifiedReceipt, send: sender(stopped)
				})
				: { results: [], unknown: [], skipped: [], stopped: false };
			// A preview that got no answer changed nothing: it was simply not sent on.
			return {
				results: [...read.results.filter((item) => !item.ok), ...done.results],
				unknown: done.unknown,
				skipped: [...read.unknown, ...read.skipped, ...done.skipped],
				stopped: read.stopped || done.stopped
			};
		}, { done: 'Undid the review of', one: 'face', describe: undoFailure }, { not: 'not undone' });
	}

	function undoChosen() {
		const { ids } = dialog;
		dialog = null;
		return undo(ids);
	}

	function clear() {
		known.clear();
		flaws = {};
	}
</script>

<SelectList
	ids={order} {picked} {onpick} {noun} {label} {actions} {flaws} {what} {tools}
	busy={busy || working || !!job || !!dialog}
	more={matching && total !== null && total > rows.length ? total : null}
	onmore={selectMatching} ondelete={askDelete} onclear={clear}
>
	{@render children?.()}
</SelectList>

{#if dialog?.kind === 'delete'}
	<ConfirmDialog
		icon={Trash2} title={dialog.words.title} text={dialog.words.lines} facts={deleteFacts(dialog.plan)}
		confirm={dialog.words.confirm} onconfirm={removeEvents} oncancel={() => (dialog = null)}
	/>
{:else if dialog?.kind === 'undo'}
	<ConfirmDialog
		icon={Undo2} danger={false} title={dialog.words.title} text={dialog.words.lines} facts={dialog.facts}
		confirm={dialog.words.confirm} onconfirm={undoChosen} oncancel={() => (dialog = null)}
	/>
{:else if dialog}
	<BulkFaceReview action={dialog.kind} rows={dialog.rows} held={dialog.held} {describe} onapply={applyReview} onclose={() => (dialog = null)} />
{/if}
{#if details}
	<BulkResult result={details} {describe} onclose={() => (details = null)} />
{/if}
