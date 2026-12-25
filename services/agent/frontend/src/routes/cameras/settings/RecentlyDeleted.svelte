<script>
	// Recently deleted: the events a delete moved aside, each with the time
	// it is removed for good. One can be brought back or removed now; so can
	// all of them, as a job in the worker.
	import { RotateCcw, Trash2 } from '$lib/icons';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import { fail, show } from '$lib/ui/toasts.svelte.js';
	import { sizeWords } from '$lib/cameras/bulk.js';
	import { dayOfId, keptFor, trash } from '$lib/cameras/jobs.js';
	import { clockOfIso } from '$lib/cameras/live.js';
	import { many, sentenceOf, timeOf } from '$lib/cameras/list.js';
	import { BUSY, begin, see, work } from '$lib/cameras/work.svelte.js';
	import { refresh, worker } from '$lib/cameras/worker.svelte.js';

	const SHOWN = 50; // rows shown at first, and added by "Show more"

	const bin = $derived(worker.health?.trash);
	const count = $derived(bin?.events ?? 0);
	// The worker rounds to a thousandth of a GiB: a megabyte.
	const bytes = $derived(((bin?.local_gb ?? 0) + (bin?.share_gb ?? 0)) * 2 ** 30);
	const kept = $derived(keptFor(bin?.hours));
	const away = $derived(!!worker.health?.archive?.enabled && !worker.health.archive.available);
	// With the share away, what is on it can be neither brought back nor removed.
	const stuck = $derived(away ? bin?.share_events ?? 0 : 0);
	// Anything that moves in Recently deleted moves one of these.
	const mark = $derived(bin ? [bin.events, bin.local_events, bin.share_events, bin.local_gb, bin.share_gb, bin.next_purge_at].join(' ') : '');

	let open = $state(false);
	/** @type {any[] | null} */
	let rows = $state.raw(null);
	let limit = $state(SHOWN);
	let issue = $state('');
	let working = $state(''); // the event that is being restored or removed
	/** @type {{ kind: 'one' | 'all', row?: any } | null} */
	let asking = $state.raw(null);
	let turn = 0;

	// One thing at a time: also while a job runs that was started from the Events list.
	const busy = $derived(!!working || work.active > 0 || work.starting > 0);

	async function read() {
		const mine = ++turn;
		try {
			const found = await trash.list();
			if (mine !== turn) return;
			rows = found.rows ?? [];
			issue = '';
		} catch (error) {
			if (mine !== turn) return;
			issue = `Recently deleted could not be read: ${error.message}`;
		}
	}
	// Read when it is opened, and again whenever the worker says something moved in it.
	$effect(() => {
		if (open && mark) read();
	});
	$effect(() => {
		if (!count) {
			open = false;
			limit = SHOWN;
		}
	});

	const size = (value) => (value >= 1e6 ? sizeWords(value) : 'under 1 MB');
	const upper = (text) => text.charAt(0).toUpperCase() + text.slice(1);
	const cannot = (row) => (row.stored === 'share' && away ? 'It is on the share, which is unavailable.' : '');
	const nameOf = (row) => `the ${timeOf(row.id)} ${worker.nameOf(row.camera)} event of ${dayOfId(row.id)}`;

	const after = () => Promise.all([refresh(), read()]);

	async function restore(row) {
		if (busy) return;
		working = row.id;
		try {
			await trash.restore(row.id);
			show(`${upper(nameOf(row))} is back in the list.`);
		} catch (error) {
			fail(`${upper(nameOf(row))} was not restored: ${error.message}`);
		} finally {
			await after();
			working = '';
		}
	}

	async function purge() {
		const { kind, row } = asking;
		asking = null;
		if (busy) return fail(BUSY);
		if (kind === 'all') return all('purge');
		working = row.id;
		try {
			await trash.purge(row.id);
			show(`${upper(nameOf(row))} was removed for good.`);
		} catch (error) {
			fail(`${upper(nameOf(row))} was not removed: ${error.message}`);
		} finally {
			await after();
			working = '';
		}
	}

	/** Everything in Recently deleted, as one job in the worker with its progress. */
	async function all(action) {
		if (busy) return;
		const job = await begin(action, { all: true });
		if (job) await see(job);
		await read();
	}
</script>

{#if bin}
	<li class="rowline" id="recently-deleted">
		<span class="sym" class:off={!count}><Trash2 aria-hidden="true" /></span>
		<span class="what"><strong>Recently deleted</strong>
			{#if bin.hours > 0}
				<small>
					{#if count}
						{many(count, 'event')}, {size(bytes)}. {count === 1 ? 'It still counts' : 'They still count'} toward the storage above until {count === 1 ? 'it is' : 'they are'} removed{bin.next_purge_at ? `; the next goes ${clockOfIso(bin.next_purge_at)}` : ''}.
					{:else}
						Nothing is waiting here.
					{/if}
					A deleted event is kept for {kept}, then removed for good.
				</small>
				{#if stuck}<small class="warn">{stuck === count ? (count === 1 ? 'It is' : 'They are') : `${stuck.toLocaleString('en')} of them ${stuck === 1 ? 'is' : 'are'}`} on the share, which is unavailable: {stuck === 1 ? 'it' : 'they'} can be brought back or removed when the share returns.</small>{/if}
			{:else}
				<small>Off: a deleted event is removed at once and cannot be brought back. The worker's CAMERA_TRASH_HOURS is 0.</small>
			{/if}
		</span>
		{#if count}
			<span class="end">
				<button class="btn sm" aria-expanded={open} onclick={() => (open = !open)}>{open ? 'Hide' : `Show ${many(count, 'event')}`}</button>
			</span>
		{/if}
		{#if open && count}
			<div class="under">
				{#if issue}<p class="meta warn" role="alert">{issue}</p>{/if}
				{#if rows?.length}
					<p class="all">
						<button class="btn sm" disabled={busy || stuck === count} onclick={() => all('restore')}><RotateCcw aria-hidden="true" />Restore all</button>
						<button class="btn sm danger" disabled={busy || stuck === count} onclick={() => (asking = { kind: 'all' })}>Delete all now</button>
					</p>
					<ul class="deleted" aria-label="Recently deleted events">
						{#each rows.slice(0, limit) as row (row.id)}
							<li aria-busy={working === row.id}>
								<span class="what"><strong>{dayOfId(row.id)}, {timeOf(row.id)} · {worker.nameOf(row.camera)}</strong>
									<small>{sentenceOf(row) || 'No verdict.'}</small>
									<small>Deleted {clockOfIso(row.deleted_at)}. Removed for good {clockOfIso(row.purge_at)}.{row.bytes >= 1e6 ? ` ${upper(sizeWords(row.bytes))}.` : ''}</small>
									{#if cannot(row)}<small class="warn">{cannot(row)}</small>{/if}
								</span>
								<span class="end">
									<button class="btn sm" disabled={busy || !!cannot(row)} aria-label={`Restore ${nameOf(row)}`} onclick={() => restore(row)}><RotateCcw aria-hidden="true" />Restore</button>
									<button class="btn sm danger" disabled={busy || !!cannot(row)} aria-label={`Delete ${nameOf(row)} now`} onclick={() => (asking = { kind: 'one', row })}>Delete now</button>
								</span>
							</li>
						{/each}
					</ul>
					{#if rows.length > limit}
						<p class="more">
							<button class="btn sm" onclick={() => (limit += SHOWN)}>Show {Math.min(SHOWN, rows.length - limit).toLocaleString('en')} more</button>
							<span class="meta">{limit.toLocaleString('en')} of {rows.length.toLocaleString('en')} shown, the last deleted first. Restore all and Delete all now act on every one.</span>
						</p>
					{/if}
				{:else if rows && !issue}
					<p class="meta">Nothing is waiting here.</p>
				{:else if !issue}
					<p class="meta" role="status">Reading the deleted events…</p>
				{/if}
			</div>
		{/if}
	</li>
{/if}

{#if asking}
	{@const several = asking.kind === 'all'}
	{@const going = count - stuck}
	<ConfirmDialog
		icon={Trash2}
		title={several ? `Remove ${many(going, 'deleted event')} for good?` : `Remove ${nameOf(asking.row)} for good?`}
		text={[
			`${several && going !== 1 ? 'Their video, pictures and reports are' : 'Its video, pictures and report are'} removed from storage now.`,
			'This is permanent. It cannot be undone.'
		]}
		facts={several
			? [
				{ label: 'Video and pictures', value: size(stuck ? (bin.local_gb ?? 0) * 2 ** 30 : bytes) },
				...(stuck ? [{ label: 'Skipped: on the share, which is unavailable', value: stuck.toLocaleString('en'), warn: true }] : [])
			]
			: [{ label: 'Video and pictures', value: size(asking.row.bytes ?? 0) }]}
		confirm={several ? `Remove ${many(going, 'event')} for good` : 'Remove for good'}
		onconfirm={purge} oncancel={() => (asking = null)}
	/>
{/if}

<style>
	.sym.off { opacity: .55; }
	.all { display: flex; flex-wrap: wrap; gap: 8px; margin: 2px 0 8px; }
	.deleted { list-style: none; display: grid; }
	.deleted li { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; padding-block: 9px; border-top: 1px solid var(--edge); min-width: 0; }
	.deleted .what { flex: 1 1 260px; min-width: 0; display: grid; gap: 2px; font-size: 13.5px; }
	.deleted .what small { font-size: 12.5px; line-height: 1.45; color: var(--muted); }
	.deleted .end { margin-left: auto; display: flex; flex-wrap: wrap; gap: 8px; }
	.more { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; padding-top: 10px; border-top: 1px solid var(--edge); }
	.what > small.warn, .deleted .what small.warn, .warn { color: #ffcf8a; }
	@media (max-width: 720px) { .deleted .end { margin-left: 0; } }
</style>
