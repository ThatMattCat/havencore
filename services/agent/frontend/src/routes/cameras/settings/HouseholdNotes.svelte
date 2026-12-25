<script>
	// What is normal in this household, in the owner's words. Every verdict
	// takes these notes into account. What is typed here is only this page's
	// until "Save notes": refreshes of the worker's state never touch it.
	import { onMount } from 'svelte';
	import { NotebookPen, Scale } from '$lib/icons';
	import { get, send } from '$lib/cameras/api.js';
	import { refresh, worker } from '$lib/cameras/worker.svelte.js';
	import { fail, show } from '$lib/ui/toasts.svelte.js';

	let notes = $state(null);
	let failed = $state(false);
	let busy = $state(false);

	const judging = $derived(worker.health?.verdict?.job);

	async function load() {
		failed = false;
		try {
			notes = await get('notes');
		} catch {
			failed = true;
		}
	}

	async function save() {
		busy = true;
		try {
			notes = await send('notes', { revision: notes.revision, global: notes.global, cameras: notes.cameras }, 'PUT');
			show('Saved. Events are judged with the new notes when they are judged again.');
		} catch (error) {
			fail(`Could not save: ${error.message}`);
		}
		busy = false;
	}

	// Judge every stored event whose facts or notes changed. Runs in the worker.
	async function judgeAll() {
		try {
			await send('verdict');
			show('Judging stored events in the background.');
			refresh();
		} catch (error) {
			fail(`Could not start: ${error.message}`);
		}
	}

	onMount(load);
</script>

<section class="panel" aria-labelledby="notes-heading">
	<div class="panel-head">
		<h2 id="notes-heading"><NotebookPen aria-hidden="true" />Household notes</h2>
		<span class="grow"></span>
		{#if notes}<span class="tag">Revision {notes.revision}</span>{/if}
	</div>
	{#if notes}
		<p class="meta">
			What is normal here, in your own words. The verdict on an event takes these notes into account. Leave them empty if you have nothing to add.
			{#if !notes.enabled}<span class="warn">Verdicts are turned off.</span>{/if}
		</p>
		<label>For every camera
			<textarea class="field" rows="3" maxlength={notes.max} bind:value={notes.global} disabled={busy}></textarea>
		</label>
		{#each notes.camera_ids as id (id)}
			<label>Only for {worker.nameOf(id)}
				<textarea class="field" rows="2" maxlength={notes.max} value={notes.cameras[id] ?? ''} oninput={(e) => (notes.cameras[id] = e.currentTarget.value)} disabled={busy}></textarea>
			</label>
		{/each}
		<div class="row">
			<button class="btn primary" disabled={busy} onclick={save}>Save notes</button>
			<button class="btn" disabled={busy || judging?.running} onclick={judgeAll}><Scale aria-hidden="true" />Judge stored events again</button>
			{#if judging?.running}<span class="meta" role="status">Judging {judging.done} of {judging.total}…</span>
			{:else if judging?.finished_at}<span class="meta">Last run: {judging.done} of {judging.total} in {judging.seconds} s{judging.stopped ? `. ${judging.stopped}` : ''}</span>{/if}
		</div>
	{:else if failed}
		<p class="meta"><span class="warn">Could not load the notes.</span> <button class="btn sm" onclick={load}>Try again</button></p>
	{:else}
		<p class="meta" role="status">Loading…</p>
	{/if}
</section>

<style>
	label { display: grid; gap: 5px; margin-top: 12px; font-size: 13px; color: var(--secondary); }
	.row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-top: 14px; }
</style>
