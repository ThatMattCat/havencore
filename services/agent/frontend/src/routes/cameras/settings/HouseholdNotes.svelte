<script>
	// What is normal in this household, in the owner's words. Every verdict
	// takes these notes into account. What is typed here is the page's until
	// "Save notes": no refresh of the worker's state touches it.
	import { onMount } from 'svelte';
	import { NotebookPen, Scale } from '$lib/icons';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import { send } from '$lib/cameras/api.js';
	import { followJob, lastRun } from '$lib/cameras/judging.svelte.js';
	import { notes } from '$lib/cameras/notes.svelte.js';
	import { expectedCameras, refresh, worker } from '$lib/cameras/worker.svelte.js';
	import { fail, show } from '$lib/ui/toasts.svelte.js';

	let starting = $state(false);

	const from = $derived(notes.from);
	const saving = $derived(notes.phase === 'saving');
	const judging = $derived(worker.health?.verdict?.job);
	const last = $derived(lastRun(judging));
	// How much room is left, once that is worth saying.
	const room = (text) => (from.max - text.length <= 200 ? `${text.length.toLocaleString('en')} of ${from.max.toLocaleString('en')} characters` : '');

	async function save() {
		try {
			await notes.save();
			show('Saved. Events are judged with the new notes when they are judged again.');
		} catch (error) {
			fail(`Could not save: ${error.message}`);
		}
	}

	// Judge every stored event whose facts or notes changed. Runs in the worker;
	// the Cameras layout follows it from every view.
	async function judgeAll() {
		starting = true;
		try {
			followJob(await send('verdict'));
			await refresh(); // the button stays off until the worker's state says a run is on
		} catch (error) {
			fail(`Could not start: ${error.message}`);
		}
		starting = false;
	}

	onMount(() => notes.load());
</script>

<!-- A tab that comes back to the front reads the stored notes again; typed text stays. -->
<svelte:document onvisibilitychange={() => { if (!document.hidden) notes.load(); }} />

<section class="panel" aria-labelledby="notes-heading">
	<div class="panel-head">
		<h2 id="notes-heading"><NotebookPen aria-hidden="true" />Household notes</h2>
		<span class="grow"></span>
		{#if from}<span class="tag">Revision {from.revision}</span>{/if}
	</div>
	{#if from}
		<p class="meta lead">
			What is normal here, in your own words. Every verdict takes these into account. Leave them empty if you have nothing to add.
			{#if !from.enabled}<span class="warn">Verdicts are turned off.</span>{/if}
		</p>
		<label>For every camera
			<textarea class="field" rows="3" maxlength={from.max} bind:value={notes.global} disabled={saving}></textarea>
			{#if room(notes.global)}<small>{room(notes.global)}</small>{/if}
		</label>
		{#each from.camera_ids as id (id)}
			<label>Only for {worker.nameOf(id)}
				<textarea class="field" rows="2" maxlength={from.max} bind:value={notes.cameras[id]} disabled={saving}></textarea>
				{#if room(notes.cameras[id] ?? '')}<small>{room(notes.cameras[id] ?? '')}</small>{/if}
			</label>
		{/each}
		{#if notes.conflict}
			<p class="meta clash" role="alert">
				<span class="warn">The notes were changed elsewhere since these were loaded, so they were not saved.</span>
				<button class="btn sm" onclick={() => notes.load(true)}>Load the stored notes</button>
				<span>That replaces what is typed here.</span>
			</p>
		{/if}
		<div class="row">
			<button class="btn primary" disabled={saving || !notes.dirty} onclick={save}>Save notes</button>
			<span class="meta saved" role="status">
				{#if saving}Saving…{:else if notes.dirty}<span class="warn">Not saved yet</span>{:else if notes.savedAt}Saved{/if}
			</span>
			<span class="grow"></span>
			<button class="btn" disabled={starting || judging?.running || !from.enabled} onclick={judgeAll}><Scale aria-hidden="true" />Judge stored events again</button>
		</div>
		<p class="meta run" role="status">
			{#if judging?.running}Judging {judging.done ?? 0} of {judging.total ?? 0}…
			{:else if last}<span class:warn={last.bad}>{last.text}</span>{/if}
		</p>
	{:else if notes.phase === 'failed'}
		<p class="meta"><span class="warn">Could not load the notes.</span> <button class="btn sm" onclick={() => notes.load()}>Try again</button></p>
	{:else}
		<!-- Laid out like the form: the lead, a field for every camera and one per camera, the buttons, the last run. -->
		<div role="status" aria-busy="true" aria-label="Loading the notes" class="wait">
			<span class="sk-lead"><Skeleton width="60%" /></span><span class="sk-field first"><Skeleton height="100%" /></span>
			{#each { length: expectedCameras() } as _}<span class="sk-field"><Skeleton height="100%" /></span>{/each}
			<span class="sk-buttons"><Skeleton width="110px" height="36px" /></span><Skeleton width="30%" height="12px" />
		</div>
	{/if}
</section>

<style>
	.lead { max-width: 76ch; line-height: 1.5; }
	label { display: grid; gap: 5px; margin-top: 12px; font-size: 13px; color: var(--secondary); }
	label small { justify-self: end; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
	.row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-top: 14px; }
	.row .grow { flex: 1; }
	.saved { min-width: 9ch; }
	.clash { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; margin-top: 12px; }
	.run { margin-top: 8px; min-height: 1.4em; text-align: right; }
	.wait { display: grid; gap: 12px; }
	.wait > span { display: grid; align-content: start; }
	.sk-lead { height: 38px; }
	.sk-field { height: 61px; padding-top: 18px; }
	.sk-field.first { height: 81px; }
	.sk-buttons { height: 36px; }
	@media (max-width: 640px) {
		.sk-lead { height: 56px; }
		.sk-field { height: 66px; }
		.sk-field.first { height: 90px; }
		.sk-buttons { height: 98px; }
	}
	@media (max-width: 640px) { .run { text-align: left; } }
</style>
