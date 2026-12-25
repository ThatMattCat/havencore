<script>
	// One subject of an event: a person, vehicle or animal, with its saved
	// faces, where it went, the links to other events and its joined pieces.
	import { media } from '$lib/cameras/api.js';
	import { clockOf, joinWord } from '$lib/cameras/format.js';
	import { COLORS } from '$lib/cameras/overlay.js';
	import { faceNote, faceTitle, gapStart, seconds, speciesNote, startOf, titleOf } from '$lib/cameras/subjects.js';
	import NameFace from './NameFace.svelte';

	let {
		subject,
		event, // the open event's report
		onseek, // (t) => move the video there
		onfollow // (id) => open a linked event
	} = $props();

	let naming = $state(''); // the face picture being named
	const links = [['continues_from', 'Continues from', 'earlier'], ['continues_in', 'Continues in', 'later']];
	const summary = $derived(subject.zones?.summary);
</script>

<li>
	{#each subject.faces as face (face.file)}
		<span class="face">
			<img src={media.face(event.id, face.file)} alt="Face picked from this track" title={faceTitle(face)} />
			<button class="btn sm" aria-pressed={naming === face.file} onclick={() => (naming = naming === face.file ? '' : face.file)}>Who is this?</button>
		</span>
	{/each}
	<span class="dot" style:background={COLORS[subject.label]}></span>
	<strong>{titleOf(subject)}</strong>
	<span class="meta">
		{seconds(subject).toFixed(1)} s in view{subject.rows.length > 1 ? ` in ${subject.rows.length} joined pieces` : ''}{subject.static ? ' · still' : ''}{subject.confidence ? ` · match ${subject.confidence}` : ''}{faceNote(subject)}{speciesNote(subject)}
	</span>
	<button class="btn sm" disabled={startOf(subject) === undefined} onclick={() => onseek(startOf(subject))}>Jump</button>
	{#if summary}
		<span class="where">{summary[0].toUpperCase() + summary.slice(1)}.</span>
	{/if}
	{#if subject.carried}
		<span class="where carried">Probably {subject.carried.name}, carried over from the event at {clockOf(subject.carried.event)}. Not recognised in this event.</span>
	{/if}
	{#each links as [key, words, side] (key)}
		{#if subject[key]}
			<span class="where">
				{words} <button class="btn sm" title={subject[key].why} onclick={() => onfollow(subject[key].event)}>the event at {clockOf(subject[key].event)}</button>
				{(subject[key].gap_ms / 1000).toFixed(0)} s {side} · link {subject[key].strength}
			</span>
		{/if}
	{/each}
	{#if subject.joins?.length}
		<ol class="joins">
			{#each subject.joins as join (join.from + join.to)}
				<li>
					<button class="btn sm" title="Play from just before this gap" disabled={gapStart(subject, join) === undefined} onclick={() => onseek(gapStart(subject, join))}>Gap</button>
					<span>Joined ({joinWord(join.strength)}, {join.strength}): {join.why}</span>
				</li>
			{/each}
		</ol>
	{/if}
	{#if naming}
		<NameFace event={event.id} file={naming} onclose={() => (naming = '')} />
	{/if}
</li>

<style>
	li { display: flex; align-items: center; gap: 8px 10px; flex-wrap: wrap; font-size: 14px; color: var(--heading); }
	.face { display: inline-grid; gap: 4px; justify-items: center; }
	.face img { width: 56px; height: 56px; object-fit: cover; border-radius: 9px; }
	.dot { width: 10px; height: 10px; border-radius: 50%; flex: none; }
	.where { flex-basis: 100%; padding-left: 20px; font-size: 13px; line-height: 1.5; color: var(--secondary); }
	.where.carried { color: var(--blue); }
	.joins { flex-basis: 100%; list-style: none; margin: 0; padding: 0 0 0 20px; display: grid; gap: 6px; color: var(--muted); font-size: 13px; line-height: 1.5; }
	.joins li { display: flex; flex-wrap: nowrap; align-items: baseline; gap: 8px; font-size: 13px; color: var(--muted); }
	.joins li span { min-width: 0; }
</style>
