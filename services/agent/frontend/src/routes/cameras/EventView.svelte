<script>
	// The open event: what it is, its verdict, its video with the analysis
	// drawn over it, and its subjects. It reads the open event's store; the
	// page above owns the address and passes the three ways out of it.
	import { tick } from 'svelte';
	import { Trash2 } from '$lib/icons';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import { LEVEL_WORDS } from '$lib/ui/words.js';
	import { media } from '$lib/cameras/api.js';
	import { cameraOf, clockOf, levelOf, opener, stateWord, when } from '$lib/cameras/format.js';
	import { shownSubjects, subjectsOf } from '$lib/cameras/subjects.js';
	import { opened, reanalyse, retag } from '$lib/cameras/event.svelte.js';
	import { worker } from '$lib/cameras/worker.svelte.js';
	import PanoramaPlayer from './PanoramaPlayer.svelte';
	import SubjectCard from './SubjectCard.svelte';
	import VerdictPanel from './VerdictPanel.svelte';

	let {
		onclose, // () => close the event
		onfollow, // (id) => open a linked event
		onremove // (id) => delete the event and leave it
	} = $props();

	const TONES = { recording: 'live', recorded: 'busy', analysis_failed: 'bad' };

	let showStill = $state(false);
	let showIgnored = $state(false);
	let asking = $state(false);
	let player = $state();
	let root = $state();
	let arrived = ''; // the event the view was last brought into sight for
	let focused = ''; // the event whose heading last took the focus

	const detail = $derived(opened.detail);
	const zones = $derived(opened.zones);
	const everyone = $derived(subjectsOf(detail?.analysis));
	const subjects = $derived(shownSubjects(everyone, { still: showStill, ignored: showIgnored }));
	const ignored = $derived(everyone.filter((s) => s.ignored).length);
	const hasZones = $derived(!!zones && zones.areas.length + zones.lines.length > 0);
	// Shapes changed since this event was tagged, or were all removed.
	const stale = $derived(!!zones && !!detail?.analysis && (hasZones ? detail.analysis.zones?.revision !== zones.revision : !!detail.analysis.zones));
	const level = $derived(levelOf(detail?.verdict));

	// A newly opened event is brought into sight at once, so that it is never
	// left far above the row that opened it. Its heading takes the focus when
	// its report (or the reason there is none) is shown, unless the owner has
	// moved on to another control meanwhile.
	$effect(() => {
		const id = opened.id;
		if (!id || id === arrived) return;
		arrived = id;
		tick().then(() => root?.scrollIntoView({ block: 'start' }));
	});
	$effect(() => {
		const id = opened.id;
		if (!id || id === focused || !(opened.detail || opened.missing)) return;
		focused = id;
		tick().then(() => {
			const at = document.activeElement;
			if (!at || at === document.body || at.dataset?.event === id || root?.contains(at)) {
				root?.querySelector('h2')?.focus({ preventScroll: true });
			}
		});
	});
</script>

<section class="panel event" data-open-event={opened.id} bind:this={root} aria-busy={opened.loading}>
	{#if !detail}
		<div class="panel-head">
			<h2 tabindex="-1">{worker.nameOf(cameraOf(opened.id))} · {clockOf(opened.id)}</h2>
			<span class="grow"></span>
			<button class="btn sm" onclick={onclose}>Close</button>
		</div>
		{#if opened.missing}
			<p class="gone" role="status">{opened.missing}</p>
		{:else}
			<div class="loading" role="status" aria-label="Loading the event">
				<Skeleton width="55%" height="20px" />
				<Skeleton height="clamp(90px, 26vw, 300px)" radius="10px" />
				<Skeleton width="40%" />
			</div>
		{/if}
	{:else}
		<div class="panel-head">
			<h2 tabindex="-1">{worker.nameOf(detail.camera)} · {when(detail.started_at, detail)}</h2>
			<StatusPill tone={TONES[detail.state] ?? ''}>{stateWord(detail.state)}</StatusPill>
			<span class="meta">{(detail.duration_ms / 1000).toFixed(0)} s · opened by {opener(detail)}</span>
			<span class="grow"></span>
			{#if detail.clear && detail.state !== 'empty'}
				<button class="btn sm" disabled={opened.busy === 'analyse'} onclick={() => reanalyse(detail.id)}>Re-analyse</button>
			{/if}
			<button class="btn sm danger" disabled={opened.busy === 'delete'} onclick={() => (asking = true)}>Delete</button>
			<button class="btn sm" onclick={onclose}>Close</button>
		</div>
		<VerdictPanel event={detail} />
		{#if detail.has_video}
			<PanoramaPlayer bind:this={player} event={detail} {subjects} zones={hasZones ? zones : null} {ignored} bind:showStill bind:showIgnored />
		{:else}
			<img class="still" src={media.thumb(detail.id)} alt="Fluent frame at the trigger" />
			<p class="meta">
				{detail.state === 'recorded' ? 'Clear video is saved and being analysed. This is the Fluent frame at the trigger.' : detail.state === 'empty' ? `Clear analysis found nothing moving, so the video was not kept${detail.freed_bytes ? ` (${(detail.freed_bytes / 2 ** 20).toFixed(0)} MiB freed)` : ''}. This is the Fluent frame at the trigger.` : detail.recording_error ?? detail.analysis_error ?? 'No Clear video for this event.'}
			</p>
		{/if}
		{#if subjects.length}
			<ul class="subjects">
				{#each subjects as subject (subject.id)}
					<SubjectCard {subject} event={detail} onseek={(t) => player?.seek(t)} {onfollow} />
				{/each}
			</ul>
		{/if}
		{#if stale}
			<p class="meta retag">
				{hasZones ? `This camera's zones changed after this event was tagged${detail.analysis.zones ? ` (revision ${detail.analysis.zones.revision}, now ${zones.revision})` : ''}.` : "This event's tags are from zones that have since been removed."}
				<button class="btn sm" disabled={opened.busy === 'retag'} onclick={() => retag(detail.id)}>Re-tag this event</button>
			</p>
		{/if}
		{#if detail.analysis}
			<p class="meta">
				Clear analysis took {detail.analysis.seconds} s for {detail.analysis.frames} frames ({detail.analysis.samples} sampled,
				{detail.analysis.detector_calls} detector calls{detail.analysis.detector ? ` on ${detail.analysis.detector.device === 'gpu' ? 'the GPU' : 'the CPU'}` : ''}{detail.analysis.detector?.note ? `, ${detail.analysis.detector.note}` : ''}). Fluent logged {detail.fluent?.samples?.length ?? 0} samples with boxes.
			</p>
		{/if}
	{/if}
</section>

{#if asking && detail}
	<ConfirmDialog
		icon={Trash2} title="Delete this event?"
		text="Its video and pictures are removed from storage. This cannot be undone."
		facts={[
			{ label: 'Event', value: `${worker.nameOf(detail.camera)} · ${when(detail.started_at, detail)}` },
			...(level ? [{ label: 'Verdict', value: LEVEL_WORDS[level], warn: level === 'notable' || level === 'concern' }] : []),
			...(everyone.some((s) => s.name) ? [{ label: 'Recognised', value: [...new Set(everyone.map((s) => s.name).filter(Boolean))].join(', '), warn: true }] : [])
		]}
		confirm="Delete event"
		onconfirm={() => { asking = false; onremove(detail.id); }}
		oncancel={() => (asking = false)}
	/>
{/if}

<style>
	.event { margin-bottom: var(--gap); scroll-margin-top: 12px; }
	h2:focus-visible { outline-offset: 4px; border-radius: 4px; }
	.still { width: 100%; border-radius: var(--radius-control); display: block; margin-bottom: 8px; }
	.subjects { list-style: none; padding: 0; margin: 10px 0; display: grid; gap: 10px; }
	.retag { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }
	.gone { font-size: 14px; line-height: 1.5; color: var(--amber); }
	.loading { display: grid; gap: 10px; }
</style>
