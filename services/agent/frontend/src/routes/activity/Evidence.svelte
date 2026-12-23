<script>
	import { onMount } from 'svelte';
	import { profileOption } from '$lib/faceReview';
	import WrappingSelect from '$lib/components/WrappingSelect.svelte';
	import { Clapperboard } from '$lib/icons';
	import { report, request, time } from './visits';
	import Paths from './Paths.svelte';

	let {visit, available, members, people, reviewFace, onmissing, accessDenied, stale} = $props();
	let video = $state();
	let selected = $state('');
	let opened = $state(null);
	let decoded = $state(false);
	let target = $state('');
	let dismissing = $state(false);
	let url = $state('');
	let status = $state('');
	let current = $derived(opened && available.find(item => sameMedia(item, opened)));
	let clips = $derived(available.filter(item => item.kind === 'clip'));
	let stills = $derived(available.filter(item => item.kind !== 'clip'));
	let active;
	$effect.pre(() => {
		if (!opened) return;
		if (!current) {
			clear(Date.parse(opened.expires_at) <= Date.now() ? 'Evidence expired.' : 'Evidence unavailable. Refresh to check current recordings.');
		} else if (opened.review?.proof !== current.review?.proof || opened.review?.revision !== current.review?.revision) {
			target = '';
			dismissing = false;
			opened = current;
		}
	});

	function sameMedia(a, b) {
		return a.evidence_id === b.evidence_id && a.kind === b.kind && a.member_id === b.member_id &&
			a.observation_id === b.observation_id && a.start_at === b.start_at && a.end_at === b.end_at &&
			a.expires_at === b.expires_at;
	}

	function caption(item) {
		const member = members.get(item.member_id).name;
		if (item.kind === 'clip') return member + ' · ' + time(item.start_at) + ' – ' + time(item.end_at);
		const row = visit.observations.find(o => o.id === item.observation_id);
		return (item.review ? 'Review face' : item.kind === 'face' ? 'Crop' : 'Thumbnail') + ' · ' + member + ' · ' + time(row.observed_at);
	}

	function clear(message = '') {
		active?.abort();
		url = selected = target = '';
		opened = null;
		decoded = dismissing = false;
		status = message;
	}

	async function checkMedia(signal) {
		const item = opened;
		const source = visit;
		const fresh = await request('/' + visit.visit_id + '?camera=' + visit.camera, signal);
		if (signal.aborted || source !== visit || opened !== item) return;
		if (fresh.visit_id !== visit.visit_id || fresh.camera !== visit.camera ||
			fresh.revision !== visit.revision || fresh.path_version !== visit.path_version) {
			throw Object.assign(new Error(), {status:409});
		}
		const match = fresh.evidence.find(e => sameMedia(e, item));
		if (Date.parse(item.expires_at) <= Date.now() || !match) {
			onmissing(item);
			clear('Evidence unavailable. Refresh to check current recordings.');
		} else if (match.review?.proof !== item.review?.proof || match.review?.revision !== item.review?.revision) {
			throw Object.assign(new Error(), {status:409});
		}
	}

	async function show(item) {
		if (!(Date.parse(item.expires_at) > Date.now())) {
			onmissing(item);
			return clear('Evidence expired.');
		}
		clear('Loading evidence…');
		active = new AbortController();
		const signal = active.signal;
		selected = item.evidence_id;
		opened = item;
		const path = '/' + visit.visit_id + '/evidence/' + selected + '?camera=' + visit.camera;
		try {
			const blob = await request(path, signal, null, item.kind === 'clip' ? 'video/mp4' : 'image/png');
			if (signal.aborted) return;
			if (visit.path_version) {
				await checkMedia(signal);
				if (signal.aborted) return;
			}
			if (!(Date.parse(item.expires_at) > Date.now())) throw new Error();
			const media = URL.createObjectURL(blob);
			signal.addEventListener('abort', () => URL.revokeObjectURL(media), {once:true});
			url = media;
			status = '';
		} catch (error) {
			if (signal.aborted) return;
			if ([401,403].includes(error.status)) return accessDenied();
			if (error.status === 409) {
				clear();
				return stale();
			}
			onmissing(item);
			clear('Evidence unavailable. Refresh to check current recordings.');
		}
	}

	// Staged reports already recheck the entire detail while open.
	$effect(() => {
		if (!url || !visit.path_version || report(visit)) return;
		const {signal} = active;
		const timer = setInterval(() => checkMedia(AbortSignal.any([signal, AbortSignal.timeout(9000)]))
			.catch(error => {
				if (signal.aborted) return;
				if ([401,403].includes(error.status)) return accessDenied();
				clear();
				stale();
			}), 10000);
		return () => clearInterval(timer);
	});

	onMount(() => {
		const quality = item => visit.observations.find(o => o.id === item.observation_id)?.face?.quality ?? 0;
		const best = [...stills].sort((a,b) => quality(b) - quality(a) || Number(a.kind === 'face') - Number(b.kind === 'face'))[0];
		if (best) show(best);
		return () => clear();
	});
</script>

<h3>Evidence</h3>
{#if stills.some(item => item.review)}
	<p>Visit review available. Choose Review face under Still image. Labels here never add reference photos.</p>
{:else if visit.observations.some(item => item.face)}
	<p>No visit review available. See each sighting in the sequence.</p>
{:else if visit.labels.includes('person')}
	<p>No review · No face decision available in this visit.</p>
{/if}
{#if stills.length}
	<WrappingSelect label="Still image" value={current?.kind === 'clip' ? '' : selected}
		options={[{value:'', text:'Choose a view'}, ...stills.map(item => ({value:item.evidence_id, text:caption(item)}))]}
		onchange={id => {
			const item = stills.find(i => i.evidence_id === id);
			if (item) show(item); else clear();
		}} />
{/if}
{#each clips as item (item.evidence_id)}
	<button class="control clip" aria-pressed={selected === item.evidence_id} onclick={() => show(item)}>
		<Clapperboard size={16}/> Load silent clip · {caption(item)}
	</button>
{:else}
	<p>{visit.recording ? 'No separate clip for an individual subject.' : 'No saved clip available.'}</p>
{/each}
{#if url && current}
	<figure>
		{#if current.kind === 'clip'}
			<video bind:this={video} src={url} controls muted playsinline aria-label={'Silent clip · ' + caption(current)}
				onerror={() => clear('This clip could not be played.')}></video>
		{:else}
			{#key url}
				<img src={url} alt={caption(current)} onload={() => decoded = true}
					onerror={() => { if (current) onmissing(current); clear('This image could not be shown.'); }}/>
			{/key}
		{/if}
		<figcaption>{caption(current)}</figcaption>
	</figure>
	{#if decoded && current.review && visit.state === 'closed'}
		{@const face = visit.observations.find(o => o.id === current.observation_id).face}
		{@const previous = people.find(p => p.id === face.person_id)}
		{@const person = people.find(p => p.id === target)}
		<div class="review">
			<strong>{face.person_id ? 'Current name · ' + (previous?.name || face.person_id.slice(0,8)) : 'Unmatched face'}</strong>
			{#if dismissing}
				<p>Remove any name and hide this crop? Dismissal cannot be undone.</p>
				<button class="control apply" onclick={() => reviewFace(current, null)}>Confirm dismissal</button>
				<button class="control" onclick={() => dismissing = false}>Cancel</button>
			{:else}
				<WrappingSelect label={face.person_id ? 'Correct name' : 'Identify person'} value={target}
					options={[{value:'', text:'Choose a profile'}, ...people.filter(p => p.id !== face.person_id)
						.map(profileOption)]}
					onchange={id => target = id} />
				{#if person}<p>Selected profile · {person.name} · {person.id.slice(0,8)}</p>{/if}
				<p>Only this sighting changes. No reference photo is added.</p>
				<button class="control apply" disabled={!person} onclick={() => reviewFace(current, person)}>Save label</button>
				<button class="control" onclick={() => { target = ''; dismissing = true; }}>Dismiss face</button>
			{/if}
		</div>
	{/if}
	<button class="control" onclick={() => clear()}>Close media</button>
{/if}
<p role="status">{status}</p>
{#if visit.path_version}
	{#key selected}
		<Paths {visit} {members} {accessDenied} stale={() => { clear(); stale(); }} {checkMedia} {video}
			clip={url && current?.kind === 'clip' ? current : null}/>
	{/key}
{/if}

<style>
	.review { border-block:1px solid var(--edge); padding-block:1rem; margin-block:.75rem; overflow-wrap:anywhere; }
	.review :global(label) { margin-top:.6rem; }
	h3 { font-size:1.04rem; margin-bottom:.6rem; }
	p, figcaption { color:var(--secondary); font-size:.9rem; line-height:1.5; margin:.45rem 0; }
	button { max-width:100%; margin:.6rem .25rem 0 0; }
	@container (max-width:17rem) {
		button.control.clip { flex-direction:column; padding-inline:12px; }
	}
	button[aria-pressed=true] { color:var(--accent); }
	video, img { display:block; max-height:20rem; width:100%; margin-top:.8rem; object-fit:contain; background:var(--canvas); border-radius:10px; }
</style>
