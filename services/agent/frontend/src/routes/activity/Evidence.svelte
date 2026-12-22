<script>
	import { onMount } from 'svelte';
	import { Clapperboard } from '$lib/icons';
	import { request, time } from './visits';

	let {visit, members, people, reviewFace} = $props();
	let selected = $state('');
	let decoded = $state(false);
	let target = $state('');
	let dismissing = $state(false);
	let url = $state('');
	let status = $state('');
	let current = $derived(visit.evidence.find(item => item.evidence_id === selected));
	let clips = $derived(visit.evidence.filter(item => item.kind === 'clip'));
	let stills = $derived(visit.evidence.filter(item => item.kind !== 'clip'));
	let active;
	let expiry;

	function caption(item) {
		const member = members.get(item.member_id).name;
		if (item.kind === 'clip') return member + ' · ' + time(item.start_at) + ' – ' + time(item.end_at);
		const row = visit.observations.find(o => o.id === item.observation_id);
		return (item.review ? 'Review face' : item.kind === 'face' ? 'Crop' : 'Thumbnail') + ' · ' + member + ' · ' + time(row.observed_at);
	}

	function clear(message = '') {
		active?.abort();
		clearTimeout(expiry);
		if (url) URL.revokeObjectURL(url);
		url = selected = target = '';
		decoded = dismissing = false;
		status = message;
	}

	async function show(item) {
		clear('Loading evidence…');
		active = new AbortController();
		const signal = active.signal;
		selected = item.evidence_id;
		const path = '/' + visit.visit_id + '/evidence/' + selected + '?camera=' + visit.camera;
		try {
			const blob = await request(path, signal, null, item.kind === 'clip' ? 'video/mp4' : 'image/png');
			if (signal.aborted) return;
			const remaining = Date.parse(item.expires_at) - Date.now();
			if (!(remaining > 0)) throw new Error();
			expiry = setTimeout(() => clear('Evidence expired.'), Math.min(remaining, 2147483647));
			url = URL.createObjectURL(blob);
			status = '';
		} catch {
			if (!signal.aborted) clear('Evidence unavailable. Refresh to check current recordings.');
		}
	}

	onMount(() => {
		const quality = item => visit.observations.find(o => o.id === item.observation_id)?.face?.quality ?? 0;
		const best = [...stills].sort((a,b) => quality(b) - quality(a) || Number(a.kind === 'face') - Number(b.kind === 'face'))[0];
		if (best) show(best);
		return () => clear();
	});
</script>

<h3>Evidence</h3>
{#if stills.length}
	<label>Still image
		<select value={current?.kind === 'clip' ? '' : selected} onchange={e => {
			const item = stills.find(i => i.evidence_id === e.currentTarget.value);
			if (item) show(item); else clear();
		}}>
			<option value="">Choose a view</option>
			{#each stills as item}<option value={item.evidence_id}>{caption(item)}</option>{/each}
		</select>
	</label>
{/if}
{#each clips as item}
	<button class="control" aria-pressed={selected === item.evidence_id} onclick={() => show(item)}>
		<Clapperboard size={16}/> Load silent clip · {caption(item)}
	</button>
{:else}
	<p>No saved clip available.</p>
{/each}
{#if url && current}
	<figure>
		{#if current.kind === 'clip'}
			<video src={url} controls muted playsinline aria-label={'Silent clip · ' + caption(current)}
				onerror={() => clear('This clip could not be played.')}></video>
		{:else}
			{#key url}
				<img src={url} alt={caption(current)} onload={() => decoded = true}
					onerror={() => clear('This image could not be shown.')}/>
			{/key}
		{/if}
		<figcaption>{caption(current)}</figcaption>
	</figure>
	{#if decoded && current.review}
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
				<label>{face.person_id ? 'Correct name' : 'Identify person'}
					<select bind:value={target}>
						<option value="">Choose a profile</option>
						{#each people.filter(p => p.id !== face.person_id) as profile}
							<option value={profile.id}>{profile.name} · {profile.id.slice(0,8)}</option>
						{/each}
					</select>
				</label>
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

<style>
	.review { border-block:1px solid var(--edge); padding-block:1rem; margin-block:.75rem; overflow-wrap:anywhere; }
	.review label { margin-top:.6rem; }
	h3 { font-size:1.04rem; margin-bottom:.6rem; }
	p, figcaption { color:var(--secondary); font-size:.9rem; line-height:1.5; margin:.45rem 0; }
	button { max-width:100%; margin:.6rem .25rem 0 0; }
	button[aria-pressed=true] { color:var(--accent); }
	video, img { display:block; max-height:20rem; width:100%; margin-top:.8rem; object-fit:contain; background:var(--canvas); border-radius:10px; }
</style>
