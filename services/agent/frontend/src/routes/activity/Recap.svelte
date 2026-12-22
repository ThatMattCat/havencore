<script>
	import { onMount, tick } from 'svelte';
	import { PawPrint, CircleAlert, Image } from '$lib/icons';
	import { request, day, time, label, span } from './visits';

	let {camera, inspect, busy} = $props();
	let data = $state(null);
	let error = $state('');
	let active;
	let expiry;
	let frame = $state(null);
	let png = $state('');
	let missing = $state(false);
	let heading = $state();
	let limit = $state(12);
	const assessments = {
		sensor_only: 'Sensor only',
		insufficient: 'Too little evidence',
		conflicting: 'Conflicting views'
	};

	function clear() {
		active?.abort();
		clearTimeout(expiry);
		frame = null;
		png = '';
		missing = false;
	}

	async function load(until) {
		clear();
		error = '';
		data = null;
		limit = 12;
		active = new AbortController();
		const {signal} = active;
		const query = new URLSearchParams({camera});
		if (until) query.set('until', until);
		try {
			const result = await request('/recap?' + query, signal);
			if (signal.aborted) return;
			if (result.camera !== camera || (until && Date.parse(result.until) !== Date.parse(until))) throw new Error();
			data = result;
			await tick();
			heading?.focus();
		} catch {
			if (!signal.aborted) error = 'Recap unavailable. Check the camera service and try again.';
		}
	}

	async function show(target) {
		clear();
		frame = target;
		active = new AbortController();
		const {signal} = active;
		try {
			const result = await request('/' + target.visit_id + '/wildlife/' + target.observation_id + '?camera=' + camera, signal);
			if (signal.aborted) return;
			const remaining = Date.parse(result.expires_at) - Date.now();
			if (result.camera !== camera || result.visit_id !== target.visit_id ||
				result.observation_id !== target.observation_id || result.observed_at !== target.observed_at ||
				!(remaining > 0)) throw new Error();
			png = result.png;
			expiry = setTimeout(clear, Math.min(remaining, 2147483647));
		} catch (e) {
			if (signal.aborted) return;
			if ([401,403].includes(e.status)) {
				clear();
				data = null;
				error = 'Access changed. Reload the recap.';
			} else missing = true;
		}
	}

	onMount(() => {
		load();
		return clear;
	});
</script>

{#if error}
	<p role="alert">{error}</p>
	<button class="control" onclick={() => load()}>Retry</button>
{:else if !data}
	<p role="status">Loading recap…</p>
{:else}
	<section aria-label="Activity recap">
		<div class="bar">
			<div>
				<h2 tabindex="-1" bind:this={heading}>{data.visits} {data.visits === 1 ? 'visit' : 'visits'}</h2>
				<p>{day(data.since)} · {time(data.since)} – {day(data.until)} · {time(data.until)}</p>
			</div>
			<div class="actions">
				<button class="control" disabled={!!busy} onclick={() => load(data.since)}>Earlier activity</button>
				<button class="control" disabled={!!busy} onclick={() => load()}>Latest 24 hours</button>
			</div>
		</div>
		{#if data.partial}<p role="status">Busy period. Only the latest observations are included. Browse earlier activity for more.</p>{/if}
		<dl>
			{#each Object.entries(data.by_label) as [kind,count]}
				<div><dt>{label(kind)}</dt><dd>{count}</dd></div>
			{/each}
		</dl>
		{#if data.gaps}<p class="gap"><CircleAlert size={16}/> Coverage gaps recorded · {data.gaps}</p>{/if}
	</section>
	<h2>Wildlife gallery <small>· {data.encounters.length} {data.encounters.length === 1 ? 'encounter' : 'encounters'}</small></h2>
	{#if !data.encounters.length}
		<p role="status">No animal sightings in this period.</p>
	{:else}
		<p>Sightings up to five minutes apart are grouped. An encounter can include several animals.</p>
	{/if}
	<div class="grid">
		{#each data.encounters.slice(0, limit) as group}
			<article>
				<h3><PawPrint size={20}/> {group.species ? 'Possible ' + group.species : 'Species uncertain'}</h3>
				{#if !group.species}<p>{assessments[group.assessment]}</p>{/if}
				<p>{day(group.started_at)} · {time(group.started_at)}</p>
				<p>{group.sightings} {group.sightings === 1 ? 'sighting' : 'sightings'} · {span(group)}</p>
				{#if group.preview && frame === group.preview}
					{#if png}
						<img src={'data:image/png;base64,' + png} alt={'Wildlife frame at ' + time(frame.observed_at)}/>
						<p>Clip frame · {day(frame.observed_at)} · {time(frame.observed_at)}</p>
					{:else}
						<p role="status">{missing ? 'Frame unavailable or expired.' : 'Loading frame…'}</p>
					{/if}
					<button class="control" onclick={clear}>Close frame</button>
				{:else if group.preview}
					<button class="control" disabled={!!busy} onclick={() => show(group.preview)}><Image size={16}/> Show clip frame</button>
				{/if}
				{#each group.sources as source}
					<button class="control" disabled={!!busy} onclick={() => { clear(); inspect(source); }}>
						Open visit · {day(source.observed_at)} · {time(source.observed_at)}
					</button>
				{/each}
			</article>
		{/each}
	</div>
	{#if data.encounters.length > limit}
		<button class="control" onclick={() => limit += 12}>More encounters</button>
	{/if}
{/if}

<style>
	section, article { border:1px solid var(--edge); background:var(--panel); border-radius:var(--radius); padding:clamp(.9rem,2vw,1.3rem); }
	section { margin:1rem 0 1.6rem; }
	.bar, .actions, dl, dl div, .gap, h3 { display:flex; align-items:center; gap:.65rem; }
	.bar, .actions, dl { flex-wrap:wrap; }
	.bar { justify-content:space-between; }
	h2 { font-size:1.25rem; }
	h3 { font-size:1.05rem; color:var(--accent); }
	p, small, dt { color:var(--secondary); font-size:.91rem; font-weight:480; line-height:1.5; }
	p { margin:.4rem 0; }
	dl { margin-top:.85rem; }
	dl div { background:var(--surface); padding:.45rem .8rem; border-radius:10px; }
	dd { color:var(--heading); font-weight:650; margin:0; }
	.gap { color:var(--amber); }
	.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,20rem),1fr)); gap:1rem; margin:1rem 0; align-items:start; }
	article { max-width:35rem; }
	article button, img { width:100%; margin-top:.65rem; }
	img { border-radius:10px; display:block; }
</style>
