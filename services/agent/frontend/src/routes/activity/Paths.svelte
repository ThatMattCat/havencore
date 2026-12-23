<script>
	import { onDestroy } from 'svelte';
	import { MapPin } from '$lib/icons';
	import { checkedPaths, position, request, time } from './visits';

	let {visit, members, clip, video, checkMedia, accessDenied, stale} = $props();
	let page = $state(null);
	let cursor = $state(null);
	let member = $state('');
	let index = $state(0);
	let busy = $state(false);
	let message = $state('');
	let playing = $state(false);
	let active;
	let timer;
	const path = $derived(page?.items.find(item => item.member_id === member));
	const points = $derived(path?.points ?? []);
	const anchor = $derived(visit.observations.find(row => row.id === path?.anchor_id));
	const point = $derived(points[index]);
	const gaps = $derived(points.filter(p => p.start).length - 1);
	const at = $derived(point && Date.parse(anchor.observed_at) + point.ms);
	const covered = $derived(clip?.member_id === member && at >= Date.parse(clip.start_at) && at < Date.parse(clip.end_at));

	function close() {
		active?.abort();
		clearInterval(timer);
		page = null;
		playing = busy = false;
		message = '';
	}

	onDestroy(close);

	function select(id) {
		playing = false;
		member = id;
		index = 0;
	}

	// Seeking only affects the explicitly opened recording. Keep the schematic
	// separate from video and never sample a different member or the end edge.
	function seek(i) {
		index = i;
		if (video && covered && video.readyState >= 1) {
			video.pause();
			const seconds = (at - Date.parse(clip.start_at)) / 1000;
			if (seconds < video.duration) video.currentTime = seconds;
		}
	}

	async function load(after, mode = 'open') {
		if (mode === 'watch' && busy) return;
		if (mode === 'open') close();
		if (mode === 'play') playing = false;
		active?.abort();
		active = new AbortController();
		const {signal} = active;
		busy = true;
		const query = new URLSearchParams({camera:visit.camera, version:visit.path_version});
		if (after) query.set('after', after);
		try {
			const timeout = AbortSignal.any([signal, AbortSignal.timeout(12000)]);
			if (clip) await checkMedia(timeout);
			const result = checkedPaths(visit, await request('/' + visit.visit_id + '/paths?' + query, timeout), after);
			if (signal.aborted) return;
			const chosen = mode === 'open' ?
				result.items.find(item => item.member_id === clip?.member_id) || result.items[0] :
				result.items.find(item => item.member_id === member);
			if (!chosen || (mode !== 'open' && JSON.stringify(chosen) !== JSON.stringify(path))) {
				close();
				message = 'No path available. The sequence is still readable.';
				return;
			}
			page = result;
			cursor = after;
			if (mode === 'open') {
				select(chosen.member_id);
				timer = setInterval(() => load(cursor, 'watch'), 10000);
			} else if (mode === 'play') {
				seek(index === points.length - 1 ? 0 : index);
				playing = true;
			}
		} catch (error) {
			if (signal.aborted) return;
			close();
			if ([401,403].includes(error.status)) return accessDenied();
			if ([404,409].includes(error.status)) return stale();
			message = 'Path unavailable. Try again or read the sequence.';
		} finally {
			if (!signal.aborted) busy = false;
		}
	}

	$effect(() => {
		if (!playing) return;
		if (index >= points.length - 1) {
			playing = false;
			return;
		}
		const step = setTimeout(() => seek(index + 1), 800);
		return () => clearTimeout(step);
	});
</script>

<section aria-label="Object paths">
	<button class="control" aria-expanded={!!page} onclick={() => page || busy ? close() : load(null)}>
		<MapPin size={16}/>{page ? 'Hide paths' : busy ? 'Cancel path check' : 'Show object paths'}
	</button>
	{#if path}
		<label>Tracked object
			<select value={member} onchange={event => select(event.currentTarget.value)}>
				{#each page.items as item}
					<option value={item.member_id}>{members.get(item.member_id).name}</option>
				{/each}
			</select>
		</label>
		<p>Offsets from {time(anchor.observed_at)} · {(points.at(-1).ms - points[0].ms) / 1000}s span · {gaps} {gaps === 1 ? 'gap' : 'gaps'}{path.simplified ? ' · Simplified' : ''}</p>
		<svg viewBox="-10 -10 320 180" aria-hidden="true">
			{#each points as p, i}
				{#if p.start}
					<rect x={p.x*300-4} y={p.y*160-4} width="8" height="8"/>
				{:else}
					<line x1={points[i-1].x*300} y1={points[i-1].y*160} x2={p.x*300} y2={p.y*160}/>
					<circle cx={p.x*300} cy={p.y*160} r="2.5"/>
				{/if}
			{/each}
			<circle class="marker" cx={point.x*300} cy={point.y*160} r="7"/>
		</svg>
		<p>Squares mark starts. Playback steps through measurements at a steady pace.</p>
		<strong aria-live={playing ? 'off' : 'polite'}>{index + 1} of {points.length} · {position(points,index)}</strong>
		{#if covered && points.length === 1}
			<button class="control" onclick={() => seek(0)}>Seek clip to this point</button>
		{:else if clip}
			<p>{covered ? 'Scrub to seek the open clip.' : 'This point is outside the open clip.'}</p>
		{/if}
		{#if points.length > 1}
			<input type="range" aria-label="Path position" aria-valuetext={position(points,index)}
				min="0" max={points.length - 1} value={index}
				oninput={event => { playing = false; seek(event.currentTarget.valueAsNumber); }}/>
			<div class="controls">
				<button class="control" disabled={!index} onclick={() => {playing = false; seek(index-1);}}>Previous point</button>
				<button class="control apply" disabled={busy && !playing} onclick={() => playing ? playing = false : load(cursor,'play')}>{playing ? 'Pause path' : 'Play path'}</button>
				<button class="control" disabled={index === points.length-1} onclick={() => {playing = false; seek(index+1);}}>Next point</button>
			</div>
		{/if}
		<details>
			<summary>Text path timeline</summary>
			<ol>
				{#each points as p, i}
					<li><button aria-current={index === i ? 'step' : undefined} onclick={() => { playing = false; seek(i); }}>{position(points,i)}</button></li>
				{/each}
			</ol>
		</details>
		<div class="controls">
			{#if cursor}<button class="control" onclick={() => load(null)}>First paths</button>{/if}
			{#if page.next}<button class="control" onclick={() => load(page.next)}>More paths</button>{/if}
		</div>
	{/if}
	{#if message}<p role="status">{message}</p>{/if}
</section>

<style>
	section { margin-top:.9rem; border-block:1px solid var(--edge); padding:.85rem 0; }
	label { margin-top:.8rem; }
	p, strong, li { font-size:.92rem; line-height:1.5; font-variant-numeric:tabular-nums; }
	p { color:var(--secondary); margin:.55rem 0; }
	svg { display:block; width:100%; background:var(--canvas); border-radius:10px; fill:var(--accent); }
	line { stroke:var(--accent); stroke-width:2.5; }
	.marker { stroke:var(--heading); stroke-width:3; fill:var(--panel); }
	input { width:100%; height:44px; accent-color:var(--primary); }
	.controls { display:flex; flex-wrap:wrap; gap:.5rem; }
	button.control { max-width:100%; }
	summary { color:var(--accent); cursor:pointer; padding:.9rem 0; }
	ol { padding-left:1.5rem; }
	li button { text-align:left; min-height:44px; padding:.4rem; }
	li button[aria-current] { color:var(--accent); font-weight:700; }
</style>
