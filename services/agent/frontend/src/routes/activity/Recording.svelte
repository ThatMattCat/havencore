<script>
	import { onDestroy, tick } from 'svelte';
	import { Clapperboard, MapPin } from '$lib/icons';
	import { position, time } from './visits';
	import { partAt, readPart, readRecording } from './recording';
	import RecordingOverlay from './RecordingOverlay.svelte';

	let {visit, members, people, accessDenied, stale} = $props();
	const clean = {boxes:false, labels:false, still:false};
	const duration = $derived(visit.recording.duration_ms);
	const deadline = $derived(Date.parse(visit.recording.expires_at));
	let expired = $state(false);
	let opened = $state(false);
	let busy = $state(false);
	let checkedAt = $state(0);
	let playing = $state(false);
	let mode = $state.raw(clean);
	let index = $state.raw(null);
	let subject = $state('');
	let message = $state('');
	let ms = $state(0);
	let preview = $state(null);
	let part = $state(-1);
	let ratio = $state(1);
	let video = $state();
	let toggle = $state();
	let active, url, frame;
	const path = $derived(index?.paths?.find(p => p.member_id === subject));
	const gap = $derived(index?.gaps[partAt(index.gaps, ms)]);
	const next = $derived(gap && index.parts.find(([start]) => start >= gap[1]));
	const current = $derived.by(() => {
		if (mode.still || busy || preview != null || part < 0) return [];
		const visible = [];
		for (const [i, track] of (index.tracks ?? []).entries()) {
			const sample = track.samples.find(s => s.ms <= ms && ms < s.end_ms);
			if (sample) visible.push({...sample, title:members.get(track.member_id).name, number:i+1});
		}
		return visible;
	});
	const offset = n => '+' + n / 1000 + 's';

	function pause() {
		playing = false;
		video?.pause();
		if (frame != null) {
			if (video?.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frame);
			else cancelAnimationFrame(frame);
			frame = null;
		}
	}

	function release() {
		pause();
		if (url) {
			video?.removeAttribute('src');
			video?.load();
			URL.revokeObjectURL(url);
			url = null;
		}
		part = -1;
	}

	function close(note = '') {
		active?.abort();
		release();
		index = preview = null;
		mode = clean;
		subject = '';
		opened = busy = false;
		message = note;
		ms = 0;
	}

	onDestroy(() => close());

	function expire() {
		expired = true;
		close('Recording expired.');
	}

	$effect(() => {
		let timer;
		function checkExpiry() {
			if (!(deadline > Date.now())) return expire();
			timer = setTimeout(checkExpiry, Math.min(deadline - Date.now(), 2147483647));
		}
		checkExpiry();
		return () => clearTimeout(timer);
	});

	$effect(() => {
		if (!opened || busy) return;
		const timer = setTimeout(() => load(ms, {watch:true}), checkedAt + 9000 - Date.now());
		return () => clearTimeout(timer);
	});

	// Use the presentation timestamp of the displayed frame when available.
	// The review clock keeps the initial offset, joins and all missing time.
	function followFrame() {
		if (!playing) return;
		const [start, end] = index.parts[part];
		function update(seconds) {
			if (!playing || video.ended) return;
			ms = Math.min(end, start + Math.round(seconds * 1000));
			followFrame();
		}
		frame = video.requestVideoFrameCallback
			? video.requestVideoFrameCallback((_, data) => update(data.mediaTime))
			: requestAnimationFrame(() => update(video.currentTime));
	}

	function ended() {
		if (!playing) return;
		const end = index.parts[part][1];
		pause();
		ms = end;
		if (end < duration) load(end, {run:true});
	}

	function waitFor(event, signal) {
		return new Promise((resolve, reject) => {
			video.addEventListener(event, resolve, {once:true, signal});
			signal.addEventListener('abort', reject, {once:true});
		});
	}

	async function showPart(target, run, signal) {
		const number = partAt(index.parts, target);
		if (part !== number || number < 0) release();
		ms = target;
		if (number < 0) return;
		const [start, end] = index.parts[number];
		if (!url) {
			const blob = await readPart(visit, number, signal);
			signal.throwIfAborted();
			if (!(deadline > Date.now())) return expire();
			const ready = waitFor('loadeddata', signal);
			video.src = url = URL.createObjectURL(blob);
			await ready;
			if (!video.videoWidth || !video.videoHeight || !Number.isFinite(video.duration) ||
				Math.abs(video.duration * 1000 - (end - start)) > 1) throw new Error();
			ratio = video.videoWidth / video.videoHeight;
			part = number;
		}
		const seconds = (target - start) / 1000;
		if (video.seeking || video.currentTime !== seconds) {
			const sought = waitFor('seeked', signal);
			video.currentTime = seconds;
			await sought;
			// A seek can finish while the previous picture is still painted.
			// Keep both layers hidden through that paint before revealing labels.
			await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
		}
		signal.throwIfAborted();
		if (run) {
			await video.play();
			signal.throwIfAborted();
			playing = true;
			followFrame();
		}
	}

	// The dashboard marker is required on every read, including the MP4.
	// Keep one verified part in memory. A new action supersedes any slow read.
	async function load(target = 0, {run = false, options = mode, watch = false, member = subject} = {}) {
		if (!(deadline > Date.now())) return expire();
		active?.abort();
		active = new AbortController();
		const {signal} = active;
		if (!watch) {
			pause();
			opened = busy = true;
			preview = null;
			message = '';
		}
		try {
			const started = Date.now();
			const check = AbortSignal.any([signal, AbortSignal.timeout(9000)]);
			const fresh = await readRecording(visit, people, options, check);
			check.throwIfAborted();
			checkedAt = started;
			if (index && playbackChanged(fresh, options)) {
				close('Recording or measurements changed. Open the recording again.');
				toggle?.focus();
				return;
			}
			if (watch) return;
			index = fresh;
			mode = options;
			if (options.still) {
				const chosen = fresh.paths.find(p => p.member_id === member) ?? fresh.paths[0];
				subject = chosen?.member_id ?? '';
				if (target == null) target = chosen?.points[Math.floor(chosen.points.length / 2)].ms ?? ms;
			}
			await tick();
			signal.throwIfAborted();
			await showPart(target, run, AbortSignal.any([signal, AbortSignal.timeout(14000)]));
			if (!signal.aborted && !(deadline > Date.now())) expire();
		} catch (error) {
			if (signal.aborted) return;
			close(options.boxes || options.labels || options.still
				? 'Measurements unavailable. Reopen for clean playback or read the sequence.'
				: 'Recording unavailable. Open it again or read the sequence.');
			if ([401,403].includes(error.status)) return accessDenied();
			if (error.status === 409) return stale();
			toggle?.focus();
		} finally {
			if (!signal.aborted) busy = false;
		}
	}

	// Compare only the layers requested by both reads. Toggling labels can
	// intentionally add or drop names, even on the same revision.
	function playbackChanged(fresh, options) {
		const differs = key => JSON.stringify(index[key]) !== JSON.stringify(fresh[key]);
		return differs('parts') || differs('gaps') ||
			(index.tracks && fresh.tracks && mode.labels === options.labels && differs('tracks')) ||
			(index.paths && fresh.paths && differs('paths'));
	}

	function play() {
		if (busy) return;
		if (playing) return pause();
		const target = gap || ms === duration ? next?.[0] ?? index.parts[0][0] : ms;
		load(target, {run:true, options:{...mode, still:false}});
	}

	function seekKeys(event) {
		const delta = {ArrowLeft:-100, ArrowRight:100, ArrowDown:-100, ArrowUp:100, PageDown:-1000, PageUp:1000}[event.key];
		if (!delta) return;
		event.preventDefault();
		load(Math.max(0, Math.min(duration - 1, ms + delta)), {options:{...mode, still:false}});
	}
</script>

<section aria-label="Event recording">
	<div class="bar">
		<h3><Clapperboard size={18}/> Event recording</h3>
		<span>Silent · {time(visit.recording.review_at)} · {duration / 1000}s</span>
		{#if !expired}
			<button class="control" bind:this={toggle} aria-expanded={opened}
				onclick={() => opened ? close() : load()}>{opened ? 'Close recording' : 'Open recording'}</button>
		{/if}
	</div>
	{#if opened}
		<div class="stage">
			<div class="picture" class:concealed={busy || preview != null || part < 0 || ms === duration} style:max-width={ratio * 28 + 'rem'}>
				<video bind:this={video} muted playsinline disablepictureinpicture aria-label="Silent event recording"
					onended={ended} onerror={() => close('This recording could not be played. The sequence is still available.')}></video>
				{#if part >= 0 && !busy}
					<RecordingOverlay {mode} {current} {path}/>
				{/if}
			</div>
			{#if busy || preview != null || gap || ms === duration}
				<strong>{busy ? 'Checking recording…' : preview != null ? offset(preview) : ms === duration ? 'End of recording' : 'Video gap · ' + offset(gap[0]) + ' to ' + offset(gap[1])}</strong>
			{/if}
		</div>
		{#if index?.parts.length}
			<div class="bar playback">
				<button class="control apply" aria-disabled={busy} onclick={play}>
					{playing ? 'Pause' : next ? 'Play next part' : ms === duration || gap ? 'Replay' : 'Play'}
				</button>
				<input type="range" min="0" max={duration - 1} step="1" value={preview ?? ms}
					aria-label="Recording position" aria-valuetext={offset(preview ?? ms)} onkeydown={seekKeys}
					oninput={event => { pause(); preview = event.currentTarget.valueAsNumber; }}
					onpointercancel={() => preview = null}
					onchange={event => load(event.currentTarget.valueAsNumber, {options:{...mode, still:false}})}/>
				<span>{offset(preview ?? ms)} / {duration / 1000}s</span>
			</div>
			<div class="bar">
				<button class="control" aria-pressed={mode.still} aria-disabled={busy}
					onclick={() => !busy && load(mode.still ? ms : null, {options:{...mode, still:!mode.still}})}>
					<MapPin size={16}/> Path overview
				</button>
				{#if mode.still && path}
					<label>Recorded subject
						<select value={subject} onchange={event => load(null, {member:event.currentTarget.value})}>
							{#each index.paths as p}<option value={p.member_id}>{members.get(p.member_id).name}</option>{/each}
						</select>
					</label>
				{:else if !mode.still}
					{#each ['boxes','labels'] as option}
						<button class="control" aria-pressed={mode[option]} aria-disabled={busy}
							onclick={() => !busy && load(ms, {run:playing, options:{...mode, [option]:!mode[option]}})}>
							{option === 'boxes' ? 'Boxes' : 'Labels'}
						</button>
					{/each}
				{/if}
			</div>
			{#if path}
				<p>Squares mark starts. Arrows show direction. Breaks leave movement unknown.{path.simplified ? ' Simplified path.' : ''}</p>
				<details>
					<summary>Recorded path timeline</summary>
					<ol>
						{#each path.points as point, i}
							<li><button aria-current={ms === point.ms ? 'step' : undefined}
								onclick={() => load(point.ms)}>{position(path.points, i)}</button></li>
						{/each}
					</ol>
				</details>
			{:else if index.tracks && (!index.tracks.length || mode.still)}
				<p role="status">No matching measurements yet. You can play the clean video or read the sequence.</p>
			{:else if mode.labels && !busy}
				{#each current as sample}
					<p><strong><b>{sample.number} · </b>{sample.title}</strong>{sample.name ? ' · ' + sample.name : ''}{sample.detail ? ' · Possible ' + sample.detail : ''}
						· {Math.round(sample.score * 100)}% class confidence · {sample.measured / 1000}s measured in this segment</p>
				{/each}
			{/if}
			{#if index.gaps.length}<p>{index.gaps.length} video {index.gaps.length === 1 ? 'gap' : 'gaps'}. Playback pauses at missing video.</p>{/if}
		{:else if index}
			<p>No video available in this interval. Read the sequence below.</p>
		{/if}
	{/if}
	<p role="status">{message}</p>
</section>

<style>
	section { container-type:inline-size; margin-top:1rem; padding-block:.75rem; border-block:1px solid var(--edge); font-size:.92rem; }
	h3, .bar { display:flex; align-items:center; gap:.55rem; flex-wrap:wrap; }
	h3 { font-size:1.04rem; }
	p, span { color:var(--secondary); font-variant-numeric:tabular-nums; }
	p:not(:empty) { margin-top:.6rem; line-height:1.5; }
	.bar + .bar { margin-top:.4rem; }
	.bar > label { display:flex; flex-wrap:wrap; align-items:center; }
	label select { width:auto; max-width:100%; }
	.playback { margin-top:.55rem; }
	.playback input { flex:1 1 10rem; height:44px; }
	button.control { max-width:100%; }
	button.control[aria-pressed=true] { background:var(--selected); color:var(--accent); border-color:var(--violet); }
	.stage { margin-top:.75rem; background:var(--canvas); border-radius:10px; overflow:hidden; display:grid; place-items:center; min-height:7rem; }
	.picture, .stage strong { grid-area:1 / 1; }
	.stage strong { padding:.8rem; text-align:center; }
	.picture { width:100%; position:relative; }
	video { display:block; width:100%; }
	.concealed { visibility:hidden; }
	summary { color:var(--accent); padding:.8rem 0; cursor:pointer; }
	ol { padding-left:1.5rem; max-height:16rem; overflow:auto; }
	li button { text-align:left; min-height:44px; padding:.4rem; }
	li button[aria-current] { color:var(--accent); font-weight:700; }
	b { display:none; }
	@container (max-width:15rem) {
		b { display:inline; }
	}
</style>
