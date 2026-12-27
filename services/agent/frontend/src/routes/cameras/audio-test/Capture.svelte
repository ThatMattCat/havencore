<script>
	// One capture of the sound test: its clip with sound, what was heard and
	// what the model took it for, the owner's mark and note, and Delete. A
	// new answer from the worker changes the words here and never the player.
	// What is typed in the note belongs to this row until "Save note".
	import { untrack } from 'svelte';
	import { Play, ThumbsDown, ThumbsUp, Trash2 } from '$lib/icons';
	import { media } from '$lib/cameras/api.js';
	import { NOTE_MAX, clipWords, detectionsOf, heardOf, markOf, nameOf, whenOf } from '$lib/cameras/sound.js';

	let {
		capture,
		busy = false, // this capture is being changed
		onmark, // (capture, 'right' | 'wrong' | null)
		onnote, // (capture, text)
		ondelete // (capture)
	} = $props();

	const camera = $derived(capture.camera_name || capture.camera);
	const when = $derived(whenOf(capture));
	const heard = $derived(heardOf(capture));
	const detections = $derived(detectionsOf(capture));
	const mark = $derived(markOf(capture));
	const said = $derived(mark === 'right' ? 'You said right' : mark === 'wrong' ? 'You said wrong' : 'Was this right?');
	const ratio = $derived(capture.clip?.size?.[0] > 0 && capture.clip.size[1] > 0 ? capture.clip.size[0] / capture.clip.size[1] : 16 / 9);

	// --- The clip ---
	let video = $state();
	let broken = $state(false);

	/** Play from `seconds` into the clip. Nothing of the clip is read before the first press. */
	function jump(seconds) {
		if (!video) return;
		const seek = () => { video.currentTime = seconds; };
		if (video.readyState >= 1) seek();
		else video.addEventListener('loadedmetadata', seek, { once: true });
		video.play()?.catch(() => {});
	}

	// --- The note ---
	let from = $state(null); // the stored note the typed text started from
	let draft = $state('');
	$effect(() => {
		const stored = capture.note ?? '';
		untrack(() => {
			if (stored === from) return;
			// The stored note changed. Text that was typed and not saved stays.
			if (draft === (from ?? '')) draft = stored;
			from = stored;
		});
	});
	const dirty = $derived(draft.trim() !== (from ?? ''));

	function save(event) {
		event.preventDefault();
		if (dirty && !busy) onnote(capture, draft.trim());
	}
</script>

<li class="capture" data-capture={capture.id} aria-busy={busy}>
	<div class="clip" style:--ratio={ratio}>
		<!-- svelte-ignore a11y_media_has_caption -->
		<video
			bind:this={video} controls preload="none" playsinline
			src={media.heardClip(capture.id)} poster={capture.thumb ? media.heardThumb(capture.id) : undefined}
			aria-label={`Clip of ${nameOf(capture)}`} onerror={() => (broken = true)}
		></video>
	</div>
	<div class="about">
		<div class="head">
			<h3>{camera} <span class="when num">{when}</span></h3>
			<span class="ask" role="group" aria-label={`Was ${nameOf(capture)} right?`}>
				<span>{said}</span>
				<button class="btn sm" aria-pressed={mark === 'right'} title={mark === 'right' ? 'Press again to clear the mark' : 'The sound was what it says'} disabled={busy} onclick={() => onmark(capture, mark === 'right' ? null : 'right')}><ThumbsUp aria-hidden="true" />Right</button>
				<button class="btn sm" aria-pressed={mark === 'wrong'} title={mark === 'wrong' ? 'Press again to clear the mark' : 'The sound was something else'} disabled={busy} onclick={() => onmark(capture, mark === 'wrong' ? null : 'wrong')}><ThumbsDown aria-hidden="true" />Wrong</button>
				<button class="btn sm danger" aria-label={`Delete ${nameOf(capture)}`} disabled={busy} onclick={() => ondelete(capture)}><Trash2 aria-hidden="true" />Delete</button>
			</span>
		</div>
		<p class="heard">
			{#each heard as sound (sound.name)}<span class="tag">{sound.text}</span>{/each}
			<span class="meta">{clipWords(capture)}</span>
		</p>
		{#if capture.clip && capture.clip.audio_track == null}<p class="meta"><span class="warn">This clip was saved without its sound.</span></p>{/if}
		{#if broken}<p class="meta" role="alert"><span class="warn">The clip could not be played.</span></p>{/if}
		<ol class="detections" aria-label="What was heard, and when in the clip">
			{#each detections as found (found.key)}
				<li>
					<button class="btn sm num" title={`Play from ${Math.round(found.seek)} s into the clip`} aria-label={`Play from just before ${found.heard} at ${found.at}`} onclick={() => jump(found.seek)}><Play aria-hidden="true" />{found.at}</button>
					<span class="what">
						<span><strong>{found.heard}</strong>{found.level ? ` · ${found.level}` : ''}{#if found.interference}{' · '}<span class="warn">Interference: {found.interference}</span>{/if}</span>
						{#if found.guesses.length}<small>Best guesses: {found.guesses.join(', ')}</small>{/if}
					</span>
				</li>
			{/each}
		</ol>
		<form class="note" onsubmit={save}>
			<input class="field" type="text" maxlength={NOTE_MAX} placeholder="Note, optional: what it really was" aria-label={`Note on ${nameOf(capture)}`} bind:value={draft} />
			<button class="btn sm" disabled={!dirty || busy}>Save note</button>
		</form>
	</div>
</li>

<style>
	.capture { display: grid; grid-template-columns: minmax(0, 380px) minmax(0, 1fr); align-items: start; gap: 12px 18px; padding-block: 16px; min-width: 0; }
	.capture + :global(.capture) { border-top: 1px solid var(--edge); }
	.clip { position: relative; border-radius: 12px; overflow: hidden; background: #04050a; }
	.clip::after { content: ''; position: absolute; inset: 0; border-radius: inherit; box-shadow: inset 0 0 0 1px #ffffff17; pointer-events: none; }
	/* A very wide picture is a strip: the player is never lower than its own controls need. */
	video { display: block; width: 100%; aspect-ratio: var(--ratio); min-height: 150px; max-height: 70vh; background: #04050a; }
	.about { display: grid; gap: 10px; min-width: 0; }
	.head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; }
	h3 { font-size: 14px; font-weight: 630; color: var(--heading); margin-right: auto; }
	.when { font-weight: 500; color: var(--secondary); margin-left: 6px; }
	.ask { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; font-size: 13px; color: var(--muted); }
	.heard { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; }
	.heard .tag { font-size: 12px; color: var(--heading); }
	.detections { list-style: none; display: grid; gap: 8px; }
	.detections li { display: flex; align-items: flex-start; gap: 10px; min-width: 0; }
	.detections .btn { flex: none; }
	.what { display: grid; gap: 2px; min-width: 0; font-size: 13px; line-height: 1.45; color: var(--secondary); padding-top: 5px; }
	.what strong { color: var(--heading); font-weight: 620; }
	.what small { font-size: 12.5px; color: var(--muted); }
	.note { display: flex; flex-wrap: wrap; gap: 8px; }
	.note input { flex: 1 1 220px; min-width: 0; }
	@container captures (max-width: 760px) {
		.capture { grid-template-columns: minmax(0, 1fr); }
	}
	@media (hover: none) and (pointer: coarse) {
		.what { padding-top: 12px; }
	}
	@media (max-width: 640px) {
		.what { padding-top: 12px; }
		/* 16 px, or an iPhone zooms the page when the field is tapped. */
		.note input.field[type=text] { font-size: 16px; }
	}
</style>
