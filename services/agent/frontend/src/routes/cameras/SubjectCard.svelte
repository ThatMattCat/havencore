<script>
	// One subject of an event as a card: what it is and how that is known,
	// where it was, the parts it was seen in, and its saved faces with "Who is
	// this?". Scores and other internals are behind "Details". Each correction
	// sits next to what it corrects: "Yes, NAME" and "Not NAME" under Who, "Not
	// a cat" with what it was under Kind. A correction is the owner's word on
	// this event; it shows what the analysis had found and can be removed.
	import { tick } from 'svelte';
	import { Box, Car, Check, ChevronRight, LocateFixed, PawPrint, Play, Shapes, UserRound, UserRoundCheck, X } from '$lib/icons';
	import IdentityChip from '$lib/ui/IdentityChip.svelte';
	import { media } from '$lib/cameras/api.js';
	import { accepts, animals, correct, opened, uncorrect } from '$lib/cameras/event.svelte.js';
	import { clock, secondsOf } from '$lib/cameras/player.js';
	import {
		correctionOf, detailRows, facesWords, gapAt, headingOf, identityOf, kindWords, namedByOwner, partsWords, saidWords, seconds,
		speciesShown, startOf, wasWords, whereWords, whoWords
	} from '$lib/cameras/subjects.js';
	import { idClock } from '$lib/cameras/words.js';
	import NameFace from './NameFace.svelte';

	let {
		subject,
		event, // the open event's report
		camera = '', // its camera's name
		hasZones = false, // the camera has zones drawn now
		deciding = false, // the verdict rests on this subject
		chosen = false, // the player follows it
		lit = false, // its box, path and lane are highlighted
		playable = true, // the event has a clip to show it in
		onshow, // (id, moment?) => follow it in the player from there
		onfollow, // (id) => open a linked event
		onlit // (id | '', how) => highlight it: 'hover', 'focus' or 'tap'
	} = $props();

	let naming = $state(false);
	// `object` is what the owner said is no animal: it has no kind's icon or colour.
	const icons = { person: UserRound, vehicle: Car, animal: PawPrint, object: Box };
	const Icon = $derived(icons[subject.label] ?? UserRound);
	const heading = $derived(headingOf(subject));
	const who = $derived(identityOf(subject));
	const offset = $derived(event.video?.offset_ms ?? 0);
	const at = (moment) => clock(secondsOf(moment, offset));
	const first = $derived(startOf(subject));
	const kind = $derived(kindWords(subject));
	const parts = $derived(partsWords(subject));
	const name = $derived(subject.name ?? subject.carried?.name ?? '');
	const busy = $derived(opened.busy === 'correct');
	const article = (word) => (/^[aeiou]/i.test(word) ? 'an' : 'a');

	// The owner's corrections of this subject, where there are any.
	const saidWho = $derived(correctionOf(subject, 'identity'));
	const saidKind = $derived(correctionOf(subject, 'species'));
	// "Not a cat": the species shown, or the detector's guess. '' when the analysis named none.
	const called = $derived(speciesShown(subject));
	const canKind = $derived(subject.label === 'animal' && !saidKind && accepts('species'));
	const NOT_AN_ANIMAL = 'none';
	let picking = $state(false);
	let pick = $state('');
	let picker = $state();
	const choices = $derived(animals().filter((animal) => animal !== subject.species?.name));

	async function askKind() {
		pick = '';
		picking = true;
		await tick();
		picker?.focus();
	}

	// Closing the choice returns the focus to the button that opened it.
	let opener = $state();
	async function closeKind() {
		picking = false;
		await tick();
		opener?.focus();
	}

	// Esc in the open choice, on any of its controls, closes only the choice
	// (the form has its own keys: lib/ui/keys.js).
	function formKeys(e) {
		if (e.key !== 'Escape') return;
		e.preventDefault();
		e.stopPropagation();
		closeKind();
	}

	async function sayKind(e) {
		e.preventDefault();
		const body = { ...(called ? { wrong: true } : {}), ...(pick ? { species: pick } : {}) };
		const wrong = called ? `not ${article(called)} ${called}` : '';
		const done = pick === NOT_AN_ANIMAL ? 'Noted: this is not an animal.'
			: pick ? `Noted: this is ${article(pick)} ${pick}${wrong && pick !== called ? `, ${wrong}` : ''}.`
			: `Noted: this is ${wrong}.`;
		if (await correct(event.id, subject.id, 'species', body, done)) picking = false;
	}
</script>

<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
<article
	class="subject" data-subject={subject.id} data-sel={chosen || null} data-lit={lit || null} aria-label={heading}
	style:--kind="var(--kind-{subject.label}, var(--muted))"
	onpointerenter={(e) => e.pointerType === 'mouse' && onlit?.(subject.id, 'hover')} onpointerleave={() => onlit?.('', 'hover')}
	onfocusin={() => onlit?.(subject.id, 'focus')} onfocusout={() => onlit?.('', 'focus')}
	onclick={() => onlit?.(subject.id, 'tap')}
>
	<header>
		<span class="avatar"><Icon aria-hidden="true" /></span>
		<div class="id">
			<h4>
				{heading}
				{#if namedByOwner(subject)}<span class="mine">Named by you</span>
				{:else}
					{#if who}<IdentityChip {who} bare />{/if}
					{#if saidWho || saidKind}<span class="mine">Corrected by you</span>{/if}
				{/if}
			</h4>
			<small class="num">
				{deciding ? 'Decided the verdict · ' : ''}{first === undefined ? 'never clearly in view' : `first seen ${at(first)}`} · {seconds(subject).toFixed(0)} s in view
			</small>
		</div>
		{#if playable}
			<button class="btn sm" aria-pressed={chosen} disabled={first === undefined} onclick={() => onshow(subject.id)}>
				<LocateFixed aria-hidden="true" />{first === undefined ? 'Show' : `Show from ${at(first)}`}
			</button>
		{/if}
	</header>

	<div class="cols">
		{#if subject.label === 'person'}
			<section>
				<h5>Who</h5>
				<p>{whoWords(subject)}</p>
				{#if subject.faces.length}
					<div class="faces">
						{#each subject.faces as face, i (face.file)}
							<img src={media.face(event.id, face.file)} alt="Saved face picture {i + 1}" loading="lazy" />
						{/each}
						<small>{facesWords(subject)}</small>
					</div>
				{/if}
				<div class="fix">
					{#if subject.faces.length}
						<button class="btn sm" class:primary={who !== 'recognised'} onclick={() => (naming = true)}><UserRoundCheck aria-hidden="true" />Who is this?</button>
					{/if}
					{#if who === 'carried'}
						<button class="btn sm" onclick={() => onfollow(subject.carried.event)}>Open the event at {idClock(subject.carried.event)}</button>
					{/if}
					<!-- Only with a worker that stores them, and one correction at a time. -->
					{#if name && !saidWho && accepts('identity')}
						<button class="btn sm" disabled={busy} onclick={() => correct(event.id, subject.id, 'identity', { confirm: true }, `Noted: this is ${name}.`)}><Check aria-hidden="true" />Yes, {name}</button>
						<button class="btn sm" disabled={busy} onclick={() => correct(event.id, subject.id, 'identity', { name: null }, `Noted: this is not ${name}.`)}><X aria-hidden="true" />Not {name}</button>
					{/if}
				</div>
				{#if saidWho}
					<div class="said" data-corrected="identity">
						<p><b>{saidWords(subject, 'identity')}</b> {wasWords(subject, 'identity')}</p>
						<button class="btn sm quiet" disabled={busy} onclick={() => uncorrect(event.id, subject.id, 'identity')}>Remove my correction</button>
					</div>
				{/if}
				{#if saidWho || (name && accepts('identity'))}
					<p class="hint">Your word is kept with this event and never teaches recognition. To teach it, use “Who is this?”.</p>
				{/if}
			</section>
		{/if}
		{#if kind || saidKind || canKind}
			<section>
				<h5>Kind</h5>
				{#if kind}<p>{kind}</p>{:else if !saidKind}<p>The analysis named no species.</p>{/if}
				{#if saidKind}
					<div class="said" data-corrected="species">
						<p><b>{saidWords(subject, 'species')}</b> {wasWords(subject, 'species')}</p>
						<button class="btn sm quiet" disabled={busy} onclick={() => uncorrect(event.id, subject.id, 'species')}>Remove my correction</button>
					</div>
				{:else if canKind && !picking}
					<div class="fix">
						<button class="btn sm" aria-expanded="false" disabled={busy} bind:this={opener} onclick={askKind}>
							{#if called}<X aria-hidden="true" />Not {article(called)} {called}{:else}Say what it is{/if}
						</button>
					</div>
				{:else if canKind}
					<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
					<form class="species" data-keys="own" onsubmit={sayKind} onkeydown={formKeys}>
						<label for="kind-{subject.id}">{called ? `Not ${article(called)} ${called}. What was it?` : 'What is it?'}</label>
						<div class="fix">
							<select class="field" id="kind-{subject.id}" bind:this={picker} bind:value={pick}>
								<option value="">{called ? 'I do not know' : 'Choose one'}</option>
								{#each choices as animal (animal)}<option value={animal}>{animal[0].toUpperCase() + animal.slice(1)}</option>{/each}
								<option value={NOT_AN_ANIMAL}>Not an animal</option>
							</select>
							<button class="btn sm primary" type="submit" disabled={busy || (!called && !pick)}>Save</button>
							<button class="btn sm quiet" type="button" onclick={() => closeKind()}>Cancel</button>
						</div>
					</form>
				{/if}
			</section>
		{/if}
		<section>
			<h5>Where</h5>
			<p>{whereWords(subject, { hasZones, tagged: !!event.analysis?.zones, camera })}</p>
			<div class="fix">
				<a class="btn sm" class:primary={!hasZones} href="/cameras/zones?cam={encodeURIComponent(event.camera)}&from={event.id}"><Shapes aria-hidden="true" />{hasZones ? 'Wrong? Fix the zones' : 'Draw zones for this camera'}</a>
			</div>
		</section>
		{#if parts}
			<section>
				<h5>Parts</h5>
				<p>{parts}</p>
				<ul class="joins">
					{#each subject.joins as join (join.from + join.to)}
						{@const gap = gapAt(subject, join)}
						<li>
							{#if playable && gap !== undefined}
								<button class="btn sm num" aria-label="Play the gap at {at(gap)}" title="Play from just before this gap" onclick={() => onshow(subject.id, gap - 2000)}><Play aria-hidden="true" />{at(gap)}</button>
							{/if}
							<span>{join.why}</span>
						</li>
					{/each}
				</ul>
			</section>
		{/if}
	</div>

	<details class="inside">
		<summary><ChevronRight size={14} aria-hidden="true" />Details</summary>
		<dl>
			{#each detailRows(subject, offset) as [label, text], i (i)}
				<dt>{label}</dt><dd class="num">{text}</dd>
			{/each}
		</dl>
	</details>
</article>

{#if naming}
	<NameFace event={event.id} faces={subject.faces} onclose={() => (naming = false)} />
{/if}

<style>
	.subject { border: 1px solid var(--edge); border-radius: var(--radius-card); background: var(--surface); min-width: 0; transition: border-color .16s, box-shadow .16s; }
	.subject[data-lit] { border-color: color-mix(in srgb, var(--kind) 55%, var(--edge)); }
	.subject[data-sel] { border-color: var(--selected-edge); box-shadow: 0 0 0 1px var(--selected-edge); }
	header { display: flex; gap: 12px; align-items: center; padding: 12px 12px 12px 14px; }
	.avatar { width: 42px; height: 42px; border-radius: 13px; display: grid; place-items: center; flex: none; color: var(--kind); background: color-mix(in srgb, var(--kind) 14%, transparent); }
	.avatar :global(svg) { width: 21px; height: 21px; }
	.id { min-width: 0; }
	h4 { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; font-size: 15px; font-weight: 620; letter-spacing: -.012em; line-height: 1.3; color: var(--heading); }
	header small { display: block; font-size: 12.5px; color: var(--muted); margin-top: 3px; }
	header .btn { margin-left: auto; flex: none; }
	.cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px 26px; padding: 12px 14px 14px; border-top: 1px solid var(--edge); }
	h5 { font-size: 12px; font-weight: 560; color: var(--muted); margin-bottom: 4px; }
	.cols p { font-size: 13px; line-height: 1.45; color: var(--text); text-wrap: pretty; }
	.fix { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 9px; }
	.fix:empty { display: none; }
	.mine { font-size: 11px; font-weight: 580; letter-spacing: 0; color: var(--accent); background: var(--selected); border: 1px solid var(--selected-edge); border-radius: 999px; padding: 1px 8px; white-space: nowrap; }
	.said { margin-top: 9px; padding: 9px 10px; border-radius: 10px; background: var(--selected); border: 1px solid var(--selected-edge); display: grid; gap: 7px; justify-items: start; }
	.said p { color: var(--secondary); }
	.said b { color: var(--heading); font-weight: 620; }
	.cols p.hint { font-size: 12px; color: var(--muted); margin-top: 8px; }
	.species { margin-top: 9px; display: grid; gap: 2px; font-size: 13px; color: var(--secondary); }
	.species .fix { align-items: center; margin-top: 6px; }
	.species select { flex: 1 1 150px; min-width: 0; }
	.faces { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 8px; }
	.faces img { width: 56px; height: 56px; border-radius: 10px; object-fit: cover; background: linear-gradient(160deg, #2c3250, #22263a); box-shadow: inset 0 0 0 1px #ffffff16; flex: none; }
	.faces small { font-size: 12px; color: var(--muted); margin-left: 4px; }
	.joins { list-style: none; padding: 0; margin: 8px 0 0; display: grid; gap: 7px; }
	.joins li { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 9px; align-items: start; font-size: 12.5px; line-height: 1.45; color: var(--secondary); }
	.joins li > span:only-child { grid-column: 1 / -1; }
	.joins .btn :global(svg) { width: 12px; height: 12px; fill: currentColor; }
	.inside { border-top: 1px solid var(--edge); font-size: 12.5px; color: var(--secondary); }
	summary { cursor: pointer; padding: 9px 14px; color: var(--muted); font-weight: 540; list-style: none; display: flex; align-items: center; gap: 7px; border-radius: 0 0 var(--radius-card) var(--radius-card); }
	summary::-webkit-details-marker { display: none; }
	summary:hover { color: var(--heading); }
	.inside[open] summary :global(svg) { transform: rotate(90deg); }
	dl { display: grid; grid-template-columns: minmax(96px, auto) minmax(0, 1fr); gap: 5px 16px; margin: 0; padding: 0 14px 12px; }
	dt { color: var(--muted); }
	dd { margin: 0; color: var(--secondary); }
	/* A touch screen of any width: "Details" and the species choice are 44 px, as on a phone. */
	@media (hover: none) and (pointer: coarse) {
		summary { min-height: 44px; }
		.species select { min-height: 44px; }
	}
	@container event (max-width: 559px) {
		header { flex-wrap: wrap; }
		header .btn { margin-left: 54px; }
		summary { min-height: 44px; }
		.species select { min-height: 44px; }
		dl { grid-template-columns: minmax(0, 1fr); gap: 0; }
		dd { margin-bottom: 6px; }
	}
</style>
