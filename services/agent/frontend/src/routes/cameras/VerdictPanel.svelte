<script>
	// Under the event's headline: who decided the verdict, "Why?" with the
	// facts it rests on, and the owner's answer to "Was this right?".
	import { ChevronDown, CircleAlert, Scale, SlidersHorizontal, ThumbsDown, ThumbsUp } from '$lib/icons';
	import { ChevronUp, RotateCcw } from '$lib/cameras/icons.js';
	import { LEVELS } from '$lib/cameras/format.js';
	import { accepts, answer, judge, opened, unanswer } from '$lib/cameras/event.svelte.js';
	import { clock, secondsOf } from '$lib/cameras/player.js';
	import { headingOf, identityOf, seconds, whereWords } from '$lib/cameras/subjects.js';
	import { decidedWords, homeClock, whyRows } from '$lib/cameras/words.js';
	import { worker } from '$lib/cameras/worker.svelte.js';
	import { whoWords } from '$lib/ui/words.js';

	let {
		event,
		subjects = [], // the main subjects, in the order of the cards
		hasZones = false // the camera has zones drawn now
	} = $props();

	let why = $state(false);

	const verdict = $derived(event.verdict);
	// An answer that was taken back leaves nothing to show.
	const feedback = $derived(event.feedback && (event.feedback.right != null || event.feedback.note) ? event.feedback : null);
	const busy = $derived(opened.busy === 'answer');
	const offset = $derived(event.video?.offset_ms ?? 0);
	const said = $derived(!feedback ? 'Was this right?' : feedback.right === true ? 'You said right' : feedback.right === false ? 'You said wrong' : 'You left a note');
	const tagged = $derived(event.analysis?.zones);
	const rows = $derived(whyRows(event, {
		subjects: subjects.map((subject) => ({
			id: subject.id,
			title: headingOf(subject),
			who: subject.label === 'person' ? whoWords(identityOf(subject), '', true).toLowerCase() : '',
			seconds: seconds(subject).toFixed(0),
			where: whereWords(subject, { hasZones, tagged: !!tagged, camera: worker.nameOf(event.camera) })
		})),
		zoneNames: (tagged?.areas ?? []).map((area) => area.name),
		zonesRevision: tagged?.revision ?? 0,
		clipClock: (ms) => clock(secondsOf(ms, offset))
	}));
	const Decider = $derived(!verdict?.level ? CircleAlert : verdict.by?.startsWith('rule') ? SlidersHorizontal : Scale);
	// Step 11: what the verdict should have been. Shown once the worker stores it.
	const should = $derived(feedback?.right === false && accepts('should') ? ['none', 'notable', 'concern'].filter((level) => level !== verdict?.level) : []);

	function save(e) {
		e.preventDefault();
		answer(event.id);
	}
</script>

{#if verdict}
	<div class="judged">
		<span class="by"><Decider size={16} aria-hidden="true" /><span>{decidedWords(event)}</span></span>
		<button class="btn quiet sm" aria-expanded={why} aria-controls="verdict-why" onclick={() => (why = !why)}>
			Why?{#if why}<ChevronUp aria-hidden="true" />{:else}<ChevronDown aria-hidden="true" />{/if}
		</button>
		<span class="ask">
			{#if verdict.level}
				<span>{said}</span>
				<button class="btn sm" aria-pressed={feedback?.right === true} title="Right (r)" disabled={busy} onclick={() => answer(event.id, true)}><ThumbsUp aria-hidden="true" />Right</button>
				<button class="btn sm" aria-pressed={feedback?.right === false} title="Wrong (w)" disabled={busy} onclick={() => answer(event.id, false)}><ThumbsDown aria-hidden="true" />Wrong</button>
			{:else}
				<button class="btn sm primary" disabled={opened.busy === 'judge'} onclick={() => judge(event.id)}><RotateCcw aria-hidden="true" />Judge again</button>
			{/if}
		</span>
	</div>

	{#if feedback && verdict.level}
		<form class="said" onsubmit={save}>
			{#if should.length}
				<div class="opts">
					<span id="verdict-should">It should have been</span>
					<div class="seg" role="group" aria-labelledby="verdict-should">
						{#each should as level (level)}
							<button type="button" aria-pressed={feedback.should === level} disabled={busy} onclick={() => answer(event.id, false, level)}>{LEVELS[level]}</button>
						{/each}
					</div>
				</div>
			{/if}
			<div class="opts">
				<input class="field" type="text" maxlength="300" placeholder="Why? Optional, used to tune the verdicts" aria-label="Note on this verdict" bind:value={opened.said} />
				<button class="btn sm primary" type="submit" disabled={busy}>Save</button>
				<button class="btn sm quiet" type="button" disabled={busy} onclick={() => unanswer(event.id)}>Remove my answer</button>
			</div>
			{#if feedback.at}<p class="meta">Saved at {homeClock(feedback.at, event)}. Your answer is kept with the event and changes nothing else.</p>{/if}
		</form>
	{/if}

	{#if why}
		<div class="why" id="verdict-why">
			<dl>
				{#each rows as [label, text], i (i)}
					<dt>{label}</dt><dd>{text}</dd>
				{/each}
				<dt>Household notes</dt>
				<dd>{verdict.notes_revision ? `Revision ${verdict.notes_revision}` : 'None were written when this was judged'} · <a href="/cameras/settings">Edit the notes</a></dd>
			</dl>
			{#if verdict.level}
				<div class="foot">
					<button class="btn sm" disabled={opened.busy === 'judge'} onclick={() => judge(event.id)}><RotateCcw aria-hidden="true" />Judge again</button>
					<span>Uses the stored report and the current notes. Takes a few seconds.</span>
				</div>
			{/if}
		</div>
	{/if}
{:else if worker.health?.verdict?.enabled && event.analysis}
	<div class="judged">
		<span class="by"><CircleAlert size={16} aria-hidden="true" /><span>Not judged yet</span></span>
		<span class="ask"><button class="btn sm primary" disabled={opened.busy === 'judge'} onclick={() => judge(event.id)}>Judge this event</button></span>
	</div>
{/if}

<style>
	.judged { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; padding: 0 16px 12px 18px; font-size: 13px; color: var(--secondary); }
	.by { color: var(--muted); display: flex; align-items: center; gap: 7px; min-width: 0; }
	.by :global(svg) { flex: none; }
	.ask { margin-left: auto; display: flex; align-items: center; gap: 7px; color: var(--muted); }
	.said { margin: 0 18px 12px; padding: 12px; border-radius: 12px; background: var(--surface); border: 1px solid var(--selected-edge); display: grid; gap: 10px; font-size: 13px; color: var(--secondary); }
	.opts { display: flex; flex-wrap: wrap; gap: 6px 8px; align-items: center; }
	.opts input { flex: 1 1 200px; min-width: 0; }
	.said .meta { margin: -2px 0 0; }
	.why { margin: 0 18px 12px; border-radius: 12px; border: 1px solid var(--edge); background: var(--surface); overflow: hidden; }
	dl { display: grid; grid-template-columns: minmax(96px, auto) minmax(0, 1fr); font-size: 13px; line-height: 1.45; margin: 0; }
	dt, dd { padding: 8px 12px; border-top: 1px solid var(--edge); margin: 0; }
	dt { color: var(--muted); }
	dd { color: var(--text); }
	dl > :nth-child(-n + 2) { border-top: 0; }
	dd a { color: var(--accent); }
	dd a:hover { text-decoration: underline; }
	.foot { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 8px 12px; border-top: 1px solid var(--edge); font-size: 12.5px; color: var(--muted); }
	@container event (max-width: 559px) {
		.judged { padding: 0 14px 12px; }
		.ask { margin-left: 0; width: 100%; }
		.ask > span { margin-right: auto; }
		.said, .why { margin-inline: 14px; }
		/* The player comes first on a phone: the saved answer is kept short. */
		.said { padding: 10px; gap: 6px; }
		.said .meta { display: none; }
		dl { grid-template-columns: minmax(84px, 34%) minmax(0, 1fr); }
	}
</style>
