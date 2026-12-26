<script>
	// One event in the list: a full row with its small picture, verdict and
	// sentence, or one line for a quiet event. The link opens it; the checkbox
	// beside it is a control of its own.
	import { CloudOff, Link2, Moon, Trash2 } from '$lib/icons';
	import IdentityChip from '$lib/ui/IdentityChip.svelte';
	import KindChip from '$lib/ui/KindChip.svelte';
	import Pick from '$lib/ui/Pick.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import VerdictBadge from '$lib/ui/VerdictBadge.svelte';
	import { media } from '$lib/cameras/api.js';
	import { isNight, kindsOf, lengthWords, levelFor, many, ownerLevel, placeOf, quietWords, saidOf, sentenceOf, timeOf, whoOf } from '$lib/cameras/list.js';
	import { worker } from '$lib/cameras/worker.svelte.js';

	let {
		event,
		href,
		quiet = false, // one line
		open = false,
		picked = false,
		link = '', // its place in a visit: s, m, e
		flaw = '', // why the last action left it as it was
		bare = false, // no checkbox: nothing is being selected on a narrow screen
		taps = false, // a tap selects instead of opening, while selecting on a touch screen
		onpick, // (id, shift) => select it
		ondelete, // (event) => ask to delete it
		onhold // (id) => a long press on a touch screen
	} = $props();

	const HOLD_MS = 500;

	const time = $derived(timeOf(event.id));
	const camera = $derived(worker.nameOf(event.camera));
	const level = $derived(levelFor(event));
	const kinds = $derived(kindsOf(event));
	const who = $derived(whoOf(event));
	const away = $derived(event.available === false);
	const place = $derived(placeOf(event));
	const shows = $derived(event.thumbs?.shows === 'subject' ? event.thumbs : null);
	// What the owner said: an answer, a correction of a subject, or the level itself.
	const said = $derived(saidOf(event));
	const mine = $derived(ownerLevel(event));
	const locked = $derived(event.state === 'recording' ? 'it is being recorded' : away ? 'the share is unavailable' : '');

	const pct = (value) => `${Math.max(0, Math.min(1, value)) * 100}%`;

	// A long press starts selecting on a touch screen. The click that ends it
	// must not open the event.
	let timer;
	let held = false;
	function down(e) {
		held = false;
		if (e.pointerType !== 'touch' || !onhold) return;
		timer = setTimeout(() => {
			held = true;
			onhold(event.id);
		}, HOLD_MS);
	}
	const up = () => clearTimeout(timer);
	function click(e) {
		if (!held && !taps) return;
		e.preventDefault();
		if (held) e.stopPropagation();
		else onpick(event.id, e.shiftKey);
		held = false;
	}
</script>

<li class="row" class:quiet class:bare data-level={level || null} data-picked={picked ? '' : null} data-open={open ? '' : null} data-link={link || null}>
	{#if !bare}<Pick checked={picked} label={`Select the ${time} ${camera} event`} onchange={(_, shift) => onpick(event.id, shift)} />{/if}
	<a
		class="row-main" data-event={event.id} data-stop={event.id} {href} aria-current={open ? 'true' : undefined} data-sveltekit-noscroll
		onpointerdown={down} onpointerup={up} onpointercancel={up} onpointermove={up} onclick={click}
		oncontextmenu={(e) => { if (held) e.preventDefault(); }}
	>
		<span class="thumb" class:dim={away}>
			<img
				src={media.small(event)} srcset={event.thumbs?.v ? `${media.small(event, 2)} 2x` : undefined}
				alt="" loading="lazy" decoding="async" width="104" height="58"
			/>
			{#if shows?.box && !quiet}
				<i class="box" data-kind={shows.label} style:left={pct(shows.box[0])} style:top={pct(shows.box[1])} style:width={pct(shows.box[2] - shows.box[0])} style:height={pct(shows.box[3] - shows.box[1])}></i>
			{/if}
			{#if away}<span class="flag"><CloudOff aria-hidden="true" /></span>{/if}
		</span>
		<span class="row-text">
			<span class="l1">
				<time>{time}</time>
				<span class="cam">{camera}</span>
				{#if isNight(event)}<Moon aria-label="At night" />{/if}
				{#if link}<span class="visit"><Link2 aria-hidden="true" />Visit</span>{/if}
				{#if quiet}
					<span class="sum">{quietWords(event)}</span>
					<span class="end">{lengthWords(event.duration_ms)}</span>
				{:else}
					<span class="end">
						{#if event.state === 'recording'}<StatusPill tone="live">Recording</StatusPill>
						{:else if event.state === 'recorded'}<StatusPill tone="busy">Analysing</StatusPill>
						{:else if mine}<span class="mine" title={mine.words}><small>Your answer</small><VerdictBadge {level} /><span class="unseen">{mine.words}</span></span>
						{:else if level && level !== 'none'}<VerdictBadge {level} />{/if}
					</span>
				{/if}
			</span>
			{#if !quiet}
				<span class="reason">{sentenceOf(event)}</span>
				<span class="l2">
					{#if who}<IdentityChip {who} name={event.names?.join(', ') ?? ''} />{/if}
					{#if kinds.animal}<KindChip kind="animal" text={many(kinds.animal, 'animal')} />{/if}
					{#if kinds.vehicle}<KindChip kind="vehicle" text={many(kinds.vehicle, 'vehicle')} />{/if}
					<span>{[place, event.state === 'recording' ? '' : lengthWords(event.duration_ms), said].filter(Boolean).join(' · ')}</span>
				</span>
			{/if}
			{#if away}<span class="note">On the share, which is unavailable</span>{/if}
			{#if flaw}<span class="note bad">{flaw}</span>{/if}
		</span>
	</a>
	{#if ondelete}
		<span class="acts">
			<button
				type="button" aria-label={`Delete the ${time} ${camera} event`} title={locked ? `Cannot be deleted: ${locked}` : 'Delete'}
				disabled={!!locked} onclick={() => ondelete(event)}
			><Trash2 aria-hidden="true" /></button>
		</span>
	{/if}
</li>

<style>
	.row { position: relative; display: grid; grid-template-columns: 30px minmax(0, 1fr); align-items: center; border-radius: 12px; border: 1px solid transparent; margin-top: 2px; touch-action: pan-y; content-visibility: auto; contain-intrinsic-size: auto 98px; scroll-margin: 46px 0 8px; }
	.row.quiet { contain-intrinsic-size: auto 48px; }
	.row:hover { background: #b4b6ff0a; }
	.row[data-picked] { background: #6955d91f; }
	.row[data-open] { background: var(--selected); border-color: var(--selected-edge); }
	.row-main { display: grid; grid-template-columns: 104px minmax(0, 1fr); gap: 12px; align-items: center; padding: 9px 10px 9px 4px; border-radius: 11px; min-width: 0; color: inherit; -webkit-touch-callout: none; }
	.row-main:focus-visible { outline-offset: -2px; }
	.row.bare { grid-template-columns: minmax(0, 1fr); }
	.row.bare .row-main { padding-left: 8px; }
	.row-text { display: block; min-width: 0; }
	.thumb { position: relative; display: block; width: 104px; aspect-ratio: 16 / 9; border-radius: 9px; overflow: hidden; background: #090b12; flex: none; }
	.thumb img { position: absolute; inset: 0; display: block; width: 100%; height: 100%; object-fit: cover; }
	.thumb::after { content: ''; position: absolute; inset: 0; border-radius: inherit; box-shadow: inset 0 0 0 1px #ffffff1c; }
	.thumb .box { position: absolute; border: 1.5px solid var(--kind-person); border-radius: 3px; box-shadow: 0 0 0 1px #0a0c1480; }
	.thumb .box[data-kind=vehicle] { border-color: var(--kind-vehicle); }
	.thumb .box[data-kind=animal] { border-color: var(--kind-animal); }
	/* Something the owner said is no animal: none of the three kinds' colours. */
	.thumb .box[data-kind=object] { border-color: #d5d9e6; }
	.thumb .flag { position: absolute; left: 4px; bottom: 4px; display: flex; align-items: center; height: 17px; padding: 0 5px; border-radius: 5px; background: #0a0c14d9; color: var(--amber); }
	.thumb .flag :global(svg) { width: 11px; height: 11px; }
	.thumb.dim img, .thumb.dim .box { opacity: .4; }
	.l1 { display: flex; align-items: center; gap: 8px; min-width: 0; white-space: nowrap; min-height: 22px; }
	.l1 time { font-size: 14px; font-weight: 630; color: var(--heading); font-variant-numeric: tabular-nums; letter-spacing: -.01em; }
	.l1 .cam { font-size: 13px; color: var(--secondary); overflow: hidden; text-overflow: ellipsis; }
	.l1 > :global(svg) { width: 12px; height: 12px; color: var(--muted); flex: none; }
	/* The level is the owner's: the badge with "Your answer", also for "No concern". The verdict's own level is in the title. */
	.mine { display: inline-flex; align-items: center; gap: 6px; }
	.mine small { font-size: 11px; font-weight: 560; color: var(--accent); }
	.unseen { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
	.l1 .end { margin-left: auto; display: flex; align-items: center; gap: 6px; flex: none; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
	.reason { display: -webkit-box; -webkit-line-clamp: 2; line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; margin-top: 3px; font-size: 13px; line-height: 1.4; color: var(--text); text-wrap: pretty; }
	.row[data-level=none] .reason, .row:not([data-level]) .reason { color: var(--secondary); }
	.l2 { display: flex; flex-wrap: wrap; gap: 5px 6px; margin-top: 6px; align-items: center; min-width: 0; font-size: 12px; color: var(--muted); }
	.l2:empty { display: none; }
	.visit { display: inline-flex; align-items: center; gap: 4px; font-size: 11px; font-weight: 560; color: var(--blue); flex: none; }
	.visit :global(svg) { width: 12px; height: 12px; }
	.note { display: block; margin-top: 4px; font-size: 12px; color: var(--amber); }
	.note.bad { color: var(--danger); }
	.acts { position: absolute; right: 8px; bottom: 7px; display: flex; opacity: 0; pointer-events: none; }
	.row:hover .acts, .row:focus-within .acts { opacity: 1; pointer-events: auto; }
	.acts button { width: 30px; height: 30px; border-radius: 9px; display: grid; place-items: center; color: var(--muted); background: #202436; border: 1px solid var(--strong-edge); box-shadow: var(--lift); }
	.acts button:hover:enabled { background: #552636; border-color: #c75568; color: #ffd0d4; }
	.acts button:disabled { opacity: .5; }
	.acts :global(svg) { width: 15px; height: 15px; }
	.row.quiet .row-main { grid-template-columns: 64px minmax(0, 1fr); padding-block: 5px; gap: 10px; }
	.row.quiet .thumb { width: 64px; border-radius: 7px; }
	.row.quiet .thumb img { opacity: .8; }
	.row.quiet .l1 time { font-weight: 520; color: var(--secondary); font-size: 13px; }
	.row.quiet .l1 .cam, .row.quiet .l1 .sum { font-size: 12.5px; color: var(--muted); }
	.row.quiet .l1 .cam { flex: none; max-width: 40%; }
	.row.quiet .l1 .sum { overflow: hidden; text-overflow: ellipsis; }
	.row.quiet .acts { bottom: 7px; }
	.row[data-link]::before { content: ''; position: absolute; left: 0; width: 2px; background: var(--blue); border-radius: 2px; top: 0; bottom: 0; opacity: .75; }
	.row[data-link=s]::before { top: 14px; }
	.row[data-link=e]::before { bottom: 14px; }
	/* One pane: no pointer to hover with, so no hover action; bigger targets on a phone. */
	:global(.cameras:not(.wide)) .acts { display: none; }
	@media (max-width: 640px) {
		.row:not(.bare) { grid-template-columns: 44px minmax(0, 1fr); }
		.row-main { grid-template-columns: 96px minmax(0, 1fr); padding-block: 10px; }
		.thumb { width: 96px; }
		.row.quiet .row-main { min-height: 48px; }
	}
</style>
