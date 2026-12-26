<script>
	// The open event: its verdict as the headline, who decided and why, the
	// visit it belongs to, its recording with the analysis drawn over it, and
	// its subjects, what matters first. It reads the open event's store; the
	// page above owns the address and passes the ways out of it.
	import { tick } from 'svelte';
	import { ArrowLeft, Box, Car, ChevronDown, ChevronRight, ChevronUp, CloudOff, Download, Ellipsis, LoaderCircle, LocateFixed, PawPrint, RotateCcw, Trash2, TriangleAlert, UserRound, Video, VideoOff, X } from '$lib/icons';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import VerdictBadge from '$lib/ui/VerdictBadge.svelte';
	import { LEVEL_WORDS } from '$lib/ui/words.js';
	import { media } from '$lib/cameras/api.js';
	import { cameraOf, levelOf } from '$lib/cameras/format.js';
	import { answer, judge, opened, reanalyse, recheck, restore, retag, retry, uncorrect } from '$lib/cameras/event.svelte.js';
	import { keptFor } from '$lib/cameras/jobs.js';
	import { clockOfIso } from '$lib/cameras/live.js';
	import { clock, ratioOf, secondsOf, shapeWords } from '$lib/cameras/player.js';
	import { prefs, remember } from '$lib/cameras/prefs.svelte.js';
	import { shell } from '$lib/cameras/shell.svelte.js';
	import { typing } from '$lib/cameras/shortcuts.js';
	import { arrange, decidingId, headingOf, saidWords, seconds, startOf, subjectsOf } from '$lib/cameras/subjects.js';
	import { STATE_PILLS, dayTime, headlineOf, idClock, lasts, modelLevel, openedBy } from '$lib/cameras/words.js';
	import { worker } from '$lib/cameras/worker.svelte.js';
	import PanoramaPlayer from './PanoramaPlayer.svelte';
	import SubjectCard from './SubjectCard.svelte';
	import VerdictPanel from './VerdictPanel.svelte';
	import VisitChain from './VisitChain.svelte';

	let {
		onclose, // () => close the event
		onfollow, // (id) => open another event
		onremove, // (id) => delete the event and leave it
		previous = undefined, // the event before this one in the list, '' when none. Left out: taken from the loaded rows.
		next = undefined, // the one after it
		wide = false, // the list is hidden to give the player the width
		onwide = undefined // () => switch that; the player offers it when the page passes this
	} = $props();

	const TONES = { concern: 'var(--danger)', notable: 'var(--amber)' };
	const KIND_ICONS = { person: UserRound, vehicle: Car, animal: PawPrint, object: Box };

	let asking = $state(false);
	let menu = $state(false);
	let menuButton = $state(), menuList = $state();
	let player = $state();
	let root = $state();
	let chosen = $state(''); // the subject the player follows
	let hover = $state(''); // the subject under the pointer or the focus
	let tapped = $state(''); // the subject last pressed
	let chosenFor = ''; // the event `chosen` was picked for
	let arrived = ''; // the event the view was last brought into sight for
	let focused = ''; // the event whose heading last took the focus

	const detail = $derived(opened.detail);
	const row = $derived(worker.rowOf(opened.id));
	const zones = $derived(opened.zones);
	const everyone = $derived(subjectsOf(detail?.analysis));
	const deciding = $derived(decidingId(detail, everyone));
	const groups = $derived(arrange(everyone, deciding));
	// The player's lanes and the keys 1 to 9 follow the order of the cards.
	const ordered = $derived([...groups.main, ...groups.also, ...groups.still, ...groups.ignored]);
	const hasZones = $derived(!!zones && zones.areas.length + zones.lines.length > 0);
	// Zones changed since this event was tagged, or were all removed.
	const stale = $derived(!!zones && !!detail?.analysis && (hasZones ? detail.analysis.zones?.revision !== zones.revision : !!detail.analysis.zones));
	const level = $derived(levelOf(detail?.verdict));
	// The owner's corrections that fit no subject since the event was analysed again.
	const adrift = $derived((detail?.corrections ?? []).filter((said) => said.unattached));
	const pill = $derived(detail ? STATE_PILLS[detail.state] : null);
	const camera = $derived(worker.nameOf(detail?.camera ?? cameraOf(opened.id)));
	const offset = $derived(detail?.video?.offset_ms ?? 0);
	const lit = $derived(hover || tapped);
	const away = $derived(row?.available === false);
	const index = $derived(worker.events.findIndex((e) => e.id === opened.id));
	const before = $derived(previous ?? (index > 0 ? worker.events[index - 1].id : ''));
	const after = $derived(next ?? (index >= 0 ? worker.events[index + 1]?.id ?? '' : ''));
	const canAnalyse = $derived(!!detail?.clear && detail.state !== 'empty' && detail.state !== 'recording');
	const canJudge = $derived(!!worker.health?.verdict?.enabled && !!detail?.analysis);
	const canTag = $derived(!!detail?.analysis && !!zones && (hasZones || stale));
	const cannotDelete = $derived(detail?.state === 'recording' ? 'It cannot be deleted while it is recording' : away ? 'It cannot be deleted while the share is unavailable' : '');
	// How long the worker keeps a deleted event. '' when it keeps none: a delete is then for good, and asks first.
	const kept = $derived(keptFor(worker.health?.trash?.hours));
	// The event is gone from the list and waits in Recently deleted.
	const deleted = $derived(opened.problem === 'gone' ? opened.deleted : null);
	const shareAway = $derived(!!worker.health?.archive?.enabled && !worker.health.archive.available);
	const cannotRestore = $derived(deleted?.stored === 'share' && shareAway ? 'It is on the share, which is unavailable. It can be brought back when the share returns.' : '');

	// What stands in for the recording when there is none to play.
	const notice = $derived.by(() => {
		if (!detail || detail.has_video) return null;
		const health = worker.health;
		if (detail.state === 'recording') {
			const so = Math.max(0, Math.round((Date.now() - Date.parse(detail.started_at)) / 1000));
			const quiet = Math.round((health?.quiet_ms ?? 15000) / 1000);
			return { icon: Video, title: 'Recording now', text: `${lasts(so * 1000)} so far. The event closes ${quiet} s after the last sensor goes quiet, and is analysed after that.`, live: true };
		}
		if (detail.state === 'recorded') {
			const now = health?.analysing === detail.id;
			return { icon: LoaderCircle, title: now ? 'Being analysed now' : 'Waiting to be analysed', text: `${now ? 'This takes about a minute.' : health?.queued ? `${health.queued} ${health.queued === 1 ? 'event is' : 'events are'} in the queue.` : 'It is next.'} This is the picture at the trigger.` };
		}
		if (detail.state === 'empty') return { icon: VideoOff, title: 'Video not kept', text: 'The analysis found nothing moving, so the video was not kept. This is the picture at the trigger.' };
		if (detail.state === 'analysis_failed') return { icon: TriangleAlert, tone: 'bad', title: 'The video could not be analysed', text: detail.analysis_error ?? 'The analysis stopped with an error.', again: true };
		return { icon: VideoOff, tone: 'bad', title: 'No recording for this event', text: detail.recording_error ?? detail.analysis_error ?? 'Only the picture at the trigger was saved.' };
	});

	// The player opens on the subject that decided the verdict, or the first that matters.
	$effect(() => {
		const id = detail?.id ?? '';
		if (id === chosenFor) return;
		chosenFor = id;
		chosen = deciding || groups.main[0]?.id || groups.also[0]?.id || '';
		hover = tapped = '';
		menu = false;
	});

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

	function highlight(id, how) {
		if (how === 'tap') tapped = id;
		else hover = id;
	}

	const show = (id, moment) => player?.showFrom(id, moment);

	/** Esc on the page: the player leaves the full screen. False when it did not have it. */
	export const leaveFull = () => player?.leaveFull() ?? false;

	// --- The menu of the event's other actions -----------------------------------

	async function toggleMenu() {
		menu = !menu;
		if (!menu) return;
		await tick();
		menuList?.querySelector('[role=menuitem]:not([aria-disabled=true])')?.focus();
	}

	function closeMenu(refocus = true) {
		if (!menu) return;
		menu = false;
		if (refocus) menuButton?.focus();
	}

	function menuKey(e) {
		const items = [...menuList.querySelectorAll('[role=menuitem]')];
		const at = items.indexOf(document.activeElement);
		const to = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: items.length - 1 }[e.key];
		if (to !== undefined) {
			e.preventDefault();
			items[(to + items.length) % items.length]?.focus();
		} else if (e.key === 'Escape') {
			e.preventDefault();
			e.stopPropagation();
			closeMenu();
		} else if (e.key === 'Tab') closeMenu(false);
	}

	function run(action) {
		closeMenu();
		action();
	}

	// With Recently deleted the event goes at once and the toast offers Undo. Without it the delete is for good, and asks.
	const askDelete = () => (kept ? onremove(detail.id) : (asking = true));

	function pressed(e) {
		if (menu && !e.target.closest?.('.more')) closeMenu(false);
	}

	// r and w answer "Was this right?", t puts the list away for a wide player
	// and brings it back, also on an event with nothing to play. Not while
	// typing, in a menu or under a dialog.
	function keydown(e) {
		if (e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented || typing(e)) return;
		const key = e.key.toLowerCase();
		if (key === 't' && onwide && !shell.full) {
			e.preventDefault();
			onwide();
		} else if ((key === 'r' || key === 'w') && modelLevel(detail?.verdict)) {
			e.preventDefault();
			answer(detail.id, key === 'r');
		}
	}
</script>

<svelte:window onkeydown={keydown} onpointerdown={pressed} />

<section class="event" data-open-event={opened.id} bind:this={root} aria-busy={opened.loading} style:--tone={TONES[level] ?? '#8f9bff'}>
	<div class="bar">
		<!-- Named by what it shows: "Events" on a phone, where it is the way back, and "Close" beside the headline. -->
		<button class="btn sm close" title="Close this event" onclick={onclose}>
			<ArrowLeft class="back" aria-hidden="true" /><span class="back">Events</span><X class="cross" aria-hidden="true" /><span class="cross sr">Close</span>
		</button>
		<span class="grow"></span>
		<button class="btn sm icon" aria-label="Previous event" title="Previous event" disabled={!before} onclick={() => onfollow(before)}><ChevronUp aria-hidden="true" /></button>
		<button class="btn sm icon" aria-label="Next event" title="Next event" disabled={!after} onclick={() => onfollow(after)}><ChevronDown aria-hidden="true" /></button>
		{#if detail}
			<span class="more">
				<button class="btn sm icon" bind:this={menuButton} aria-label="More actions" title="More actions" aria-haspopup="menu" aria-expanded={menu} onclick={toggleMenu}><Ellipsis aria-hidden="true" /></button>
				{#if menu}
					<!-- svelte-ignore a11y_interactive_supports_focus -->
					<div class="menu" role="menu" aria-label="More actions" bind:this={menuList} onkeydown={menuKey}>
						{#if canJudge}<button role="menuitem" disabled={opened.busy === 'judge'} onclick={() => run(() => judge(detail.id))}>Judge again</button>{/if}
						{#if canAnalyse}<button role="menuitem" disabled={opened.busy === 'analyse'} onclick={() => run(() => reanalyse(detail.id))}>Analyse the video again</button>{/if}
						{#if canTag}<button role="menuitem" disabled={opened.busy === 'retag'} onclick={() => run(() => retag(detail.id))}>Apply the current zones</button>{/if}
						{#if detail.clear && detail.has_video}<a role="menuitem" href={media.original(detail.id)} download onclick={() => closeMenu()}>Download the original file</a>{/if}
						<button role="menuitem" class="danger" disabled={!!cannotDelete} title={cannotDelete} onclick={() => run(askDelete)}>{kept ? 'Delete this event' : 'Delete this event…'}</button>
					</div>
				{/if}
			</span>
			<button class="btn sm icon danger" title={cannotDelete || 'Delete this event'} disabled={!!cannotDelete || opened.busy === 'delete'} onclick={askDelete}><Trash2 aria-hidden="true" /><span class="sr">Delete</span></button>
		{/if}
	</div>

	{#if !detail}
		<header class="head">
			<div class="headline">
				{#if row?.verdict && opened.problem === 'share'}<VerdictBadge level={levelOf(row.verdict)} />{/if}
				<h2 tabindex="-1">{opened.problem === 'share' && row?.verdict?.reason ? row.verdict.reason : `${camera} · ${idClock(opened.id)}`}</h2>
			</div>
			{#if row}<p class="subline"><b>{camera}</b><i></i><span class="num">{dayTime(row)}</span><i></i><span class="num">{lasts(row.duration_ms)}</span>{#if away}<StatusPill tone="warn">On the share</StatusPill>{/if}</p>{/if}
		</header>
		{#if deleted}
			<EmptyState icon={Trash2} title="This event was deleted"
				text={`It was deleted ${clockOfIso(deleted.deleted_at)} and can be brought back until ${clockOfIso(deleted.purge_at)}. After that its video and pictures are removed from storage.`}>
				{#if cannotRestore}<p class="cannot">{cannotRestore}</p>{/if}
				<div class="ways">
					<button class="btn primary" disabled={!!cannotRestore || opened.busy === 'restore'} onclick={() => restore(opened.id)}><RotateCcw aria-hidden="true" />Restore</button>
					<button class="btn" onclick={() => (after ? onfollow(after) : onclose())}>{after ? 'Open the next event' : 'Back to the events'}</button>
				</div>
			</EmptyState>
		{:else if opened.problem === 'gone'}
			<EmptyState icon={Trash2} title="This event no longer exists" text="It was deleted, or removed to make room for newer ones."
				action={after ? 'Open the next event' : 'Back to the events'} onaction={() => (after ? onfollow(after) : onclose())} />
		{:else if opened.problem === 'share'}
			<EmptyState icon={CloudOff} tone="bad" title="The share is unavailable" text={opened.missing} action="Try again" onaction={retry} />
		{:else if opened.problem}
			<EmptyState icon={TriangleAlert} tone="bad" title="The camera worker is not answering" text="This event could not be read. Events already stored are safe." action="Try again" onaction={retry} />
		{:else}
			<div class="loading" role="status" aria-label="Loading the event">
				<Skeleton width="70%" height="20px" />
				<Skeleton width="44%" height="13px" />
				<Skeleton height="clamp(180px, 34vh, 360px)" radius="12px" />
				<Skeleton height="36px" />
				<Skeleton height="96px" radius="14px" />
			</div>
		{/if}
	{:else}
		<header class="head">
			<div class="headline">
				{#if pill}<StatusPill tone={pill.tone}>{pill.word}</StatusPill>
				{:else if level}
					{#if detail.verdict?.owner}<span class="yours"><VerdictBadge {level} /><small>Your answer</small></span>{:else}<VerdictBadge {level} />{/if}
				{/if}
				<h2 tabindex="-1">{headlineOf(detail)}</h2>
			</div>
			<p class="subline">
				<b>{camera}</b><i></i>
				<span class="num">{dayTime(detail)}</span><i></i>
				<span class="num">{lasts(detail.duration_ms)}{detail.state === 'recording' ? ' so far' : ''}</span><i></i>
				<span>opened by {openedBy(detail)}</span>
				{#if away}<StatusPill tone="warn">On the share</StatusPill>{/if}
			</p>
		</header>

		<VerdictPanel event={detail} subjects={groups.main} {hasZones} />

		{#if opened.chain}
			<VisitChain chain={opened.chain} current={detail.id} {onfollow} />
		{/if}

		{#key detail.id}
			<PanoramaPlayer bind:this={player} event={detail} subjects={ordered} {wide} {onwide} onmissing={() => recheck(detail.id)} zones={hasZones ? zones : null} {camera} bind:chosen {lit} cards={groups.main.length > 0} {notice}>
				{#if notice?.live}<a class="btn sm" href="/cameras/live?cam={encodeURIComponent(detail.camera)}">Watch live</a>
				{:else if notice?.again && canAnalyse}<button class="btn sm" disabled={opened.busy === 'analyse'} onclick={() => reanalyse(detail.id)}>Analyse the video again</button>{/if}
			</PanoramaPlayer>
		{/key}

		{#if stale}
			<p class="stale">
				<span>{hasZones ? `This camera's zones changed after this event was tagged${detail.analysis.zones ? ` (revision ${detail.analysis.zones.revision}, now ${zones.revision})` : ''}.` : "This event's tags are from zones that have since been removed."}</span>
				<button class="btn sm" disabled={opened.busy === 'retag'} onclick={() => retag(detail.id)}>Apply the current zones</button>
			</p>
		{/if}

		{#if groups.main.length}
			<h3 class="section-title">
				{groups.main.length === 1 ? 'One subject' : `${groups.main.length} subjects`}
				{#if groups.main.length > 1}<small>{deciding ? 'the one that decided the verdict first, then people, animals and vehicles' : 'people first, then animals and vehicles'}</small>{/if}
			</h3>
			<div class="subjects">
				{#each groups.main as subject (subject.id)}
					<SubjectCard
						{subject} event={detail} {camera} {hasZones} deciding={subject.id === deciding} chosen={subject.id === chosen} lit={subject.id === lit}
						playable={detail.has_video} onshow={show} {onfollow} onlit={highlight}
					/>
				{/each}
			</div>
		{:else if detail.analysis}
			<p class="nobody">{everyone.length ? 'Nothing here came onto the property or stayed.' : 'Nothing moved in this event, so there is nobody to name and nothing to place.'}</p>
		{/if}

		{#if adrift.length}
			<!-- After another analysis a correction is put back by where and when its subject was. One that fits no subject is kept here. -->
			<ul class="adrift" aria-label="Corrections without a subject">
				{#each adrift as said (said.what + said.subject)}
					<li>
						<span><b>{saidWords({ corrected: { [said.what]: said } }, said.what)}</b> The event was analysed again and this no longer fits one subject, so it is kept here and changes nothing.</span>
						<button class="btn sm quiet" disabled={opened.busy === 'correct'} onclick={() => uncorrect(detail.id, said.subject, said.what)}>Remove my correction</button>
					</li>
				{/each}
			</ul>
		{/if}

		{#if groups.also.length}
			<h3 class="section-title">Also in view<small>passed on the street and touched nothing</small></h3>
			<ul class="also">
				{#each groups.also as subject (subject.id)}
					{@const Icon = KIND_ICONS[subject.label] ?? UserRound}
					{@const first = startOf(subject)}
					<li data-subject={subject.id} data-sel={subject.id === chosen || null} style:--kind="var(--kind-{subject.label}, var(--muted))">
						<span class="mini"><Icon aria-hidden="true" /></span>
						<span class="txt"><span>{headingOf(subject)}</span><small class="num">{first === undefined ? '' : `${clock(secondsOf(first, offset))} · `}{seconds(subject).toFixed(0)} s · on the street</small></span>
						{#if detail.has_video && first !== undefined}
							<button class="btn sm quiet" aria-pressed={subject.id === chosen} aria-label="Show the {headingOf(subject).toLowerCase()} from {clock(secondsOf(first, offset))}" onclick={() => show(subject.id)}><LocateFixed aria-hidden="true" />Show</button>
						{/if}
					</li>
				{/each}
			</ul>
		{/if}

		{#if groups.still.length + groups.ignored.length}
			<details class="more-info">
				<summary><ChevronRight size={14} aria-hidden="true" />{[groups.still.length ? `${groups.still.length} still` : '', groups.ignored.length ? `${groups.ignored.length} in an ignore area` : ''].filter(Boolean).join(', ')}</summary>
				<ul class="also quiet">
					{#each [...groups.still, ...groups.ignored] as subject (subject.id)}
						{@const Icon = KIND_ICONS[subject.label] ?? UserRound}
						<li style:--kind="var(--muted)">
							<span class="mini"><Icon aria-hidden="true" /></span>
							<span class="txt"><span>{headingOf(subject)}</span><small>{subject.ignored ? 'stayed inside an ignore area' : 'never moved'}{subject.zones?.summary ? ` · ${subject.zones.summary}` : ''}</small></span>
						</li>
					{/each}
				</ul>
				{#if detail.has_video}<p class="hint">“Still” and “Ignored” under the picture draw them.</p>{/if}
			</details>
		{/if}

		<details class="more-info">
			<summary><ChevronRight size={14} aria-hidden="true" />Recording and analysis details</summary>
			<dl>
				<dt>Event</dt><dd>{detail.id}</dd>
				<dt>Stored</dt>
				<dd>{detail.state === 'recording' ? 'in memory until it closes' : !detail.has_video ? 'the report and one picture' : `${detail.stored === 'share' ? 'on the share' : 'on this computer'}${detail.video?.bytes ? `, ${(detail.video.bytes / 1e6).toFixed(0)} MB` : ''}`}{detail.freed_bytes ? ` (${(detail.freed_bytes / 2 ** 20).toFixed(0)} MiB of video not kept)` : ''}</dd>
				{#if detail.has_video}
					<dt>Recording</dt>
					<dd>panoramic {shapeWords(ratioOf(detail))}{detail.video?.size ? `, played at ${detail.video.size.join('×')}` : ''}{#if detail.clear}{' · '}<a class="link" href={media.original(detail.id)} download><Download size={13} aria-hidden="true" />Original file</a>{/if}</dd>
				{/if}
				{#if detail.analysis}
					<dt>Analysis</dt>
					<dd>{detail.analysis.seconds} s for {detail.analysis.frames} frames ({detail.analysis.samples} looked at, {detail.analysis.detector_calls} detector calls{detail.analysis.detector ? ` on ${detail.analysis.detector.device === 'gpu' ? 'the GPU' : 'the CPU'}` : ''}{detail.analysis.detector?.note ? `, ${detail.analysis.detector.note}` : ''}), {everyone.length} {everyone.length === 1 ? 'subject' : 'subjects'} ({groups.still.length} still)</dd>
				{/if}
				{#if detail.fluent?.samples?.length && detail.has_video}
					<dt>Live detector</dt>
					<dd><label class="check"><input type="checkbox" checked={prefs.live} onchange={(e) => remember({ live: e.currentTarget.checked })} /> Draw its {detail.fluent.samples.length} samples as live boxes</label></dd>
				{/if}
			</dl>
		</details>
	{/if}
</section>

{#if asking && detail}
	<ConfirmDialog
		icon={Trash2} title="Delete this event?"
		text="Its video and pictures are removed from storage. This cannot be undone."
		facts={[
			{ label: 'Event', value: `${camera} · ${dayTime(detail)}` },
			...(level ? [{ label: 'Verdict', value: LEVEL_WORDS[level], warn: level === 'notable' || level === 'concern' }] : []),
			...(everyone.some((s) => s.name) ? [{ label: 'Recognised', value: [...new Set(everyone.map((s) => s.name).filter(Boolean))].join(', '), warn: true }] : [])
		]}
		confirm="Delete event"
		onconfirm={() => { asking = false; onremove(detail.id); }}
		oncancel={() => (asking = false)}
	/>
{/if}

<style>
	.event { position: relative; background: var(--panel); border: 1px solid var(--edge); border-radius: var(--radius); overflow: clip; min-width: 0; margin-bottom: var(--gap); scroll-margin-top: 12px; container: event / inline-size; }

	/* The event's own actions: top right beside the headline, a sticky bar on a phone. */
	.bar { position: absolute; top: 14px; right: 14px; z-index: 6; display: flex; align-items: center; gap: 6px; }
	.bar .grow { display: none; }
	.bar .close { order: 9; width: 30px; padding: 0; }
	.bar .close :global(.back), .bar .close .back { display: none; }
	.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
	.more { position: relative; display: inline-flex; }
	.menu { position: absolute; top: calc(100% + 6px); right: 0; z-index: 40; width: max-content; min-width: 230px; max-width: min(92vw, 320px); padding: 6px; border-radius: 14px; background: #1d2132; border: 1px solid var(--strong-edge); box-shadow: var(--float); display: grid; }
	.menu [role=menuitem] { display: flex; align-items: center; height: 36px; padding: 0 10px; border-radius: 9px; font-size: 13px; font-weight: 500; color: var(--text); text-align: left; white-space: nowrap; }
	.menu [role=menuitem]:hover:not(:disabled), .menu [role=menuitem]:focus-visible { background: var(--hover); color: var(--heading); }
	.menu [role=menuitem]:disabled { opacity: .45; }
	.menu .danger { color: #ffa8af; }

	.head { padding: 16px 18px 12px 18px; background: linear-gradient(112deg, color-mix(in srgb, var(--tone) 9%, transparent), transparent 58%); }
	.headline { display: flex; gap: 10px; align-items: flex-start; padding-right: 204px; min-height: 30px; }
	.headline :global(.verdict), .headline :global(.state) { margin-top: 2px; }
	.yours { display: grid; justify-items: center; gap: 2px; flex: none; }
	.yours small { font-size: 11px; font-weight: 560; color: var(--accent); white-space: nowrap; }
	.adrift { list-style: none; padding: 0; margin: 10px 18px 4px; display: grid; gap: 8px; }
	.adrift li { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; padding: 9px 12px; border-radius: 10px; background: var(--selected); border: 1px solid var(--selected-edge); font-size: 13px; line-height: 1.45; color: var(--secondary); }
	.adrift span { flex: 1 1 260px; min-width: 0; }
	.adrift b { color: var(--heading); font-weight: 620; }
	h2 { font-size: 17px; font-weight: 630; letter-spacing: -.022em; line-height: 1.35; color: var(--heading); text-wrap: pretty; min-width: 0; }
	/* The heading takes the focus when an event opens, so that a screen reader starts there. It is not a control. */
	h2:focus, h2:focus-visible { outline: none; }
	.subline { display: flex; flex-wrap: wrap; gap: 3px 9px; align-items: center; font-size: 13px; color: var(--muted); margin-top: 7px; }
	.subline b { color: var(--secondary); font-weight: 560; }
	.subline i { width: 3px; height: 3px; border-radius: 50%; background: #565d7c; }
	.loading { display: grid; gap: 14px; padding: 4px 18px 18px; }
	.ways { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; }
	.cannot { color: var(--amber); }

	.stale { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; margin: 14px 18px 0; padding: 9px 10px 9px 12px; border-radius: 12px; background: var(--tint-blue); font-size: 13px; line-height: 1.45; color: var(--secondary); }
	.stale span { flex: 1 1 240px; min-width: 0; }
	.section-title { display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px 10px; padding: 16px 18px 0; font-size: 14px; font-weight: 600; color: #c2b4ff; }
	.section-title small { font-size: 12.5px; font-weight: 450; color: var(--muted); }
	.subjects { display: grid; gap: 12px; padding: 11px 18px 4px; }
	.nobody { padding: 22px 18px 6px; font-size: 13px; color: var(--muted); text-align: center; }
	.also { list-style: none; padding: 0; margin: 10px 18px 4px; border: 1px solid var(--edge); border-radius: var(--radius-card); overflow: hidden; }
	.also li { display: flex; align-items: center; gap: 10px; padding: 7px 8px 7px 12px; font-size: 13px; color: var(--text); min-height: 44px; }
	.also li + li { border-top: 1px solid var(--edge); }
	.also li[data-sel] { background: var(--selected); }
	.mini { width: 28px; height: 28px; border-radius: 9px; display: grid; place-items: center; color: var(--kind); background: color-mix(in srgb, var(--kind) 14%, transparent); flex: none; }
	.mini :global(svg) { width: 15px; height: 15px; }
	.also small { color: var(--muted); font-size: 12.5px; }
	.txt { min-width: 0; display: flex; flex-wrap: wrap; gap: 0 8px; align-items: baseline; }
	.also .btn { margin-left: auto; flex: none; }
	.also.quiet { margin: 0 0 4px; }
	.hint { font-size: 12.5px; color: var(--muted); margin: 6px 0 10px; }

	.more-info { margin: 10px 18px 0; border-top: 1px solid var(--edge); font-size: 13px; color: var(--secondary); }
	.more-info:last-of-type { margin-bottom: 14px; }
	summary { cursor: pointer; padding: 12px 0 8px; color: var(--muted); font-weight: 540; list-style: none; display: flex; align-items: center; gap: 7px; border-radius: 8px; }
	summary::-webkit-details-marker { display: none; }
	summary:hover { color: var(--heading); }
	.more-info[open] summary :global(svg) { transform: rotate(90deg); }
	dl { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 6px 16px; font-size: 12.5px; line-height: 1.45; align-items: baseline; margin: 0 0 10px; }
	dt { color: var(--muted); }
	dd { margin: 0; color: var(--secondary); font-variant-numeric: tabular-nums; }
	.link { display: inline-flex; align-items: center; gap: 5px; color: var(--accent); }
	.link:hover { text-decoration: underline; }

	/* A touch screen of any width (a tablet): the same 44 px targets as on a
	   phone. The five actions beside the headline are then 44 px each. The
	   narrow layout below comes after this, so its own sizes stand there. */
	@media (hover: none) and (pointer: coarse) {
		.headline { padding-right: 262px; }
		.bar .close { width: 44px; }
		summary { min-height: 44px; }
		.menu [role=menuitem] { height: 48px; font-size: 14px; }
		.link { min-height: 44px; }
		.adrift .btn { flex: none; }
	}

	/* A narrow event view (a phone, a slim pane). */
	@container event (max-width: 559px) {
		.head { padding: 12px 14px 12px; }
		.headline { flex-direction: column; gap: 8px; padding-right: 0; min-height: 0; }
		.loading { padding-inline: 14px; }
		.stale { margin-inline: 14px; }
		.subjects, .section-title { padding-inline: 14px; }
		.also, .more-info, .adrift { margin-inline: 14px; }
		.also.quiet { margin-inline: 0; }
		summary { min-height: 44px; }
		.bar { position: sticky; top: 0; right: auto; padding: 6px 10px 6px 6px; background: var(--panel); border-bottom: 1px solid var(--edge); }
		.bar .grow { display: block; flex: 1; }
		.bar .close { order: -1; width: auto; padding: 0 10px 0 8px; border-color: transparent; background: transparent; color: var(--accent); }
		.bar .close :global(.back), .bar .close .back { display: inline; }
		.bar .close :global(.cross), .bar .close .cross { display: none; }
		.menu [role=menuitem] { height: 48px; font-size: 14px; }
	}
</style>
