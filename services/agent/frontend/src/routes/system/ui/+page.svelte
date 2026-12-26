<script>
	// A reference page for the shared parts in $lib/ui, with invented data.
	// It is not in the navigation. It talks to no server.
	import { Eye, Film, Scale, ThumbsUp, Trash2, UserRound, Car, PawPrint, Cctv, MapPin, CircleCheck } from '$lib/icons';
	import * as selection from '$lib/bulk/selection.js';
	import Banner from '$lib/ui/Banner.svelte';
	import BulkBar from '$lib/ui/BulkBar.svelte';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import FilterChips from '$lib/ui/FilterChips.svelte';
	import IdentityChip from '$lib/ui/IdentityChip.svelte';
	import KindChip from '$lib/ui/KindChip.svelte';
	import Meter from '$lib/ui/Meter.svelte';
	import Pick from '$lib/ui/Pick.svelte';
	import SelectionHead from '$lib/ui/SelectionHead.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import VerdictBadge from '$lib/ui/VerdictBadge.svelte';
	import { counts, passes } from '$lib/ui/chips.js';
	import { busy, fail, show } from '$lib/ui/toasts.svelte.js';

	const levels = ['none', 'none', 'notable', 'none', 'concern', 'unknown', 'none', 'none'];
	const all = levels.map((level, i) => ({
		id: 'item-' + (i + 1), name: `Sample event ${i + 1}`, level,
		has: i % 3 === 0 ? 'person' : i % 3 === 1 ? 'vehicle' : 'animal', cam: i % 2 ? 'yard' : 'porch'
	}));
	const groups = [
		{ id: 'level', label: 'Verdict', options: [
			{ value: 'concern', label: 'Concern', tone: 'var(--danger)' }, { value: 'notable', label: 'Notable', tone: 'var(--amber)' },
			{ value: 'none', label: 'No concern', tone: 'var(--muted)' }, { value: 'unknown', label: 'No verdict', tone: 'var(--muted)' }
		] },
		{ id: 'has', label: 'Contains', options: [
			{ value: 'person', label: 'Person', icon: UserRound }, { value: 'vehicle', label: 'Vehicle', icon: Car }, { value: 'animal', label: 'Animal', icon: PawPrint }
		] },
		{ id: 'cam', label: 'Camera', menu: true, icon: Cctv, options: [{ value: 'porch', label: 'Front porch' }, { value: 'yard', label: 'Back yard' }] },
		{ id: 'tag', label: 'Where', menu: true, icon: MapPin, options: [{ value: 'door', label: 'At the door' }] }
	];
	const test = (item, group, option) => item[group] === option;

	let items = $state.raw(all);
	let chosen = $state({});
	let picked = $state(selection.none());
	let asking = $state(false);
	let look = $state(false);
	let following = $state(false);
	let view = $state('fill');

	const shown = $derived(items.filter((item) => passes(item, chosen, test) && (!look || item.level !== 'none')));
	const order = $derived(shown.map((item) => item.id));
	const summary = $derived(selection.summary(picked, order));
	const chipCounts = $derived(counts(items, groups, chosen, test));

	// Changing a filter clears the selection.
	function filter(next) {
		chosen = next;
		picked = selection.none();
	}

	function pick(id, shift) {
		picked = shift ? selection.range(picked, id, order) : selection.toggle(picked, id);
	}

	function remove() {
		const gone = items.filter((item) => picked.ids.has(item.id));
		items = items.filter((item) => !picked.ids.has(item.id));
		picked = selection.none();
		asking = false;
		show(`${gone.length} sample ${gone.length === 1 ? 'event' : 'events'} removed`, { undo: () => (items = all.filter((item) => items.includes(item) || gone.includes(item))) });
	}

	function progress() {
		let done = 0;
		const handle = busy('Judging 0 of 40…', { done: 0, total: 40, stop: () => { clearInterval(timer); handle.finish('Stopped after ' + done + ' of 40.'); } });
		const timer = setInterval(() => {
			done += 8;
			if (done >= 40) {
				clearInterval(timer);
				handle.finish('40 sample events judged again. 2 skipped: the share is unavailable.');
			} else handle.update({ message: `Judging ${done} of 40…`, done });
		}, 250);
	}
</script>

<div class="ui page">
	<header>
		<h1>Shared parts</h1>
		<p>The buttons, chips, badges, selection, dialog and toasts that the Cameras pages use and other pages move to. Everything here is invented and nothing is sent anywhere.</p>
	</header>

	<section aria-labelledby="ui-buttons">
		<h2 id="ui-buttons">Buttons</h2>
		<div class="line">
			<button class="btn">Cancel</button>
			<button class="btn primary">Save notes</button>
			<button class="btn danger">Remove</button>
			<button class="btn danger solid">Delete 12 events</button>
			<button class="btn quiet">Clear filters</button>
			<button class="btn sm">Small</button>
			<button class="btn sm icon" aria-label="Sample icon button"><Film aria-hidden="true" /></button>
			<button class="btn" aria-pressed={following} onclick={() => (following = !following)}>{following ? 'Following' : 'Follow'}</button>
			<button class="btn" disabled>Disabled</button>
			<button class="toggle" aria-pressed={following} onclick={() => (following = !following)}>Boxes</button>
			<span class="seg" role="group" aria-label="Sample view">
				<button aria-pressed={view === 'whole'} onclick={() => (view = 'whole')}>Whole</button>
				<button aria-pressed={view === 'fill'} onclick={() => (view = 'fill')}>Fill</button>
			</span>
		</div>
	</section>

	<section aria-labelledby="ui-badges">
		<h2 id="ui-badges">Badges and chips</h2>
		<div class="line">
			{#each ['concern', 'notable', 'none', 'unknown'] as level}<VerdictBadge {level} />{/each}
		</div>
		<div class="line">
			<IdentityChip who="recognised" name="Resident A" />
			<IdentityChip who="carried" name="Resident A" />
			<IdentityChip who="unknown" />
			<IdentityChip who="noface" />
			<IdentityChip who="unchecked" />
			<IdentityChip who="recognised" name="Resident A" bare />
			<KindChip kind="animal" text="Dog" />
			<KindChip kind="vehicle" text="3 vehicles" />
			<KindChip kind="person" text="Person" />
		</div>
		<div class="line">
			<StatusPill tone="ok">Connected</StatusPill>
			<StatusPill tone="warn">Share unavailable</StatusPill>
			<StatusPill tone="bad">Not connected</StatusPill>
			<StatusPill tone="live">Recording · 0:37</StatusPill>
			<StatusPill tone="busy">Analysing</StatusPill>
			<StatusPill>person</StatusPill>
			<span class="tag">Revision 2</span>
		</div>
	</section>

	<section aria-labelledby="ui-list">
		<h2 id="ui-list">Filters, selection and bulk actions</h2>
		<FilterChips {groups} {chosen} counts={chipCounts} label="Sample filters" onchange={filter}>
			{#snippet lead()}
				<button class="chip lead" aria-pressed={look} onclick={() => { look = !look; picked = selection.none(); }}>
					<Eye aria-hidden="true" />Worth a look<span class="n">{items.filter((item) => item.level !== 'none').length}</span>
				</button>
			{/snippet}
		</FilterChips>
		<div class="list">
			<SelectionHead {summary} rows={order.length} noun="sample events" more={order.length ? order.length + 1290 : null}
				matching={picked.matching} onall={() => (picked = selection.toggleAll(picked, order))}
				onmore={() => (picked = selection.matching(order, order.length + 1290, true))}>
				<strong>{shown.length} sample events</strong> · {shown.filter((item) => item.level !== 'none').length} worth a look
			</SelectionHead>
			{#if shown.length}
				<ol>
					{#each shown as item (item.id)}
						<li class="row" data-picked={picked.ids.has(item.id) ? '' : null}>
							<Pick checked={picked.ids.has(item.id)} label={`Select ${item.name}`} onchange={(event, shift) => pick(item.id, shift)} />
							<span class="name">{item.name}</span>
							<KindChip kind={item.has} text={item.has} />
							<VerdictBadge level={item.level} />
						</li>
					{/each}
				</ol>
			{:else}
				<EmptyState icon={CircleCheck} tone="good" title="No sample event matches" text="Filters look at every sample event." action="Clear filters" onaction={() => { look = false; filter({}); }} />
			{/if}
			<BulkBar count={summary.count} label="Actions for the selected sample events" onclear={() => (picked = selection.none())}
				actions={[
					{ label: 'Judge again', icon: Scale, run: progress },
					{ label: 'Right', icon: ThumbsUp, run: () => show(`${summary.count} marked right`) },
					{ label: 'Delete', icon: Trash2, danger: true, run: () => (asking = true) }
				]} />
		</div>
	</section>

	<section aria-labelledby="ui-feedback">
		<h2 id="ui-feedback">Toasts, banner, loading and empty</h2>
		<div class="line">
			<button class="btn" onclick={() => show('Notes saved.')}>Show a result</button>
			<button class="btn" onclick={() => fail('Not deleted: the share is unavailable. Try again when it is back.')}>Show a failure</button>
			<button class="btn" onclick={progress}>Show progress</button>
		</div>
		<Banner title="The share is unavailable." text="New events stay on this computer until it is back." action="Storage" href="/system/ui" />
		<Banner tone="info" title="Drawing on a stored picture." text="Saving applies the zones to that event again." />
		<div class="loading" role="status" aria-busy="true" aria-label="Loading sample events">
			<Skeleton width="104px" height="58px" radius="9px" />
			<span><Skeleton width="60%" /><Skeleton width="90%" /><Skeleton width="40%" /></span>
		</div>
		<EmptyState icon={Film} title="No events yet" text="A camera's person, vehicle or animal sensor opens an event." action="Open Live" primary />
	</section>

	<section aria-labelledby="ui-rows">
		<h2 id="ui-rows">Settings rows and meters</h2>
		<ul class="rowlist" aria-label="Sample rows">
			<li class="rowline">
				<span class="sym"><Cctv aria-hidden="true" /></span>
				<span class="what"><strong>Sample camera</strong><small>Panoramic 32:9 · person, vehicle and animal sensors</small></span>
				<span class="end"><StatusPill tone="ok">Watching</StatusPill><button class="btn sm quiet">Streams</button><button class="btn sm danger">Stop watching</button></span>
			</li>
			<li class="rowline">
				<span class="sym"><Film aria-hidden="true" /></span>
				<span class="what"><strong>Sample share</strong><small>1,276 events · 61 GB of 1,800 GB</small>
					<span class="sample-meter"><Meter label="Sample share used" value={61} max={1800} text="61 GB of 1,800 GB" /></span>
				</span>
			</li>
			<li class="rowline">
				<span class="sym"><Film aria-hidden="true" /></span>
				<span class="what"><strong>Sample buffer</strong><small>5 events waiting · 46 GB of 50 GB</small>
					<span class="sample-meter"><Meter label="Sample buffer used" value={46} max={50} text="46 GB of 50 GB" /></span>
				</span>
			</li>
		</ul>
	</section>
</div>

{#if asking}
	<ConfirmDialog
		icon={Trash2} title={`Delete ${summary.count} sample ${summary.count === 1 ? 'event' : 'events'}?`}
		text="They leave the list now. This page keeps them until it is reloaded, so the toast can bring them back."
		facts={[
			{ label: 'No concern', value: shown.filter((item) => picked.ids.has(item.id) && item.level === 'none').length },
			{ label: 'Notable or concern', value: shown.filter((item) => picked.ids.has(item.id) && ['notable', 'concern'].includes(item.level)).length, warn: true }
		]}
		confirm={`Delete ${summary.count} ${summary.count === 1 ? 'event' : 'events'}`}
		onconfirm={remove} oncancel={() => (asking = false)}
	/>
{/if}

<style>
	.page { display: grid; gap: var(--gap); overflow-wrap: anywhere; }
	h1 { font-size: 27px; font-weight: 650; }
	header p { color: var(--muted); font-size: 13px; line-height: 1.5; margin-top: 6px; max-width: 720px; }
	section { background: var(--panel); border: 1px solid var(--edge); border-radius: var(--radius); padding: clamp(16px, 1.55vw, 24px); display: grid; gap: 14px; min-width: 0; }
	h2 { font-size: 17px; font-weight: 630; }
	.line { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
	.list { border: 1px solid var(--edge); border-radius: var(--radius-card); overflow: clip; }
	ol { list-style: none; }
	.row { display: flex; align-items: center; gap: 10px; padding: 6px 12px 6px 8px; border-bottom: 1px solid var(--edge); font-size: 13px; color: var(--text); }
	.row .name { margin-right: auto; min-width: 0; }
	.loading { display: flex; gap: 12px; align-items: center; }
	.loading > span { flex: 1; display: grid; gap: 8px; }
	.sample-meter { display: block; width: min(420px, 100%); margin-top: 6px; }
</style>
