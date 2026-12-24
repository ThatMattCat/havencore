<script>
	import { AudioLines, CircleAlert, MapPin } from '$lib/icons';
	import { day, time, groupMembers, label, title, words, reviewLabels, explainFace, report, trackCount } from './visits';
	import Evidence from './Evidence.svelte';
	import Recording from './Recording.svelte';

	let {visit, people, access, accessDenied, stale, reviewFace, rows, canEdit, save, follow} = $props();
	let members = $derived(groupMembers(visit.observations));
	let tracks = $derived(trackCount(visit));
	let targets = $derived(rows.filter(r => r.visit_id !== visit.visit_id && r.state === 'closed' && r.camera === visit.camera));
	let memberId = $state('');
	let targetId = $state('');
	let target = $derived(targets.find(row => row.visit_id === targetId));
	let unavailable = $state([]);
	let now = $state(Date.now());
	let available = $derived(visit.evidence.filter(item =>
		Date.parse(item.expires_at) > now && !unavailable.includes(item.evidence_id)));
	let reviews = $derived(reviewLabels(visit, available));
	let lastGap = $derived(visit.observations.findLast(o => o.kind === 'gap'));
	let lastObservation = $derived(visit.observations.findLast(o => o.kind !== 'gap'));

	// A failed transfer excludes that offer until the next fresh detail.
	$effect.pre(() => {
		if (visit.evidence.length) {
			unavailable = [];
			now = Date.now();
		}
	});

	// Remove even unselected offers as their media expires.
	$effect(() => {
		if (!available.length) return;
		const expiry = Math.min(...available.map(item => Date.parse(item.expires_at)));
		const timer = setTimeout(() => now = Date.now(), Math.min(expiry - Date.now(), 2147483647));
		return () => clearTimeout(timer);
	});

	let dialog;
	let change = $state(null);

	// A confirmation binds both revisions. Keep only valid selections.
	$effect.pre(() => {
		if (change && (!canEdit || change.expected !== visit.revision ||
			(change.action === 'merge' && change.target_revision !== target?.revision))) {
			dialog.close();
			change = null;
		}
		if (memberId && (!canEdit || !members.has(memberId))) memberId = '';
		if (targetId && (!canEdit || !target)) targetId = '';
	});

	function review(value) {
		change = {...value, expected:visit.revision};
		dialog.showModal();
	}

	function subject(id) {
		const member = members.get(id);
		return member.name + ' · ' + time(member.at);
	}

	function destination(row) {
		return day(row.started_at) + ' · ' + time(row.started_at) + ' · ' + title(row) + ' · ' + row.visit_id.slice(0,8);
	}
</script>

<div class="overview">
	{#if report(visit)}
		<div class="report">
			<strong>{report(visit).name} report · {tracks} {tracks === 1 ? 'object track' : 'object tracks'}</strong>
			<p>{report(visit).text} This report refreshes every 10 seconds while open.</p>
		</div>
	{/if}
	{#if lastGap}
		<strong class="warning"><CircleAlert size={16}/> Coverage interrupted · {day(lastGap.observed_at)} · {time(lastGap.observed_at)} · Duration unknown</strong>
		{#if lastObservation}<p>Last observation · {label(lastObservation.label)} · {day(lastObservation.observed_at)} · {time(lastObservation.observed_at)}</p>{/if}
	{/if}
	<p>Recorded alert decision unavailable. Delivery unknown.</p>
	{#if visit.state === 'closed' && visit.recording && visit.path_version && access.clip_cameras?.includes(visit.camera)}
		{#key JSON.stringify([visit.revision, visit.path_version, visit.recording, access.people])}
			<Recording {visit} {members} people={access.people === true} {accessDenied} {stale}/>
		{/key}
	{/if}
</div>
<div class="detail">
	<aside aria-label="Visit evidence and actions">
		<Evidence {visit} {available} {members} {people} {reviewFace} {accessDenied} {stale}
			onmissing={item => unavailable.push(item.evidence_id)}/>
		{#if visit.links.length}
			<h3><MapPin size={17}/> Possible routes</h3>
			{#each visit.links as link}
				{@const peer = link.departure.visit_id === visit.visit_id ? link.arrival : link.departure}
				<p>{link.departure.camera} → {link.arrival.camera} · {link.travel_ms / 1000}s ± {link.uncertainty_ms / 1000}s</p>
				<button class="control" onclick={() => follow(peer, link)}>Open {peer.camera} via {link.route_id}</button>
			{/each}
		{/if}
		<h3>Visit details</h3>
		<p>Revision {visit.revision} · {label(visit.state)}{visit.end_reason === 'quiet' ? ' · No further activity' : visit.end_reason ? ' · ' + words(visit.end_reason) : ''}</p>
		{#if visit.moves?.length}
			<details>
				<summary>Grouping history</summary>
				{#each visit.moves as move}
					<p>{day(move.moved_at)} · {time(move.moved_at)}<br/>
						{members.get(move.member_id)?.name || 'Member ' + move.member_id.slice(0,8)}
						{move.to_id === visit.visit_id ? 'moved in from ' + move.from_id.slice(0,8) : 'moved to ' + move.to_id.slice(0,8)}
					</p>
				{/each}
			</details>
		{/if}
		{#if visit.state !== 'closed'}
			<p>Refresh after the visit closes to edit its grouping.</p>
		{:else if !canEdit}
			<p>Visit grouping is read-only for this camera.</p>
		{:else}
			<details>
				<summary>Split or merge</summary>
				<p>Grouping keeps each track, its evidence and its face decisions together.</p>
				{#if members.size > 1}
					<label>Move to a new visit
						<select bind:value={memberId}>
							<option value="">Select a track or signal</option>
							{#each [...members.keys()] as id}<option value={id}>{subject(id)}</option>{/each}
						</select>
					</label>
					<button class="control" disabled={!memberId} onclick={() => review({action:'split',member_id:memberId})}>Split visit</button>
				{:else}
					<p>Splitting needs two or more tracks or signals.</p>
				{/if}
				{#if targets.length}
					<label>Merge entire visit into
						<select bind:value={targetId}>
							<option value="">Choose a closed visit</option>
							{#each targets as item}<option value={item.visit_id}>{destination(item)}</option>{/each}
						</select>
					</label>
					<button class="control" disabled={!target} onclick={() => review({action:'merge',target:targetId,target_revision:target.revision})}>Merge visits</button>
				{/if}
				<p>Only closed visits shown here can be selected. To see more, clear filters or load older visits.</p>
			</details>
		{/if}
	</aside>
	<section aria-label="Visit sequence">
		<h3>Sequence <span>{visit.observations.length} {visit.observations.length === 1 ? 'observation' : 'observations'}</span></h3>
		<ol>
			{#each visit.observations as item (item.id)}
				<li class:gap={item.kind === 'gap'}>
					<time datetime={item.observed_at}>
						{day(item.observed_at) !== day(visit.started_at) ? day(item.observed_at) : ''} {time(item.observed_at)}
					</time>
					{#if item.kind === 'gap'}
						<strong><CircleAlert size={16}/> Coverage gap</strong>
						<p>Video coverage was interrupted. Duration unknown.</p>
					{:else}
						<strong>
							{#if item.kind === 'sound'}<AudioLines size={16}/> Sound · {/if}
							{members.get(item.member_id).name}{item.ha_state ? ' · ' + item.ha_state : ''}
						</strong>
						{#if item.validity === 'late'}<p>Received late</p>{/if}
						{#if item.face}
							<p>{label(item.face.outcome)}
								{#if item.face.person_id}
									· <a href={'/people/' + item.face.person_id}>{people.find(p => p.id === item.face.person_id)?.name || 'View profile'}</a>
								{/if}
							</p>
							<p>{explainFace(item.face)}</p>
							<p>{reviews.get(item.id)}</p>
						{/if}
						{#each item.spatial as fact}
							<p>{label(fact.kind)} · {fact.zone || fact.line}
								{fact.direction ? ' · ' + words(fact.direction) : ''}
								{fact.duration_ms != null ? ' · ' + fact.duration_ms / 1000 + 's' : ''}</p>
						{/each}
					{/if}
				</li>
			{/each}
		</ol>
	</section>
</div>

<!-- A queued close event can arrive after another confirmation opens. -->
<dialog bind:this={dialog} aria-labelledby="edit-title" onclose={event => { if (!event.currentTarget.open) change = null; }}>
	{#if change}
		<h3 id="edit-title">{change.action === 'split' ? 'Split this visit?' : 'Merge both visits?'}</h3>
		<p>{visit.camera} · {destination(visit)} · Revision {visit.revision}</p>
		{#if change.action === 'split'}
			<p>Move {subject(memberId)} to a new visit. All other tracks and signals stay here.</p>
		{:else}
			<p>Move all tracks, signals and gaps into {destination(target)} · Revision {target.revision}. The original visit will leave the list.</p>
		{/if}
		<p>Face labels stay unchanged.</p>
		<div class="actions">
			<button class="control" onclick={() => dialog.close()}>Cancel</button>
			<button class="control apply" onclick={() => { dialog.close(); save(change); }}>Confirm {change.action}</button>
		</div>
	{/if}
</dialog>

<style>
	.detail { display:grid; grid-template-columns:minmax(0,1fr) minmax(0, .93fr); gap:var(--gap); padding:clamp(14px,2vw,1.65rem); }
	aside { grid-column:2; grid-row:1; min-width:0; padding-left:var(--gap); border-left:1px solid var(--edge); }
	h3, strong, .actions { display:flex; align-items:center; gap:.4rem; flex-wrap:wrap; }
	h3 { font-size:1.04rem; margin:1.25rem 0 .45rem; }
	h3:first-child { margin-top:0; }
	span, time { color:var(--muted); font-size:.85rem; font-weight:500; }
	time { display:block; margin-bottom:.3rem; font-variant-numeric:tabular-nums; }
	p { color:var(--secondary); line-height:1.5; margin:.3rem 0; font-size:.92rem; }
	a, summary { color:var(--accent); }
	a { text-decoration:underline; }
	summary { cursor:pointer; padding:.8rem 0; font-weight:610; }
	label { margin:.85rem 0 .35rem; }
	ol { list-style:none; padding-top:.8rem; }
	li { position:relative; padding:0 0 1.2rem 1.2rem; margin-left:.4rem; border-left:2px solid var(--strong-edge); }
	li:last-child { border-color:transparent; padding-bottom:0; }
	li::before { content:''; position:absolute; left:-.38rem; top:.26rem; width:.64rem; height:.64rem; border-radius:50%; background:var(--accent); box-shadow:0 0 0 4px var(--panel); }
	.gap::before { background:var(--amber); }
	.overview { padding:clamp(14px,2vw,1.65rem); padding-bottom:0; }
	.report { margin-bottom:1rem; }
	.report strong { color:var(--accent); }
	.warning, .gap strong { color:var(--amber); }
	dialog { width:min(92%,28rem); padding:1.4rem; }
	dialog p { margin:.9rem 0; }
	.actions { justify-content:flex-end; }
	@container (max-width:50rem) {
		.detail { display:flex; flex-direction:column; }
		aside { border:0; border-bottom:1px solid var(--edge); padding:0 0 .8rem; }
	}
</style>
