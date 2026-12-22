<script>
	import { onMount } from 'svelte';
	import { listDetections } from '$lib/api';
	import { activityStatus, activityTitle, needsReview, noFace } from '$lib/detections';
	import { namedMatch } from '$lib/faceReview';
	import FaceReview from '$lib/components/FaceReview.svelte';
	import DetectionPhoto from '$lib/components/DetectionPhoto.svelte';

	let detections = $state([]);
	let loading = $state(true);
	let error = $state('');
	let limit = $state(50);
	let cameraFilter = $state('');
	let stateFilter = $state(''); // '' | 'auto' | 'confirmed' | 'rejected' | 'pending'
	let selected = $state(null);
	let message = $state('');
	let ready = $state({});
	let failed = $state({});
	const reviewable = (d) => needsReview(d) && !failed[d.id];
	let count = $derived(detections.filter(reviewable).length);
	let revision = 0;

	async function refresh() {
		const current = ++revision;
		loading = true;
		error = '';
		failed = {};
		ready = {};
		message = '';
		try {
			const rows = await listDetections({
				limit,
				camera: cameraFilter || undefined,
				review_state: stateFilter || undefined,
			});
			if (current === revision) detections = rows;
		} catch (e) {
			if (current === revision) error = e.message ?? String(e);
		}
		if (current === revision) loading = false;
	}

	function formatTime(iso) {
		if (!iso) return '';
		const d = new Date(iso);
		return `${d.toLocaleDateString()} ${d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }).replaceAll(' ', '\u00a0')}`;
	}

	function shortCamera(entity) {
		// camera.front_duo_3_clear → front_duo_3
		return entity.replace(/^camera\./, '').replace(/_(clear|fluent|main|sub)$/, '');
	}

	function formatDemographic(d) {
		// Informational only — InsightFace estimates from the genderage
		// submodel. Hidden when no face was detected (no_face events).
		if (d.age == null && !d.sex) return null;
		const parts = [];
		if (d.sex) parts.push(d.sex);
		if (d.age != null) parts.push(`~${d.age}`);
		return parts.join(' ');
	}

	function reviewed(result, issue) {
		selected = null;
		if (issue) {
			detections = [];
			error = issue;
		} else {
			refresh();
			message = result;
		}
	}

	onMount(refresh);
</script>

<div class="page">
	<header class="page-header">
		<div>
			<h1 class="page-title">Face events</h1>
			<p class="page-subtitle">The face service keeps poor views here. Review visit crops separately in Camera visits.</p>
		</div>
		<nav class="sub-nav" aria-label="People">
			<a href="/people">Known</a>
			<a href="/people/detections" class="active" aria-current="page">Face events</a>
			<a href="/people/unknowns">Needs review</a>
		</nav>
	</header>

	<div class="filter-row">
		<input
			type="text"
			placeholder="Filter by camera entity"
			aria-label="Camera entity"
			bind:value={cameraFilter}
			onchange={refresh}
		/>
		<select aria-label="Review state" bind:value={stateFilter} onchange={refresh}>
			<option value="">All states</option>
			<option value="auto">Automatic</option>
			<option value="confirmed">Confirmed</option>
			<option value="rejected">Ignored</option>
			<option value="pending">Pending</option>
		</select>
		<select aria-label="Row limit" bind:value={limit} onchange={refresh}>
			<option value={20}>20 rows</option>
			<option value={50}>50 rows</option>
			<option value={100}>100 rows</option>
			<option value={200}>200 rows</option>
		</select>
		<button onclick={refresh} disabled={loading}>{loading ? 'Refreshing...' : 'Refresh'}</button>
	</div>

	{#if message}<p role="status" class="result">{message}</p>{/if}
	{#if error}
		<div class="error-banner" role="alert">{error}</div>
	{:else if loading}
		<p class="muted">Loading...</p>
	{:else if detections.length === 0}
		<p class="muted">No activity matches these filters.</p>
	{:else}
		<p class="summary" role="status">Events shown · {detections.length} &nbsp; Needs review · {count}</p>
		{#if detections.some(d => d.review_eligible == null)}
			<p class="muted">Some events lack review information and appear only in Face events.</p>
		{/if}
		<div class="list">
			{#each detections as d (d.id)}
				{@const review = reviewable(d)}
				<article class="row">
					<DetectionPhoto event={d} onready={() => (ready[d.id] = true)} onmissing={() => (failed[d.id] = true)} />
					<div class="body">
						<div class="line top">
							{#if d.person_id}
								<a href={`/people/${d.person_id}`} class="name">{activityTitle(d)}</a>
							{:else}
								<span class="name">{activityTitle(d)}</span>
							{/if}
							<span class="state" class:review class:confirmed={d.review_state === 'confirmed'}>
								{activityStatus(d, review)}
							</span>
						</div>
						<div class="line">
							<span class="cam">{shortCamera(d.camera)}</span>
							<span class="muted">·</span>
							<span class="time">{formatTime(d.captured_at)}</span>
						</div>
						{#if !noFace(d)}
							<div class="line meta">
								{#if d.confidence != null}
									<span>Match score {d.confidence.toFixed(2)}</span>
								{/if}
								{#if d.quality_score != null}
									<span>Quality {d.quality_score.toFixed(2)}</span>
								{/if}
								{#if formatDemographic(d)}
									<span class="demo" title="InsightFace estimate — display only">{formatDemographic(d)}</span>
								{/if}
								{#if d.embedding_contributed}
									<span class="contrib">Reference added</span>
								{/if}
							</div>
						{/if}
						{#if (review && ready[d.id]) || namedMatch(d) || (d.review_eligible === false && d.review_state === 'rejected')}
							<button class="inspect" onclick={() => (selected = d)}>
								{d.review_state === 'rejected' || d.snapshot_available === false ? 'Check for undo' : 'Review face'}
							</button>
						{/if}
					</div>
				</article>
			{/each}
		</div>
	{/if}
</div>

{#if selected}
	<FaceReview event={selected} onclose={() => (selected = null)} onresult={reviewed} />
{/if}

<style>
	.page {
		overflow-wrap:anywhere;
		max-width: 1100px;
		margin: 0 auto;
	}
	.page-header {
		display: flex;
		justify-content: space-between;
		align-items: flex-end;
		gap: 16px;
		margin-bottom: 20px;
	}
	.page-title {
		font-size: 1.6875rem;
		font-weight: 600;
		color: var(--heading);
	}
	.page-subtitle {
		color: var(--muted);
		font-size: 0.8125rem;
		margin-top: 2px;
	}
	.filter-row {
		display: flex;
		gap: 8px;
		align-items: center;
		margin-bottom: 16px;
		flex-wrap: wrap;
	}
	.filter-row input,
	.filter-row select {
		background: var(--panel);
		border: 1px solid var(--edge);
		color: var(--text);
		padding: 8px 10px;
		border-radius: 6px;
		font-size: 0.8125rem;
	}
	.filter-row input {
		flex: 1;
		min-width: min(100%, 240px);
	}
	.result { color: var(--mint); margin-bottom: 12px; overflow-wrap: anywhere; }
	.inspect { min-height: 44px; align-self: flex-start; margin-top: 4px; }
	.inspect:hover { background: var(--strong-edge); }
	.inspect, .filter-row button {
		background: var(--edge);
		color: var(--text);
		border: 0;
		padding: 8px 14px;
		border-radius: 6px;
		font-size: 0.8125rem;
		cursor: pointer;
	}
	.error-banner {
		background: rgba(239, 68, 68, 0.08);
		border: 1px solid rgba(239, 68, 68, 0.4);
		color: #fca5a5;
		padding: 10px 14px;
		border-radius: 8px;
		margin-bottom: 16px;
		font-size: 0.8125rem;
	}
	.muted {
		color: var(--muted);
		font-size: 0.8125rem;
	}
	.list {
		margin-top: 12px;
		display: flex;
		flex-direction: column;
		gap: 8px;
	}
	.row {
		display: flex;
		flex-wrap: wrap;
		gap: 14px;
		background: var(--panel);
		border: 1px solid var(--edge);
		border-radius: 10px;
		padding: 10px;
	}
	.body {
		flex: 1 1 11rem;
		display: flex;
		flex-direction: column;
		justify-content: center;
		gap: 4px;
	}
	.line {
		display: flex; flex-wrap: wrap;
		gap: 10px;
		align-items: center;
		font-size: 0.8125rem;
		color: var(--secondary);
	}
	.line.top {
		gap: 12px;
	}
	.name {
		font-weight: 600;
		color: var(--text);
	}
	.summary {
		color: var(--secondary);
		font-size: 0.875rem;
	}
	.cam {
		font-family: ui-monospace, SFMono-Regular, monospace;
		font-size: 0.75rem;
		color: var(--accent);
	}
	.time {
		color: var(--muted);
		font-size: 0.75rem;
	}
	.meta {
		font-size: 0.6875rem;
		color: var(--muted);
		gap: 14px;
	}
	.contrib {
		color: var(--mint);
	}
	.demo {
		color: #94a3b8;
		font-variant-numeric: tabular-nums;
	}
	.state {
		font-size: 0.6875rem;
		padding: 2px 8px;
		border-radius: 10px;
		font-weight: 500;
		background: var(--edge);
	}
	.confirmed {
		background: rgba(34, 197, 94, 0.15);
		color: var(--mint);
	}
	.review {
		background: rgba(251, 191, 36, 0.15);
		color: var(--amber);
	}
	.body { min-width: 0; overflow-wrap: anywhere; }
	@media(max-width: 630px) {
		.row { gap: 10px; }
		.line, .line.top { gap: 5px; }
		.filter-row input, .filter-row select, .filter-row button { min-height: 44px; }
		.filter-row input { flex-basis: 100%; }
	}
</style>
