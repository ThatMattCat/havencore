<script>
	import { onMount } from 'svelte';
	import ActivityChart from '$lib/components/ActivityChart.svelte';
	import Card from '$lib/components/Card.svelte';
	import { getMetricSummary, getMetricTurns, getTopTools } from '$lib/api';

	let summary = $state(null);
	let turns = $state([]);
	let tools = $state([]);
	let loading = $state(true);
	let error = $state('');

	onMount(async () => {
		try {
			const [s, t, tp] = await Promise.all([
				getMetricSummary(7),
				getMetricTurns(50),
				getTopTools(7, 10),
			]);
			summary = s;
			turns = t.turns;
			tools = tp.tools;
		} catch (e) {
			error = e.message || String(e);
		} finally {
			loading = false;
		}
	});

	function formatTime(iso) {
		if (!iso) return '';
		return new Date(iso).toLocaleString();
	}

	function formatMs(n) {
		if (n < 1000) return `${n} ms`;
		return `${(n / 1000).toFixed(2)} s`;
	}

	function formatTokens(n) {
		if (n == null) return '–';
		if (n < 1000) return `${n}`;
		if (n < 1_000_000) return `${(n / 1000).toFixed(1)}k`;
		return `${(n / 1_000_000).toFixed(2)}M`;
	}

	function formatHitRate(rate) {
		if (rate == null) return '–';
		return `${(rate * 100).toFixed(1)}%`;
	}

	function groupByDevice(rows) {
		const m = new Map();
		for (const r of rows) {
			const key = r.device_name ?? '__unattributed__';
			const name = r.device_name ?? 'Unattributed';
			const e = m.get(key) ?? { name, count: 0, total_ms_sum: 0, last_ts: '' };
			e.count += 1;
			e.total_ms_sum += r.total_ms || 0;
			if (!e.last_ts || r.created_at > e.last_ts) e.last_ts = r.created_at;
			m.set(key, e);
		}
		return [...m.values()]
			.map((e) => ({
				name: e.name,
				count: e.count,
				avg_ms: Math.round(e.total_ms_sum / e.count),
				last_ts: e.last_ts,
				unattributed: e.name === 'Unattributed',
			}))
			.sort((a, b) => b.count - a.count);
	}

	let perDevice = $derived(groupByDevice(turns));
</script>

<div class="page">
	<h1>Metrics</h1>
	<p class="subtitle">Response times and tool usage over the past seven days.</p>

	{#if error}
		<div class="error">{error}</div>
	{:else if loading}
		<p class="muted" role="status">Loading metrics…</p>
	{:else}
	<div class="stats">
		<Card title="Turns today">
			<div class="stat">{summary?.turns_today ?? '–'}</div>
		</Card>
		<Card title="Average turn">
			<div class="stat">{summary ? formatMs(summary.avg_total_ms) : '–'}</div>
		</Card>
		<Card title="LLM latency">
			<div class="stat">{summary ? formatMs(summary.avg_llm_ms) : '–'}</div>
		</Card>
		<Card title="95th percentile">
			<div class="stat">{summary ? formatMs(summary.p95_total_ms) : '–'}</div>
		</Card>
		<Card title="Cache hit rate">
			<div class="stat">{summary ? formatHitRate(summary.cache_hit_rate) : '–'}</div>
			{#if summary && (summary.cache_read_total || summary.cache_create_total)}
				<div class="stat-sub">
					{formatTokens(summary.cache_read_total)} read / {formatTokens(summary.cache_create_total)} write
				</div>
			{/if}
		</Card>
	</div>

	<div class="row">
		<Card title="Agent activity">
			<ActivityChart {summary}/>
		</Card>

		<Card title="Top tools (7d)">
			{#if tools.length === 0}
				<p class="muted">No tool calls recorded yet.</p>
			{:else}
				<table class="table">
					<thead>
						<tr><th>Tool</th><th>Count</th><th>Avg ms</th></tr>
					</thead>
					<tbody>
						{#each tools as t}
							<tr>
								<td class="tool-name">{t.name}</td>
								<td>{t.count}</td>
								<td>{t.avg_ms}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			{/if}
		</Card>
	</div>

	<div class="row single">
		<Card title="Per-device activity (last {turns.length} turns)">
			{#if perDevice.length === 0}
				<p class="muted">No turns recorded yet.</p>
			{:else}
				<table class="table">
					<thead>
						<tr><th>Device</th><th>Turns</th><th>Avg ms</th><th>Last seen</th></tr>
					</thead>
					<tbody>
						{#each perDevice as d}
							<tr>
								<td class="device-name" class:unattributed={d.unattributed}>{d.name}</td>
								<td>{d.count}</td>
								<td>{d.avg_ms}</td>
								<td>{formatTime(d.last_ts)}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			{/if}
		</Card>
	</div>

	<Card title="Recent turns">
		{#if turns.length === 0}
			<p class="muted">No turns recorded yet. Send a chat message to populate metrics.</p>
		{:else}
			<div class="table-wrapper">
				<table class="table">
					<thead>
						<tr>
							<th>Time</th>
							<th>Device</th>
							<th>Total</th>
							<th>LLM</th>
							<th>Tools</th>
							<th>Iters</th>
							<th>Tools used</th>
						</tr>
					</thead>
					<tbody>
						{#each turns as t}
							<tr>
								<td>{formatTime(t.created_at)}</td>
								<td class="device-cell">
									{#if t.device_name}
										<span class="device-label">{t.device_name}</span>
									{:else if t.session_id}
										<span class="device-fallback">…{t.session_id.slice(-8)}</span>
									{:else}
										<span class="device-fallback">—</span>
									{/if}
								</td>
								<td>{formatMs(t.total_ms)}</td>
								<td>{formatMs(t.llm_ms)}</td>
								<td>{formatMs(t.tool_ms_total)}</td>
								<td>{t.iterations}</td>
								<td class="tools-used">
									{#each t.tool_calls as c}
										<span class="chip">{c.name}:{c.ms}ms</span>
									{/each}
								</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		{/if}
	</Card>
	{/if}
</div>

<style>
	h1 { font-size: 27px; font-weight: 600; color: var(--heading); }
	.subtitle { color: var(--muted); font-size: 14px; margin-bottom: 20px; }
	.error {
		background: rgba(239, 68, 68, 0.1);
		color: var(--danger);
		padding: 10px 12px;
		border-radius: 8px;
		font-size: 13px;
		margin-bottom: 16px;
	}
	.stats {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
		gap: 12px;
		margin-bottom: 16px;
	}
	.stat {
		font-size: 28px;
		font-weight: 700;
		color: var(--accent);
	}
	.stat-sub {
		margin-top: 4px;
		font-size: 11px;
		color: #94a3b8;
	}
	.row {
		display: grid;
		grid-template-columns: minmax(0, 1.4fr) minmax(300px, 1fr);
		gap: 16px;
		margin-bottom: 16px;
	}
	.row.single {
		grid-template-columns: 1fr;
	}
	@media (max-width: 900px) {
		.row { grid-template-columns: 1fr; }
	}
	.table {
		width: 100%;
		border-collapse: collapse;
		font-size: 13px;
	}
	.table th {
		text-align: left;
		color: var(--muted);
		font-weight: 500;
		padding: 10px 8px;
		border-bottom: 1px solid var(--edge);
	}
	.table td {
		overflow-wrap: anywhere;
		padding: 10px 8px;
		border-bottom: 1px solid var(--hover);
		color: var(--secondary);
	}
	.tool-name { color: var(--accent); }
	.device-name { color: var(--accent); font-weight: 500; }
	.device-name.unattributed { color: var(--muted); font-style: italic; font-weight: 400; }
	.device-cell { white-space: nowrap; }
	.device-label {
		color: var(--accent);
		background: var(--surface);
		border: 1px solid var(--edge);
		padding: 2px 8px;
		border-radius: 10px;
		font-size: 11px;
		font-weight: 500;
	}
	.device-fallback {
		color: var(--muted);
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 11px;
	}
	.tools-used {
		display: flex;
		flex-wrap: wrap;
		gap: 4px;
	}
	.chip {
		background: var(--selected);
		color: var(--secondary);
		padding: 2px 6px;
		border-radius: 10px;
		font-size: 11px;
	}
	.muted { color: var(--muted); font-size: 13px; }
	.table-wrapper { overflow-x: auto; }
</style>
