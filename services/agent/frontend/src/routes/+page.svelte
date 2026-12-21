<script>
	import { onMount } from 'svelte';
	import {
		RefreshCw, ArrowUpRight, Cpu, Brain, Wrench, Zap, Activity, ShieldCheck, Database,
		Bot, Server, Network, MessagesSquare, ChevronRight, House, MessageSquare, CircleAlert
	} from '$lib/icons';
	import { getStatus, getTools, listConversations, getEntitySummary, getMetricSummary, getConversationDeviceName } from '$lib/api';
	import { homeDomains } from '$lib/domains';
	import ActivityChart from '$lib/components/ActivityChart.svelte';
	import DashboardHero from './DashboardHero.svelte';

	const budget = 1500;
	const requests = {
		status: getStatus,
		tools: getTools,
		conversations: signal => listConversations(5, 0, signal),
		home: getEntitySummary,
		metrics: signal => getMetricSummary(7, signal),
		memory: read('/api/memory/stats'),
		reviews: read('/api/memory/runs?limit=1'),
		autonomy: read('/api/autonomy/status'),
		events: read('/api/autonomy/events/summary'),
		agenda: read('/api/autonomy/items')
	};

	let data = $state({});
	let pending = $state(false);
	let updated = $state(null);
	let controller;
	let status = $derived(data.status);
	let memory = $derived(data.memory);
	let engine = $derived(data.autonomy);
	let mqtt = $derived(data.events?.mqtt);
	let topicCount = $derived(mqtt?.subscribed_topics?.length ?? 0);
	let domains = $derived(homeDomains(data.home));
	let connected = $derived(status?.mcp?.connected_servers?.length ?? 0);
	let configured = $derived(status?.mcp?.configured_servers?.length ?? 0);
	let failed = $derived(Object.keys(status?.mcp?.failed_servers ?? {}));
	let checks = $derived([
		{ name: 'Agent', icon: Bot, ok: status?.agent?.healthy },
		{ name: 'Local vLLM', icon: Cpu, ok: status?.llm?.healthy },
		{ name: 'Database', icon: Database, ok: status?.database?.connected, label: 'Connected' },
		{ name: 'MCP servers', icon: Server, ok: connected > 0 && configured === connected && !failed.length, value: connected + ' / ' + configured + ' connected' },
		{ name: 'Autonomy', icon: Zap, independent: true, ok: engine?.running && !engine?.paused, value: engine?.paused ? 'Paused' : engine?.running ? 'Running' : 'Stopped' }
	]);
	let healthy = $derived(checks.every(c => c.ok));
	let serverCount = $derived(Object.keys(data.tools?.tools_by_server ?? {}).length);
	let stats = $derived([
		{
			icon: Cpu, title: 'Home entities', href: '/devices', tone: 'blue',
			value: data.home && domains.reduce((n, d) => n + d.total, 0),
			detail: domains.reduce((n, d) => n + d.active, 0) + ' active'
		},
		{
			icon: Brain, title: 'Memories', href: '/memory', tone: 'accent',
			value: memory && memory.l2_count + memory.l3_count + memory.l4_count,
			detail: memory?.pending_proposals ? memory.pending_proposals + ' to review' : 'All tiers'
		},
		{
			icon: Zap, title: 'Agenda items', href: '/autonomy', tone: 'amber',
			value: data.agenda?.items?.length, detail: engine ? engine.runs_last_hour + (engine.runs_last_hour === 1 ? ' run in 1h' : ' runs in 1h') : ''
		},
		{
			icon: Wrench, title: 'Available tools', href: '/system', tone: 'mint',
			value: data.tools?.total, detail: serverCount + (serverCount === 1 ? ' server' : ' servers')
		}
	]);

	function read(path) {
		return async signal => {
			const response = await fetch(path, { signal });
			if (!response.ok) throw new Error('Unavailable');
			return response.json();
		};
	}

	async function refresh() {
		if (pending) return;
		pending = true;
		controller = new AbortController();
		const timeout = setTimeout(() => controller.abort(), 15000);
		// Render each source as soon as it responds. A failed refresh also clears
		// the old result so a stale healthy indicator cannot survive an outage.
		await Promise.all(Object.entries(requests).map(async ([key, request]) => {
			try {
				const result = await request(controller.signal);
				data[key] = result?.error ? null : result;
			} catch {
				data[key] = null;
			}
		}));
		clearTimeout(timeout);
		updated = new Date();
		pending = false;
	}

	onMount(() => {
		refresh();
		function revisit() {
			if (!document.hidden && updated && Date.now() - updated.getTime() >= 60000) refresh();
		}
		document.addEventListener('visibilitychange', revisit);
		return () => {
			document.removeEventListener('visibilitychange', revisit);
			controller.abort();
		};
	});

	function formatTime(value) {
		if (!value) return 'Never';
		return new Date(value).toLocaleString(undefined, {month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit'});
	}
</script>

{#snippet heading(title, Icon, href, link)}
	<header class="panel-heading">
		<h2><Icon size={20} strokeWidth={1.8}/>{title}</h2>
		<a href={href} aria-label={link} title={link}>{link}<ArrowUpRight size={16}/></a>
	</header>
{/snippet}

{#snippet unavailable(source)}
	<div class="empty" role="status">
		{#if source === undefined}Loading…
		{:else}<CircleAlert size={18}/>Unavailable <button onclick={refresh} disabled={pending}>Retry</button>{/if}
	</div>
{/snippet}

<div class="dashboard">
	<header class="page-top">
		<h1>Dashboard</h1>
		<a class="health" class:ok={healthy} href="/system">
			<span></span>
			{#if !updated && pending}Checking services
			{:else if !status}Status unavailable
			{:else if healthy}Core services online
			{:else}Check services{/if}
		</a>
		<button class="refresh" aria-busy={pending} aria-label="Refresh dashboard" title={updated ? 'Refresh · Last checked ' + formatTime(updated) : 'Refresh'} onclick={refresh} disabled={pending}>
			<RefreshCw size={17}/>
		</button>
	</header>

	<DashboardHero name={status?.agent?.name || 'Selene'} />

	<div class="stats">
		{#each stats as stat}
			<a class="stat" href={stat.href} style:--tone={'var(--' + stat.tone + ')'}>
				<div class="label"><span><stat.icon size={19} strokeWidth={1.9}/></span>{stat.title}<ArrowUpRight size={16}/></div>
				<div class="value">
					<strong>{stat.value?.toLocaleString() ?? '—'}</strong>
					{stat.value == null ? pending ? 'Loading…' : 'Unavailable' : stat.detail}
				</div>
			</a>
		{/each}
	</div>

	<div class="overview">
		<section class="panel">
			{@render heading('Agent activity', Activity, '/metrics', 'Metrics')}
			{#if data.metrics}
				<ActivityChart summary={data.metrics}/>
			{:else}
				{@render unavailable(data.metrics)}
			{/if}
		</section>

		<section class="panel">
			{@render heading('System health', ShieldCheck, '/system', 'System')}
			{#each checks as check}
				{@const source = check.independent ? engine : status}
				<div class="row">
					<check.icon size={17}/>{check.name}
					<span class="state" class:ok={source && check.ok}>
						{source ? check.value ?? (check.ok ? check.label ?? 'Online' : 'Offline') : source === undefined ? '…' : 'Unavailable'}
					</span>
				</div>
			{/each}
			{#if failed.length}<p class="warn">Failed servers · {failed.join(', ')}</p>{/if}
		</section>

		<section class="panel">
			{@render heading('Recent conversations', MessagesSquare, '/history', 'History')}
			{#if data.conversations}
				{#each data.conversations.conversations as conv}
					<a class="row conversation" href={'/history?entry=' + conv.id}>
						<MessageSquare size={17} />
						<div>{getConversationDeviceName(conv) || conv.agent_name || 'Conversation'}<small>{formatTime(conv.created_at)}</small></div>
						<span>{conv.message_count} {conv.message_count === 1 ? 'message' : 'messages'}</span><ChevronRight size={16}/>
					</a>
				{:else}
					<div class="empty">No conversations yet. <a href="/chat">Start a chat</a></div>
				{/each}
			{:else}
				{@render unavailable(data.conversations)}
			{/if}
		</section>

		<section class="panel">
			{@render heading('Home overview', House, '/devices', 'Devices')}
			{#if data.home}
				<div class="domains">
					{#each domains as domain}
						<a class="row" href={'/devices?domain=' + encodeURIComponent(domain.domain)}>
							<domain.icon size={17}/>{domain.label}<span>{domain.active} / {domain.total} active</span>
						</a>
					{:else}
						<div class="empty">No entities found</div>
					{/each}
				</div>
			{:else}
				{@render unavailable(data.home)}
			{/if}
		</section>
	</div>

	<div class="details">
		<section class="panel">
			{@render heading('Memory', Brain, '/memory', 'Review')}
			{#if memory}
				<div class="row">L4 persistent <span>{memory.l4_count}</span></div>
				<div class="row">L3 consolidated <span>{memory.l3_count}</span></div>
				<div class="row">L2 episodic <span>{memory.l2_count}</span></div>
				<div class="row">L4 tokens <span class:warn={memory.l4_est_tokens > budget}>{memory.l4_est_tokens} / {budget}</span></div>
				<progress aria-label="L4 token budget" value={memory.l4_est_tokens} max={budget}></progress>
				<small>Last consolidation · {data.reviews ? formatTime(data.reviews.runs?.[0]?.triggered_at) : '—'}</small>
				{#if memory.pending_proposals}
					<a href="/memory" class="warn">{memory.pending_proposals} pending review →</a>
				{/if}
			{:else}
				{@render unavailable(memory)}
			{/if}
		</section>
		<section class="panel">
			{@render heading('Autonomy', Zap, '/autonomy', 'Manage')}
			{#if engine}
				<div class="row">Agenda items <span>{data.agenda?.items?.length ?? '—'}</span></div>
				<div class="row">Runs in the last hour <span>{engine.runs_last_hour}</span></div>
				<div class="row">MQTT <span>{!mqtt ? '—' : !mqtt.connected ? 'Offline' : topicCount === 1 ? '1 topic' : topicCount + ' topics'}</span></div>
				<div class="row">Deferred runs <span>{data.events?.deferred_runs_pending ?? '—'}</span></div>
				<small>Last dispatch · {formatTime(engine.last_dispatch_at)}</small>
			{:else}
				{@render unavailable(engine)}
			{/if}
		</section>
		<section class="panel">
			{@render heading('Tools by server', Network, '/system', 'Details')}
			{#if data.tools}
				<div class="domains">
					{#each Object.entries(data.tools.tools_by_server) as [server, tools]}
						<div class="row">{server}<span>{tools.length}</span></div>
					{:else}
						<div class="empty">No tools registered</div>
					{/each}
				</div>
			{:else}
				{@render unavailable(data.tools)}
			{/if}
		</section>
	</div>
</div>

<style>
	.dashboard { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--gap); container-type: inline-size; }
	.page-top, .panel-heading, .panel-heading h2, .health, .row, .label, .value, .panel-heading a, .empty { display: flex; align-items: center; gap: 10px; }
	.page-top { margin-bottom: 3px; }
	h1 { font-size: 27px; font-weight: 650; margin-right: auto; }
	.health { transition: none; font-size: 13px; font-weight: 500; color: var(--amber); margin-right: 10px; gap: 9px; }
	.health span, .state::before { display: inline-block; content: ''; width: 7px; height: 7px; background: currentColor; border-radius: 50%; }
	.health.ok span { box-shadow: 0 0 0 4px #57dcb012, 0 0 12px #57dcb044; }
	.refresh { height: 36px; width: 36px; border-radius: 10px; display: grid; place-items: center; background: var(--panel); border: 1px solid var(--edge); color: var(--secondary); }
	.refresh:hover { background: var(--hover); color: white; }
	.refresh:disabled :global(svg) { animation: rotate 1.3s linear infinite; }
	@keyframes rotate { to { transform: rotate(360deg); } }
	.stats, .overview, .details { display: grid; gap: var(--gap); }
	.stats { grid-template-columns: repeat(4, minmax(0, 1fr)); }
	.overview { grid-template-columns: minmax(0, 1.55fr) minmax(330px, 1fr); }
	.details { grid-template-columns: repeat(3, minmax(0, 1fr)); }
	.panel, .stat { background: var(--panel); border: 1px solid var(--edge); border-radius: var(--radius); padding: clamp(18px, 2cqw, 28px); min-width: 0; }
	.stat { padding: clamp(16px, 1.65cqw, 24px); transition: transform .2s ease; }
	.stat:hover { transform: translateY(-2px); background: var(--surface); border-color: color-mix(in srgb, var(--tone) 45%, transparent); }
	.label { font-size: 14px; font-weight: 550; color: var(--text); }
	.label span { flex-shrink: 0; width: 34px; height: 34px; display: grid; place-items: center; color: var(--tone); background: color-mix(in srgb, var(--tone) 13%, transparent); border-radius: 10px; }
	.label > :global(svg) { margin-left: auto; color: var(--muted); }
	.stat:hover .label > :global(svg) { color: var(--tone); }
	.value { font-size: 13px; color: var(--muted); margin-top: 13px; align-items: baseline; flex-wrap: wrap; gap: 2px 10px; }
	.value strong { font-size: clamp(28px, 2.8cqw, 38px); line-height: 1.15; color: var(--heading); font-weight: 640; letter-spacing: -.045em; }
	.panel-heading { justify-content: space-between; margin-bottom: 12px; flex-wrap: wrap; }
	h2 { font-size: 17px; font-weight: 630; letter-spacing: -.025em; }
	h2 :global(svg) { color: var(--accent); }
	.panel-heading a, .empty :is(a,button) { color: var(--accent); font-size: 13px; gap: 4px; font-weight: 540; }
	.panel-heading a:hover, .empty :is(a,button):hover, a.warn:hover { text-decoration: underline; }
	.empty { min-height: 112px; justify-content: center; color: var(--muted); font-size: 14px; flex-wrap: wrap; }
	.row { color: var(--text); font-size: 14px; padding-block: 10px; overflow-wrap: anywhere; }
	.row + .row { border-top: 1px solid var(--edge); }
	.row :global(svg) { color: var(--muted); }
	a.row:hover, a.row:hover :global(svg) { color: var(--accent); }
	.row span { color: var(--secondary); margin-left: auto; font-size: 13px; white-space: nowrap; font-variant-numeric: tabular-nums; }
	.row .state { display: inline-flex; align-items: center; gap: 7px; border-radius: 8px; color: var(--amber); background: #ffbd7012; padding: 4px 9px; font-size: 12px; font-weight: 550; }
	.state::before { width: 6px; height: 6px; }
	.row .state.ok { background: #57dcb012; }
	.row .state.ok, .health.ok { color: var(--mint); }
	.warn, .row .warn { font-size: 13px; color: var(--amber); margin-top: 8px; display: block; overflow-wrap: anywhere; }
	.conversation { padding-block: 9px; }
	small { display: block; color: var(--muted); font-size: 12px; margin-top: 3px; }
	.domains { max-height: 280px; overflow: auto; padding-right: 5px; }
	.domains a { text-transform: capitalize; }
	.domains span { text-transform: none; }
	.details .domains { max-height: 238px; }
	.details small { margin-top: 12px; }
	progress { display: block; width: 100%; height: 7px; border: 0; accent-color: var(--violet); }
	@container (max-width: 910px) {
		.stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
		.details { grid-template-columns: 1fr 1fr; }
		.details .panel:last-child { grid-column: 1 / -1; }
		.stat { padding: 14px 18px; }
		.value { margin-top: 8px; }
	}
	@container (max-width: 750px) {
		.overview { grid-template-columns: minmax(0, 1fr); }
		.details { grid-template-columns: minmax(0, 1fr); }
	}
	@container (max-width: 510px) {
		h1 { font-size: 22px; }
		.health { margin: 0; font-size: 12px; gap: 7px; }
		.refresh { width: 38px; height: 38px; }
		.stat { padding: 14px 12px; }
		.label { font-size: 13px; gap: 8px; }
		.label span { width: 29px; height: 29px; border-radius: 9px; }
		.label > :global(svg) { display: none; }
		.value { font-size: 12px; gap: 1px 7px; }
		.value strong { font-size: 24px; }
		.panel { padding: 16px; }
		h2 { font-size: 16px; }
		.conversation span { font-size: 12px; }
	}
	@container (max-width: 340px) {
		.page-top { gap: 6px; }
		h1 { font-size: 19px; }
		.health { font-size: 11px; }
		.label { gap: 5px; font-size: 12px; }
		.stat { padding: 12px 9px; }
		.value { flex-direction: column; }
		.panel { padding: 12px; }
		.row { font-size: 13px; gap: 6px; }
	}
</style>
