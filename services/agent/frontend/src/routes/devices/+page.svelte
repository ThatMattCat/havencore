<script>
	import { onMount } from 'svelte';
	import { page } from '$app/state';
	import { goto } from '$app/navigation';
	import { Search, RefreshCw, Cpu, Zap, Clapperboard } from '$lib/icons';
	import StatusBadge from '$lib/components/StatusBadge.svelte';
	import { getEntities, getAutomations, getScenes } from '$lib/api';
	import { homeDomains } from '$lib/domains';

	let entities = $state([]);
	let automations = $state([]);
	let scenes = $state([]);
	let loading = $state(true);
	let failed = $state([]);
	let query = $state('');
	let section = $state('Entities');
	let domain = $derived(page.url.searchParams.get('domain') || '');
	let activeOnly = $state(false);
	// Match /ha/entities/summary, but use the same snapshot as the search results.
	const active = new Set(['on', 'playing', 'open', 'home', 'active']);
	let domains = $derived.by(() => {
		const counts = new Map();
		for (const item of entities) {
			const key = item.domain;
			if (!key) continue;
			if (!counts.has(key)) counts.set(key, {domain: key, active: 0, total: 0});
			const group = counts.get(key);
			group.total++;
			if (active.has(item.state?.toLowerCase())) group.active++;
		}
		return homeDomains({domains: [...counts.values()]});
	});
	let current = $derived(domains.find(d => d.domain === domain));
	const tabs = [
		{label: 'Entities', icon: Cpu},
		{label: 'Automations', icon: Zap},
		{label: 'Scenes', icon: Clapperboard}
	];

	let results = $derived.by(() => {
		const filter = query.trim().toLowerCase();
		const list = section === 'Automations' ? automations : section === 'Scenes' ? scenes : entities;
		return list.filter(item =>
			(section !== 'Entities' || !domain || item.domain === domain) &&
			(!activeOnly || active.has(item.state?.toLowerCase())) &&
			[item.friendly_name, item.entity_id, item.state].some(value => value?.toLowerCase().includes(filter))
		);
	});
	let limit = $state(60);

	function reset() {
		query = '';
		activeOnly = false;
		limit = 60;
	}
	function choose(value) {
		const url = new URL(page.url);
		if (value) url.searchParams.set('domain', value);
		else url.searchParams.delete('domain');
		goto(url, {replaceState: true, noScroll: true, keepFocus: true});
		reset();
	}

	async function refresh() {
		loading = true;
		failed = [];
		// The HA proxy reads all states even for one domain. Filter one
		// snapshot locally, including when switching types in quick succession.
		const [rows, auto, scene] = await Promise.all([
			getEntities().catch(() => null),
			getAutomations().catch(() => null),
			getScenes().catch(() => null)
		]);
		entities = rows?.entities ?? [];
		automations = auto?.automations ?? [];
		scenes = scene?.scenes ?? [];
		if (!rows) failed.push('Entities');
		if (!auto) failed.push('Automations');
		if (!scene) failed.push('Scenes');
		loading = false;
	}

	onMount(refresh);
</script>

<div class="devices">
	<header>
		<h1>Devices</h1>
		<button class="refresh" onclick={refresh} disabled={loading}><RefreshCw size={16}/>Refresh</button>
	</header>
	<div class="tabs">
		{#each tabs as tab}
			<button aria-pressed={section === tab.label} onclick={() => { section = tab.label; reset(); }}>
				<tab.icon size={17}/>{tab.label}
			</button>
		{/each}
	</div>
	{#if loading}
		<p role="status">Loading devices…</p>
	{:else}
		{#if failed.length}
			<p role="alert">Unavailable · {failed.join(', ')}. Check Home Assistant and refresh.</p>
		{/if}
		<div class="layout" class:with-types={section === 'Entities'}>
			{#if section === 'Entities'}
				<aside>
					<h2>Device types</h2>
					<button aria-pressed={!domain} onclick={() => choose('')}><Cpu size={17}/>All entities <span>{entities.length}</span></button>
					{#each domains as d}
						<button aria-pressed={d.domain === domain} onclick={() => choose(d.domain)}>
							<d.icon size={17}/>{d.label}<span>{d.active} / {d.total}</span>
						</button>
					{/each}
					<small>Active / total</small>
				</aside>
				<select aria-label="Device type" value={domain} onchange={e => choose(e.currentTarget.value)}>
					<option value="">All entities ({entities.length})</option>
					{#if domain && !current}<option value={domain}>{domain} (0)</option>{/if}
					{#each domains as d}<option value={d.domain}>{d.label} · {d.active} / {d.total} active</option>{/each}
				</select>
			{/if}
			<section>
				<div class="filter">
					<label class="search">
						<Search size={18}/>
						<input type="search" placeholder="Search by name, ID or state" aria-label="Search {section.toLowerCase()}" bind:value={query} oninput={() => limit = 60}/>
					</label>
					{#if section !== 'Scenes'}
						<label><input type="checkbox" bind:checked={activeOnly} />Active only</label>
					{/if}
				</div>
				{#if !failed.includes(section)}
					<h2>{section === 'Entities' ? current?.label || domain || 'All entities' : section} <span>{results.length}</span></h2>
					<div class="grid">
						{#each results.slice(0, limit) as item}
							{@const state = item.state?.toLowerCase() || 'unknown'}
							<article>
								<div>
									<h3>{item.friendly_name || item.entity_id}</h3>
									{#if section !== 'Scenes'}
										<StatusBadge status={active.has(state) ? 'healthy' : state === 'unavailable' ? 'unhealthy' : 'unknown'} label={item.state || 'Unknown'}/>
									{/if}
								</div>
								{#if item.friendly_name}<code>{item.entity_id}</code>{/if}
								{#if section === 'Automations'}
									<small>Last triggered · {item.last_triggered ? new Date(item.last_triggered).toLocaleString() : 'Never'}</small>
								{:else if item.last_changed}
									<small>Changed · {new Date(item.last_changed).toLocaleString()}</small>
								{/if}
							</article>
						{:else}
							<p role="status">No {section.toLowerCase()} {query || activeOnly ? 'match these filters.' : 'found.'}</p>
						{/each}
					</div>
					{#if results.length > limit}<button class="more" onclick={() => limit += 60}>Show more ({results.length - limit} left)</button>{/if}
				{/if}
			</section>
		</div>
	{/if}
</div>

<style>
	.devices { container-type: inline-size; }
	header, button, .tabs, .filter, label, article div { display: flex; align-items: center; gap: 10px; }
	header, .filter, article div { justify-content: space-between; flex-wrap: wrap; }
	h1 { font-size: 27px; font-weight: 640; }
	h2 { font-size: 16px; font-weight: 610; letter-spacing: -.02em; margin-bottom: 14px; text-transform: capitalize; }
	h3 { font-size: 15px; font-weight: 580; }
	button { color: var(--secondary); font-size: 14px; padding: 11px 14px; border-radius: 10px; font-weight: 520; }
	.refresh, .more, aside, article, .search, select { background: var(--panel); border: 1px solid var(--edge); }
	.tabs { margin: 20px 0; border-bottom: 1px solid var(--edge); gap: 6px; }
	.tabs button { border-radius: 0; border-bottom: 2px solid transparent; }
	.tabs button[aria-pressed=true] { color: var(--accent); border-color: var(--accent); }
	button:hover { background: var(--hover); color: var(--heading); }
	.layout, .grid { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--gap); }
	.with-types { grid-template-columns: clamp(222px, 23%, 282px) minmax(0, 1fr); }
	aside { padding: 12px; align-self: start; border-radius: var(--radius); }
	aside h2 { margin: 8px 12px 15px; }
	aside button { width: 100%; text-transform: capitalize; overflow-wrap: anywhere; text-align: left; padding: 12px; }
	aside button[aria-pressed=true] { background: var(--selected); color: var(--accent); }
	span { font-size: 12px; color: var(--muted); margin-left: auto; white-space: nowrap; }
	h2 span { margin-left: 5px; }
	aside small { text-align: right; padding: 0 12px 5px; }
	select { display: none; color: var(--heading); width: 100%; }
	.filter { margin-bottom: 20px; gap: 15px; }
	label, p { font-size: 14px; color: var(--secondary); }
	[role=alert] { color: var(--amber); margin: 16px 0; }
	.search, select { flex: 1 1 220px; border-radius: 12px; padding: 0 15px; height: 45px; }
	.search:focus-within { border-color: var(--accent); }
	input[type=search] { flex: 1; border: none; outline: none; color: var(--heading); background: transparent; }
	input[type=checkbox] { width: 17px; height: 17px; }
	.grid { grid-template-columns: repeat(auto-fill, minmax(min(100%, 260px), 1fr)); gap: 12px; }
	article { border-radius: 14px; padding: 17px; overflow-wrap: anywhere; }
	small, code { display: block; font-size: 12px; color: var(--muted); margin-top: 10px; }
	code { font-size: 11.5px; color: var(--secondary); }
	.more { margin: 16px auto; }
	@container (max-width: 720px) {
		aside { display: none; }
		.with-types { grid-template-columns: minmax(0, 1fr); }
		select { display: block; }
	}
	@container (max-width: 440px) {
		.tabs button { font-size: 13px; flex: 1; justify-content: center; gap: 5px; padding: 12px 0; }
		.filter { gap: 12px; }
		.search { flex-basis: 100%; }
	}
	@container (max-width: 340px) { .tabs :global(svg) { display: none; } }
</style>
