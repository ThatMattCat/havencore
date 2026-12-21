<script>
	// The metrics API supplies two weeks of daily buckets along with its 7-day
	// averages. Use the database's day even if the client crosses midnight first.
	let { summary } = $props();
	let days = $state(14);
	let selected = $state(null);
	const label = new Intl.DateTimeFormat(undefined, { timeZone: 'UTC', month: 'short', day: 'numeric' });
	const weekday = new Intl.DateTimeFormat(undefined, { timeZone: 'UTC', weekday: 'short' });

	let series = $derived.by(() => {
		const counts = new Map(summary.per_day?.map(d => [d.day, d.turns]));
		const end = Date.parse(summary.server_day || new Date().toISOString().slice(0, 10));
		return Array.from({ length: days }, (_, i) => {
			const date = new Date(end - (days - i - 1) * 86400000);
			return { date, count: counts.get(date.toISOString().slice(0, 10)) ?? 0 };
		});
	});
	let step = $derived(Math.max(1, Math.ceil(Math.max(...series.map(d => d.count)) / 4)));
	let points = $derived(series.map((d, i) => ({
		...d, x: 100 * i / (days - 1), y: 100 - d.count * 25 / step
	})));
	let path = $derived(points.map(({ x, y }, i) => {
		if (!i) return 'M0 ' + y;
		const prev = points[i - 1];
		const dx = (x - prev.x) * .42;
		return 'C' + [prev.x + dx, prev.y, x - dx, y, x, y].join(' ');
	}).join(' '));
</script>

<div class="readout">
	<div aria-live="polite">
		<strong>{selected == null ? summary.turns_today : points[selected].count}</strong>
		<span>turns {selected == null ? 'today' : 'on ' + label.format(points[selected].date)}</span>
	</div>
	<div class="ranges">
		{#each [7, 14] as period}
			<button aria-pressed={days === period} onclick={() => { days = period; selected = null; }}>{period}d</button>
		{/each}
	</div>
</div>

<div class="chart">
	<div class="plot">
		{#each [4,3,2,1,0] as n}
			<div class="gridline" style:bottom={n * 25 + '%'}><span>{(n * step).toLocaleString()}</span></div>
		{/each}
		<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
			<defs>
				<linearGradient id="activity" x1="0" y1="0" x2="0" y2="1">
					<stop offset="0%" stop-color="#9a83ff" stop-opacity=".39"/>
					<stop offset="100%" stop-color="#8777ff" stop-opacity=".01"/>
				</linearGradient>
			</defs>
			<path d={path + ' L100 100 H0 Z'} fill="url(#activity)"/>
			<path d={path} stroke="#ab96ff" stroke-width="2.6" fill="none" vector-effect="non-scaling-stroke"/>
		</svg>
		<div role="group" aria-label="Daily turns" class="targets" onpointerleave={() => selected = null}>
			{#each points as point, i}
				<button aria-label={label.format(point.date) + ', ' + point.count + ' turns'}
					aria-pressed={selected === i} onclick={() => selected = i}
					onpointerenter={() => selected = i} onfocus={() => selected = i} onblur={() => selected = null}>
					<span class="point" class:highlight={selected === i || (selected == null && i === days - 1)} style:top={point.y + '%'}></span>
					{#if days === 7 || i % 2 === 1}
						<span class="date">{days === 7 ? weekday.format(point.date) : label.format(point.date)}</span>
					{/if}
				</button>
			{/each}
		</div>
	</div>
</div>

<style>
	.readout, .ranges { display: flex; align-items: center; }
	.readout { justify-content: space-between; margin: 14px 0 22px; color: var(--muted); font-size: 13px; gap: 10px; }
	strong { font-size: 28px; color: var(--heading); font-weight: 630; letter-spacing: -.04em; margin-right: 4px; }
	.ranges { background: var(--canvas); padding: 3px; border-radius: 9px; }
	.ranges button { padding: 6px 12px; font-weight: 580; font-size: 12px; border-radius: 7px; }
	.ranges button:hover { color: white; }
	.ranges [aria-pressed=true] { background: var(--selected); color: var(--accent); }
	.chart { container-type: inline-size; padding: 0 17px 26px 0; }
	.plot { height: 132px; position: relative; margin-left: 40px; }
	.gridline, svg { position: absolute; width: 100%; }
	.gridline { border-top: 1px dashed var(--strong-edge); }
	.gridline span, .date { position: absolute; color: var(--muted); font-size: 11px; white-space: nowrap; }
	.gridline span { right: calc(100% + 11px); transform: translateY(-55%); }
	svg { height: 100%; overflow: visible; }
	.targets { display: flex; height: 100%; }
	.targets button { flex: 1; position: relative; --center: 50%; }
	.targets button:first-child { flex: .5; --center: 0%; }
	.targets button:last-child { flex: .5; --center: 100%; }
	.targets button[aria-pressed=true]::before { content: ''; display: block; position: absolute; left: var(--center); top: 0; bottom: 0; border-left: 1px dashed var(--accent); }
	.point { position: absolute; left: var(--center); transform: translate(-50%, -50%); width: 6px; height: 6px; border-radius: 50%; background: #bcaaff; }
	.highlight { width: 10px; height: 10px; background: #ad92ff; border: 2px solid #eee7ff; box-shadow: 0 0 0 5px #aa91ff29; }
	.date { top: calc(100% + 10px); left: var(--center); transform: translateX(-50%); }
	@container (max-width: 365px) {
		.targets button:nth-child(4n) .date, .targets button:nth-child(2n):nth-last-child(even) .date { display: none; }
		.plot { margin-left: 33px; }
	}
</style>
