<script>
	// One day at a glance: a lane per camera, midnight to midnight, a tick
	// per event. A pointer aid only: every tick's event is also a row of the
	// list, so the strip is hidden from the keyboard and from screen readers.
	import { LEVEL_WORDS } from '$lib/ui/words.js';
	import { NIGHT_HOURS, strip, timeOf } from '$lib/cameras/list.js';

	let {
		events, // one day's events
		cameras, // the watched cameras, in order
		open = '',
		hrefFor,
		legend = false
	} = $props();

	const lanes = $derived(strip(events, cameras));
	const share = (hours) => `${(hours / 24) * 100}%`;
</script>

<div class="strip" aria-hidden="true">
	<div class="lanes">
		{#each lanes as lane (lane.id)}
			<span class="name" title={lane.name}>{lane.name}</span>
			<div class="lane" data-lane={lane.id}>
				<i class="dark" style:left="0" style:width={share(NIGHT_HOURS.until)}></i>
				<i class="dark" style:left={share(NIGHT_HOURS.from)} style:right="0"></i>
				{#each lane.ticks as tick (tick.id)}
					<a
						class="tick {tick.tone}" href={hrefFor(tick.id)} tabindex="-1" data-tick={tick.id} data-open={tick.id === open ? '' : null}
						style:left={`${tick.at * 100}%`} title={`${timeOf(tick.id)} · ${lane.name}${LEVEL_WORDS[tick.tone] ? ` · ${LEVEL_WORDS[tick.tone]}` : ''}`}
						data-sveltekit-noscroll
					></a>
				{/each}
			</div>
		{/each}
		<div class="hours"><span>00</span><span>06</span><span>12</span><span>18</span><span>24</span></div>
		{#if legend}
			<div class="legend"><span><i class="concern"></i>Concern</span><span><i class="notable"></i>Notable</span><span><i class="person"></i>Person</span><span><i></i>Quiet</span></div>
		{/if}
	</div>
</div>

<style>
	.strip { padding: 2px 10px 8px; }
	.lanes { display: grid; grid-template-columns: fit-content(84px) minmax(0, 1fr); gap: 3px 9px; align-items: center; }
	.name { font-size: 10.5px; color: var(--muted); line-height: 1.2; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
	.lane { position: relative; height: 9px; border-radius: 3px; background: #1a1e2d; }
	.dark { position: absolute; top: 0; bottom: 0; background: #11131d; border-radius: 3px; }
	.tick { position: absolute; top: 1px; bottom: 1px; width: 3px; margin-left: -1.5px; border-radius: 2px; background: #4a5172; }
	.tick::after { content: ''; position: absolute; inset: -5px -3px; }
	.tick:hover { background: #fff; z-index: 2; top: -2px; bottom: -2px; }
	.tick.person { background: var(--kind-person); }
	.tick.notable { background: var(--amber); top: -1px; bottom: -1px; z-index: 1; }
	.tick.concern { background: var(--danger); top: -2px; bottom: -2px; width: 4px; z-index: 1; }
	.tick[data-open] { box-shadow: 0 0 0 2px var(--panel), 0 0 0 3.5px #fff; z-index: 3; }
	.hours { grid-column: 2; display: flex; justify-content: space-between; font-size: 10.5px; color: #7a829e; font-variant-numeric: tabular-nums; margin-top: 1px; }
	.legend { grid-column: 2; display: flex; flex-wrap: wrap; gap: 4px 12px; font-size: 10.5px; color: var(--muted); margin-top: 6px; }
	.legend i { display: inline-block; width: 7px; height: 7px; border-radius: 2px; margin-right: 5px; background: #4a5172; }
	.legend i.concern { background: var(--danger); }
	.legend i.notable { background: var(--amber); }
	.legend i.person { background: var(--kind-person); }
	@media (max-width: 640px) {
		.legend { display: none; }
	}
</style>
