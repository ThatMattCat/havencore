<script>
	let {mode, current, path} = $props();
	let width = $state(0);
	let height = $state(0);

	// A separate polyline for each reliable run. Drop stationary duplicates
	// so the arrow at the last movement still has a direction.
	const strokes = $derived.by(() => {
		const lines = [];
		for (const point of path?.points ?? []) {
			if (point.start) lines.push([]);
			const line = lines.at(-1);
			const x = point.x * width, y = point.y * height;
			if (line.at(-1)?.[0] !== x || line.at(-1)?.[1] !== y) line.push([x,y]);
		}
		return lines;
	});
</script>

<div class="layer" aria-hidden="true" bind:clientWidth={width} bind:clientHeight={height}>
	{#if path && width && height}
		<svg viewBox={'0 0 ' + width + ' ' + height}>
			<defs>
				<marker id="direction" markerWidth="5" markerHeight="5" refX="4" refY="2.5" orient="auto">
					<path d="M0,0 L5,2.5 L0,5 L1.5,2.5Z"/>
				</marker>
			</defs>
			{#each strokes as line}
				{@const [x,y] = line[0]}
				<rect x={x-4} y={y-4} width="8" height="8"/>
				{#if line.length > 1}
					<polyline points={line.join(' ')} marker-end="url(#direction)"/>
				{/if}
			{/each}
		</svg>
	{:else}
		{#each current as {box:[left,top,right,bottom], title, name, detail, number}}
			{#if mode.boxes}
				<div class="box" style:left={left*100+'%'} style:top={top*100+'%'}
					style:width={(right-left)*100+'%'} style:height={(bottom-top)*100+'%'}></div>
			{/if}
			{#if mode.labels}
				<span style:--center={(left+right)*50+'%'} style:--top={top*100+'%'}>
					<b>{number}</b><em>{title}{name ? ' · ' + name : detail ? ' · ' + detail + '?' : ''}</em>
				</span>
			{/if}
		{/each}
	{/if}
</div>

<style>
	.layer, svg { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; overflow:hidden; }
	svg { fill:var(--mint); filter:drop-shadow(0 0 2px #000) drop-shadow(0 0 1px #000); }
	polyline { fill:none; stroke:var(--mint); stroke-width:3; stroke-linejoin:round; }
	rect { fill:white; }
	.box { position:absolute; border:2px solid var(--mint); box-shadow:0 0 0 1px #0c0e16, inset 0 0 0 1px #0c0e16; }
	span { position:absolute; width:max-content; max-width:min(100%,12rem); background:var(--canvas); color:white; font-size:.86rem; padding:.15rem .35rem; line-height:1.2rem; border-radius:4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
		left:var(--center); transform:translateX(calc(-1 * var(--center))); top:max(0%, calc(var(--top) - 1.5rem)); }
	em { font-style:normal; }
	b { display:none; }
	@container (max-width:15rem) {
		b { display:inline; }
		em { display:none; }
	}
</style>
