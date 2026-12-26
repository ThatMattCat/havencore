<script>
	// The fields behind the "More" filter chip of a People list: a range of
	// days, a quality step and (for a paged list) how many rows load at a time.
	// `values` are read with a schema of $lib/people/filters.js.
	let {
		values,
		onchange, // (patch) => void
		sizes = false, // offer the page size
		quality = true // offer the quality step; off where the page has it as chips
	} = $props();
</script>

<label>From
	<input class="field" type="date" value={values.from} max={values.to || undefined} onchange={(event) => onchange({ from: event.currentTarget.value })} />
</label>
<label>To
	<input class="field" type="date" value={values.to} min={values.from || undefined} onchange={(event) => onchange({ to: event.currentTarget.value })} />
</label>
{#if quality}
	<label>Face quality
		<select class="field" value={values.quality} onchange={(event) => onchange({ quality: event.currentTarget.value })}>
			<option value="">Any quality</option>
			<option value="low">Low · below 0.40</option>
			<option value="usable">Usable · 0.40 and up</option>
			<option value="good">Good · 0.65 and up</option>
		</select>
	</label>
{/if}
{#if sizes}
	<label>Load at a time
		<select class="field" value={values.limit} onchange={(event) => onchange({ limit: event.currentTarget.value })}>
			<option value="20">20 events</option>
			<option value="50">50 events</option>
			<option value="100">100 events</option>
			<option value="200">200 events</option>
		</select>
	</label>
{/if}
