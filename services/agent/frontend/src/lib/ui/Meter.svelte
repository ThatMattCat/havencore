<script>
	// How full something is, as a bar. `value` and `max` are in one unit;
	// `label` names what is measured and `text` says it in words ("61 of
	// 1,800 GB"). Nearly full (nine tenths) turns it amber.
	let { value = 0, max = 0, label, text = '' } = $props();
	const part = $derived(max > 0 ? Math.min(1, Math.max(0, value / max)) : 0);
</script>

<span
	class="ui meterbar" class:warn={part >= 0.9} role="meter" aria-label={label}
	aria-valuemin="0" aria-valuemax={max} aria-valuenow={Math.min(value, max)} aria-valuetext={text || undefined}
><i style:width="{part > 0 ? Math.max(1, part * 100) : 0}%"></i></span>
