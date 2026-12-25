<script>
	// A status as a tinted pill with a dot. `tone` is ok, warn, bad, live
	// (pulsing), busy (spinning) or nothing for a plain one.
	let { tone = '', children } = $props();
</script>

<span class="ui state {tone}">{@render children()}</span>
