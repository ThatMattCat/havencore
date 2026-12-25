<script>
	// The drawn selection checkbox: an 18 px box in a 30 px target (44 px on phones).
	// `onchange` gets the event, so a list can tell a shift-click.
	let { checked = false, indeterminate = false, disabled = false, label, onchange } = $props();
	let shift = false;
</script>

<label class="ui pick">
	<input
		type="checkbox" {checked} {indeterminate} {disabled} aria-label={label}
		onclick={(event) => (shift = event.shiftKey)}
		onchange={(event) => onchange?.(event, shift)}
	/>
	<span></span>
</label>
