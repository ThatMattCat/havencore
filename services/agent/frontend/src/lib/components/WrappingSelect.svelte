<script>
	import { ChevronDown } from '$lib/icons';

	let { label, value, options, onchange } = $props();
	let selected = $derived(options.find(option => option.value === value));
</script>

<!-- Keep the native picker, focus and arrow keys. Its closed value cannot
     wrap, so size the control from the same text as the selected option. -->
<label>
	{label}
	<span class="picker">
		<span aria-hidden="true">{selected?.text}</span>
		<ChevronDown size={18} aria-hidden="true" />
		<select {value} onchange={event => onchange(event.currentTarget.value)}>
			{#each options as option}
				<option value={option.value}>{option.text}</option>
			{/each}
		</select>
	</span>
</label>

<style>
	label { display:grid; min-width:0; gap:6px; font-weight:600; }
	.picker {
		position:relative; display:flex; align-items:center; justify-content:space-between; gap:8px;
		min-width:0; min-height:46px; padding:8px 12px; border:1px solid var(--strong-edge); border-radius:9px;
		background:var(--surface); color:var(--heading); font-size:.94rem; font-weight:500; overflow-wrap:anywhere;
	}
	.picker:focus-within { outline:2px solid var(--accent); outline-offset:2px; }
	.picker:hover { border-color:var(--accent); }
	.picker select {
		position:absolute; inset:0; width:100%; height:100%; opacity:0; cursor:pointer;
		font-size:max(16px, .94rem);
	}
</style>
