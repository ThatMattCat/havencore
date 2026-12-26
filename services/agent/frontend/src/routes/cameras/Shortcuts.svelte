<script>
	// The keyboard shortcuts, shown by "?".
	import Modal from '$lib/components/Modal.svelte';
	import { shortcutsFor } from '$lib/cameras/shortcuts.js';

	let { onclose, view = 'events' } = $props(); // the view it was opened on: its keys come first
	const sections = $derived(shortcutsFor(view));
</script>

<Modal label="Keyboard shortcuts" {onclose}>
	<section class="ui sheet wide">
		<h2>Keyboard shortcuts</h2>
		<div class="keys">
			{#each sections as section (section.title)}
				<h3>{section.title}</h3>
				{#each section.keys as line (line.what)}
					<div><span>{line.what}</span><span class="set">{#each line.keys as key (key)}<kbd>{key}</kbd>{/each}</span></div>
				{/each}
			{/each}
		</div>
		<!-- The sheet scrolls on a short screen, and a scrolling box would take the focus before its button. -->
		<!-- svelte-ignore a11y_autofocus -->
		<div class="buttons"><button class="btn primary" autofocus onclick={onclose}>Done</button></div>
	</section>
</Modal>

<style>
	.keys { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 4px 28px; margin-top: 14px; }
	.keys h3 { grid-column: 1 / -1; font-size: 12px; color: var(--accent); font-weight: 600; margin-top: 12px; }
	.keys div { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 5px 0; font-size: 13px; color: var(--text); border-bottom: 1px solid var(--edge); }
	.set { display: flex; gap: 4px; flex: none; }
	kbd { font: 500 11px 'DM Sans Variable', system-ui, sans-serif; color: var(--secondary); border: 1px solid var(--strong-edge); border-radius: 5px; padding: 1px 6px; white-space: nowrap; }
</style>
