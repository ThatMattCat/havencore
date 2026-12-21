<script>
	import { onMount } from 'svelte';
	let { label, onclose, children } = $props();
	let dialog;

	onMount(() => {
		const opener = document.activeElement;
		const element = dialog;
		element.showModal();
		return () => {
			element.close();
			// Svelte may detach the dialog before the browser restores focus.
			if (opener?.isConnected) opener.focus({ preventScroll: true });
		};
	});
</script>

<dialog bind:this={dialog} aria-label={label} oncancel={onclose}
	onclick={(event) => { if (event.target === dialog) onclose(); }}>
	{@render children()}
</dialog>

<style>
	dialog { background: transparent; border: none; width: fit-content; max-width: 94vw; max-height: 94dvh; }
</style>
