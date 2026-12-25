<script>
	// A picture at full size. Esc, the backdrop and the button close it.
	import Modal from './Modal.svelte';
	import { X } from '$lib/icons';
	let { src, alt = '', onclose, onerror } = $props();
</script>

<Modal label={alt || 'Image preview'} {onclose}>
	<div class="ui lightbox">
		<img {src} {alt} {onerror}/>
		<button type="button" class="btn icon" aria-label="Close" onclick={onclose}><X aria-hidden="true" /></button>
	</div>
</Modal>

<style>
	img { display: block; max-width: 94vw; max-height: 92dvh; object-fit: contain; }
	.ui.lightbox .btn.icon { position: absolute; top: 12px; right: 12px; width: 44px; min-height: 44px; background: #0c0e16de; }
	.lightbox .btn :global(svg) { width: 18px; height: 18px; }
</style>
