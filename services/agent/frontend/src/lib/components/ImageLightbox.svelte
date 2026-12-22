<script>
	import Modal from './Modal.svelte';
	import { X } from '$lib/icons';
	let { src, alt = '', onclose, onerror } = $props();
</script>

<Modal label={alt || 'Image preview'} {onclose}>
	<img {src} {alt} {onerror}/>
	<button type="button" aria-label="Close" onclick={onclose}><X size={20}/></button>
</Modal>

<style>
	img { display: block; max-width: 94vw; max-height: 92dvh; object-fit: contain; }
	button { position: absolute; top: 12px; right: 12px; background: #0c0e16de; width: 44px; height: 44px; border-radius: 50%; display: grid; place-items: center; }
	button:hover { background: var(--hover); }
</style>
