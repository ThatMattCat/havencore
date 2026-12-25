<script>
	// One confirmation, for a destructive action or (with danger off) an offer.
	// The heading states the action and the number as a question, the text says
	// what happens and whether it can be undone, the facts list what is in the
	// selection that the owner might not expect. Cancel comes first, so the
	// dialog opens with the focus on it. Esc and the backdrop cancel.
	import Modal from '$lib/components/Modal.svelte';

	let {
		title,
		text = '', // a sentence, or several
		facts = [], // [{ label, value, warn }]
		confirm, // repeats the verb and the number really affected
		cancel = 'Cancel',
		danger = true,
		icon: Icon = null,
		busy = false,
		onconfirm,
		oncancel,
		children
	} = $props();

	const lines = $derived(Array.isArray(text) ? text : text ? [text] : []);
</script>

<Modal label={title} onclose={oncancel}>
	<section class="ui sheet">
		{#if Icon}<div class="lead-icon" class:danger><Icon aria-hidden="true" /></div>{/if}
		<h2>{title}</h2>
		{#each lines as line}<p>{line}</p>{/each}
		{@render children?.()}
		{#if facts.length}
			<ul class="facts">
				{#each facts as fact}
					<li class:warn={fact.warn}><span>{fact.label}</span><span>{fact.value}</span></li>
				{/each}
			</ul>
		{/if}
		<div class="buttons">
			<button class="btn" onclick={() => oncancel()}>{cancel}</button>
			<button class="btn {danger ? 'danger solid' : 'primary'}" disabled={busy} onclick={() => onconfirm()}>{confirm}</button>
		</div>
	</section>
</Modal>
