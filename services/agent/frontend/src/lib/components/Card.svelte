<script>
	let { title = '', children } = $props();
</script>

<section class="card">
	{#if title}<h2>{title}</h2>{/if}
	<div class="card-body">{@render children()}</div>
</section>

<style>
	.card {
		background: var(--panel);
		border: 1px solid var(--edge);
		border-radius: var(--radius);
		min-width: 0;
		overflow: hidden;
		--padding: clamp(16px, 1.55vw, 24px);
	}
	h2 { padding: var(--padding) var(--padding) 0; font-size: 16px; font-weight: 620; letter-spacing: -.025em; line-height: 1.3; }
	.card-body { padding: var(--padding); }
	h2 + .card-body { padding-top: 15px; }
</style>
