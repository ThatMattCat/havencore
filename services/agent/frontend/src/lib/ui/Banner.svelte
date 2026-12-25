<script>
	// A condition that lasts, above the content it affects: a bold first
	// sentence, the consequence, one action. Amber for a problem, `info` blue.
	// `icon` replaces the tone's own.
	import { Info, TriangleAlert } from '$lib/icons';
	let { tone = 'warn', icon = null, title, text = '', action = '', href = '', onaction } = $props();
	const Icon = $derived(icon ?? (tone === 'info' ? Info : TriangleAlert));
</script>

<div class="ui banner" class:info={tone === 'info'} role="status">
	<Icon aria-hidden="true" />
	<span><strong>{title}</strong> {text}</span>
	{#if action && href}<a class="btn sm" {href}>{action}</a>
	{:else if action}<button class="btn sm" onclick={onaction}>{action}</button>{/if}
</div>
