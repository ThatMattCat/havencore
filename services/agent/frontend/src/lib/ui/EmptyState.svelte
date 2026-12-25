<script>
	// Nothing to show, or something went wrong: an icon tile, a heading, one
	// sentence and at most one action. `tone` is good or bad for such news.
	let { icon: Icon = null, tone = '', title, text = '', action = '', href = '', primary = false, onaction, children } = $props();
</script>

<div class="ui empty">
	{#if Icon}<div class="glyph {tone}"><Icon aria-hidden="true" /></div>{/if}
	<h3>{title}</h3>
	{#if text}<p>{text}</p>{/if}
	{@render children?.()}
	{#if action && href}<a class="btn" class:primary {href}>{action}</a>
	{:else if action}<button class="btn" class:primary onclick={onaction}>{action}</button>{/if}
</div>
