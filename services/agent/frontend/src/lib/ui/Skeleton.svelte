<script>
	// A block that stands for content being loaded. Lay several out like the
	// content, in a container with aria-busy="true" and a label.
	let { width = '100%', height = '14px', radius = null } = $props();
</script>

<span class="ui sk" style:width style:height style:border-radius={radius} aria-hidden="true"></span>
