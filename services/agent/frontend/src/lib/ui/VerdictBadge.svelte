<script>
	// A verdict's level as a word. `level` is concern, notable, none or unknown
	// (no verdict). Concern is the only solid badge.
	import { LEVEL_WORDS } from './words.js';
	let { level } = $props();
	const known = $derived(level in LEVEL_WORDS ? level : 'unknown');
</script>

<span class="ui verdict" data-level={known}>{LEVEL_WORDS[known]}</span>
