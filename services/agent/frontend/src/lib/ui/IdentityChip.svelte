<script>
	// Who a person is, and how that is known. `who` is recognised, carried,
	// unknown, noface or unchecked. With `bare` the chip shows only the state,
	// for use beside a heading that already carries the name.
	import { Link2, UserRound, UserRoundCheck, UserRoundSearch } from '$lib/icons';
	import { whoWords } from './words.js';

	let { who, name = '', bare = false } = $props();
	const icons = { recognised: UserRoundCheck, carried: Link2, unknown: UserRoundSearch, noface: UserRound, unchecked: UserRound };
	const Icon = $derived(icons[who] ?? UserRound);
</script>

<span class="ui who" data-who={who}><Icon aria-hidden="true" /><span>{whoWords(who, name, bare)}</span></span>
