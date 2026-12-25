<script>
	// What a subject is: "Dog", "3 vehicles". `kind` is person, vehicle or animal.
	import { Car, PawPrint, UserRound } from '$lib/icons';
	let { kind, text } = $props();
	const icons = { person: UserRound, vehicle: Car, animal: PawPrint };
	const Icon = $derived(icons[kind] ?? UserRound);
</script>

<span class="ui kind" data-kind={kind}><Icon aria-hidden="true" /><span>{text}</span></span>
