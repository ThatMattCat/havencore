<script>
	// "Who is this?": add a saved face to an enrolled or a new person. The
	// face service checks the picture first, so a refused face creates nobody.
	import { onMount } from 'svelte';
	import { media, people as faces, send } from '$lib/cameras/api.js';
	import { awaitAnalysis } from '$lib/cameras/event.svelte.js';
	import { fail, show } from '$lib/ui/toasts.svelte.js';

	let { event, file, onclose } = $props(); // the event's id, the face picture's name

	const NEW = 'new';
	let people = $state.raw([]);
	let choice = $state('');
	let newName = $state('');
	let busy = $state(false);

	onMount(async () => {
		try {
			people = await faces.list();
		} catch {
			fail('Could not load the enrolled people. The face service may be unavailable.');
		}
	});

	async function assign() {
		const face = `events/${event}/faces/${file}/enrol`;
		let created = null;
		busy = true;
		try {
			let person = choice;
			if (choice === NEW) {
				// Check the picture first so a rejected face creates nobody.
				await send(`${face}?check=true`);
				created = await faces.create(newName.trim());
				person = created.id;
			}
			const reply = await send(`${face}?person=${encodeURIComponent(person)}`);
			awaitAnalysis(event);
			show(`Added this face to ${reply.name}'s gallery. Re-analysing the event so the name appears.`);
			onclose();
		} catch (error) {
			fail(`Not added: ${error.message}${created ? ` (${created.name} was created with no pictures yet.)` : ''}`);
		} finally {
			busy = false;
		}
	}
</script>

<div class="who-is">
	<img src={media.face(event, file)} alt="Face being named" />
	<label>
		Who is this?
		<select class="field" bind:value={choice} disabled={busy}>
			<option value="" disabled>Choose a person</option>
			{#each people as person (person.id)}
				<option value={person.id}>{person.name}</option>
			{/each}
			<option value={NEW}>New person…</option>
		</select>
	</label>
	{#if choice === NEW}
		<input class="field" type="text" placeholder="Name" aria-label="Name of the new person" maxlength="200" bind:value={newName} disabled={busy} />
	{/if}
	<button class="btn sm primary" disabled={busy || !choice || (choice === NEW && !newName.trim())} onclick={assign}>
		{busy ? 'Adding…' : 'Add to gallery'}
	</button>
	<button class="btn sm" disabled={busy} onclick={onclose}>Cancel</button>
</div>

<style>
	.who-is { flex-basis: 100%; display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px; border-radius: var(--radius-control); background: var(--surface); border: 1px solid var(--edge); }
	img { width: 96px; height: 96px; object-fit: cover; border-radius: 9px; }
	label { display: inline-flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 13px; color: var(--secondary); }
</style>
