<script>
	// "Who is this?": add one of a subject's saved faces to an enrolled or a
	// new person. The face service checks the picture first, so a refused face
	// creates nobody; its reason is shown here and the dialog stays open.
	import { onMount, untrack } from 'svelte';
	import Modal from '$lib/components/Modal.svelte';
	import { media, people as service, send } from '$lib/cameras/api.js';
	import { awaitAnalysis } from '$lib/cameras/event.svelte.js';
	import { show } from '$lib/ui/toasts.svelte.js';

	let {
		event, // the event's id
		faces, // the subject's saved face pictures: [{ file }]
		onclose
	} = $props();

	const NEW = 'new';
	let people = $state.raw([]);
	let file = $state(untrack(() => faces[0]?.file ?? ''));
	let choice = $state('');
	let newName = $state('');
	let busy = $state(false);
	let refused = $state('');

	onMount(async () => {
		try {
			people = await service.list();
		} catch {
			refused = 'The enrolled people could not be loaded. The face service may be unavailable.';
		}
	});

	async function assign() {
		const face = `events/${event}/faces/${file}/enrol`;
		let created = null;
		busy = true;
		refused = '';
		try {
			let person = choice;
			if (choice === NEW) {
				// Check the picture first so a rejected face creates nobody.
				await send(`${face}?check=true`);
				created = await service.create(newName.trim());
				person = created.id;
			}
			const reply = await send(`${face}?person=${encodeURIComponent(person)}`);
			awaitAnalysis(event);
			show(`Added this face to ${reply.name}'s gallery. The event is being analysed again so that the name appears.`);
			onclose();
		} catch (error) {
			refused = `Not added: ${error.message}${created ? ` (${created.name} was created with no pictures yet.)` : ''}`;
		} finally {
			busy = false;
		}
	}
</script>

<Modal label="Who is this?" {onclose}>
	<section class="ui sheet">
		<h2>Who is this?</h2>
		<p>{faces.length > 1 ? 'Choose the picture that shows the face best, then the person.' : 'Choose the person this face belongs to.'} The picture is checked before anything is stored.</p>
		<div class="faces" role="radiogroup" aria-label="Face picture">
			{#each faces as face, i (face.file)}
				<label class="face">
					<input type="radio" name="face" value={face.file} bind:group={file} disabled={busy} aria-label="Picture {i + 1}" />
					<img src={media.face(event, face.file)} alt="" />
				</label>
			{/each}
		</div>
		<div class="person">
			<select class="field" aria-label="Who is this?" bind:value={choice} disabled={busy}>
				<option value="" disabled>Choose a person</option>
				{#each people as person (person.id)}
					<option value={person.id}>{person.name}</option>
				{/each}
				<option value={NEW}>New person…</option>
			</select>
			{#if choice === NEW}
				<input class="field" type="text" placeholder="Name" aria-label="Name of the new person" maxlength="200" bind:value={newName} disabled={busy} />
			{/if}
		</div>
		{#if refused}<p class="refused" role="alert">{refused}</p>{/if}
		<div class="buttons">
			<button class="btn" disabled={busy} onclick={onclose}>Cancel</button>
			<button class="btn primary" disabled={busy || !file || !choice || (choice === NEW && !newName.trim())} onclick={assign}>
				{busy ? 'Adding…' : 'Add to gallery'}
			</button>
		</div>
	</section>
</Modal>

<style>
	.faces { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }
	.face { position: relative; display: block; border-radius: 12px; cursor: pointer; }
	.face input { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0; margin: 0; cursor: pointer; }
	.face img { display: block; width: 96px; height: 96px; object-fit: cover; border-radius: 12px; background: var(--surface); box-shadow: inset 0 0 0 1px #ffffff16; outline: 2px solid transparent; outline-offset: 2px; }
	.face input:checked + img { outline-color: var(--accent); }
	.face input:focus-visible + img { outline-color: #fff; }
	.person { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
	.person .field { flex: 1 1 180px; min-width: 0; }
	.sheet p.refused { color: var(--amber); }
</style>
