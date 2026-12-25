<script>
	// One face, reviewed on its own: the crop the review is bound to, then a
	// label, a correction, a dismissal, a new reference or the undo of the last
	// review. Every choice is confirmed on a second step, Back first.
	import { onMount, tick } from 'svelte';
	import { X } from '$lib/icons';
	import { listPeople, previewReview, submitReview } from '$lib/api';
	import { clock, profileOption, matchesEvent, reviewCommand, verifiedReceipt } from '$lib/faceReview';
	import Modal from './Modal.svelte';
	import WrappingSelect from './WrappingSelect.svelte';

	let { event, onclose, onresult } = $props();
	let preview = $state(null);
	let people = $state(null);
	let directoryFailed = $state(false);
	let error = $state('');
	let ready = $state(false);
	let saving = $state(false);
	let selected = $state('');
	let name = $state('');
	let action = $state('');
	let title;
	let active = true;
	const states = {auto: 'Automatic', pending: 'Pending', confirmed: 'Confirmed', rejected: 'Ignored'};
	const undoLabels = {label: 'label', correct: 'name correction', dismiss: 'dismissal', add_reference: 'reference addition'};
	const labels = {label: 'Save label', correct: 'Correct name', dismiss: 'Ignore event',
		add_reference: 'Add reference photo', undo: 'Confirm undo'};
	let person = $derived(people?.find(p => p.id === selected));
	let target = $derived(person?.name ?? name.trim());
	let duplicate = $derived(!person && people?.some(p => p.name.toLowerCase() === target.toLowerCase()));
	let canLabel = $derived(!!person || (selected === 'new' && target && !duplicate && !/[\x00-\x1f\x7f]/.test(target)));
	const unavailable = 'No verified review is available. Refresh Face events to check the event.';

	onMount(() => {
		const controller = new AbortController();
		async function load() {
			try {
				const current = await previewReview(event.id, AbortSignal.any([controller.signal, AbortSignal.timeout(25000)]));
				if (!active) return;
				if (!matchesEvent(event, current)) throw new Error();
				preview = current;
				if (!current.crop_jpeg) ready = true; // Undo only, including expired photos.
				if (current.actions.some(a => a === 'label' || a === 'correct')) {
					try {
						people = await listPeople(AbortSignal.any([controller.signal, AbortSignal.timeout(25000)]));
					} catch {
						directoryFailed = true;
					}
				}
			} catch {
				error = unavailable;
			}
		}
		load();
		return () => { active = false; controller.abort(); };
	});

	function decoded({ currentTarget: img }) {
		if (img.naturalWidth < 1 || img.naturalHeight < 1 || Math.max(img.naturalWidth, img.naturalHeight) > 512) {
			error = unavailable;
		} else ready = true;
	}

	async function choose(value) {
		action = value;
		await tick();
		title?.focus();
	}

	async function save() {
		if (saving || !ready || error || !preview.actions.includes(action)) return;
		const labeling = action === 'label' || action === 'correct';
		if (labeling && !canLabel) return;
		saving = true;
		try {
			const command = reviewCommand(preview, action, person, name);
			const result = await submitReview(preview.id, command);
			if (!verifiedReceipt(preview, command, target, result)) throw new Error();
			const message = {
				label: 'Label saved for ' + target + '. No reference photo was added.',
				correct: 'Name corrected to ' + target + '. No reference photo was added.',
				dismiss: 'Ignored. The event stays in Face events.',
				add_reference: 'Reference photo added for ' + preview.person_name + '.',
				undo: 'Review undone. No reference photo was added.'
			}[action];
			if (active) onresult(message + (result.removed ? ' References removed · ' + result.removed : ''));
		} catch (e) {
			if (!active) return;
			onresult('', /^(409|410):/.test(e.message)
				? 'The event or photo changed, or a reference is protected. Refresh before choosing again.'
				: 'Could not verify the review. Refresh and check Face events before trying again.');
		}
	}

	function close(e) {
		if (saving) e?.preventDefault();
		else onclose();
	}
</script>

<Modal label="Review face" onclose={close}>
	<section class="ui sheet review">
		<header>
			<h2 bind:this={title} tabindex="-1">{action ? labels[action] : 'Review face'}</h2>
			<button class="btn quiet icon close" aria-label="Close" onclick={close} disabled={saving}><X aria-hidden="true" /></button>
		</header>
		<p class="where">{event.camera} · {new Date(event.captured_at).toLocaleDateString()} · {clock(event.captured_at)}</p>
		{#if error}
			<p role="alert">{error}</p>
		{:else if !preview}
			<p role="status">Checking the selected face…</p>
		{:else}
			<div class="subject">
				{#if preview.crop_jpeg}
					<img src={'data:image/jpeg;base64,' + preview.crop_jpeg} alt="Selected face for this review"
						onload={decoded} onerror={() => (error = unavailable)} />
				{/if}
				<div>
					<span>{states[preview.review_state]}</span>
					<strong>{preview.person_name ?? 'No name'}</strong>
					{#if preview.person_id}<small>Profile ID · {preview.person_id.slice(0, 8)}</small>{/if}
					{#if preview.embedding_contributed}<p>Used as a reference photo</p>{/if}
					{#if !preview.crop_jpeg}<p>Face preview unavailable. Only undo is available.</p>{/if}
				</div>
			</div>
			{#if saving}
				<p role="status">Checking the result…</p>
			{:else if ready && action}
				{#if action === 'undo'}
					{@const before = preview.undo}
					<p>Undo the last {undoLabels[before.action]} and restore <b>{before.person_name ?? 'no name'}</b>
						{before.person_id ? ' · ID ' + before.person_id.slice(0, 8) : ''} ({states[before.review_state]})?
						Profiles stay saved. No references will be added.</p>
				{:else if action === 'add_reference'}
					<p>Use this face to recognize <b>{preview.person_name}</b> in future photos?</p>
				{:else if action === 'dismiss'}
					<p>Clear any name and keep this event in Face events as ignored?</p>
				{:else}
					<p>{person ? 'Label this face as' : 'Create a profile and label this face as'} <b>{target}</b>
						{person ? ' · ID ' + person.id.slice(0, 8) : ''}? No reference photo will be added.</p>
				{/if}
				{#if preview.embedding_contributed}
					<p class="warning">This removes the reference and may affect related matches.</p>
				{/if}
				<div class="buttons">
					<button class="btn" onclick={() => choose('')}>Back</button>
					<button class="btn primary" onclick={save}>{labels[action]}</button>
				</div>
			{:else if ready}
				{@const actions = preview.actions}
				<div class="choices">
					{#if actions.includes('label') || actions.includes('correct')}
						{#if directoryFailed}
							<p role="alert">Cannot load profiles. Close and reopen to try again.</p>
						{:else if !people}
							<p role="status">Loading profiles…</p>
						{:else}
							<WrappingSelect label={preview.person_id ? 'Correct name' : 'Label this face'} value={selected}
								options={[{value:'', text:'Choose a profile…'}, {value:'new', text:'New profile'},
									...people.filter(p => p.id !== preview.person_id).map(profileOption)]}
								onchange={id => selected = id} />
							{#if selected === 'new'}
								<input class="field" type="text" aria-label="New person name" placeholder="New person name" maxlength="200" autocomplete="off" bind:value={name} />
								{#if duplicate}<p role="alert">This name already has a profile. Choose it from the list.</p>{/if}
							{/if}
							<p>Saving a label adds no reference photo.</p>
							<button class="btn primary" disabled={!canLabel}
								onclick={() => choose(actions.includes('label') ? 'label' : 'correct')}>Review label</button>
						{/if}
					{/if}
					{#if actions.includes('dismiss')}
						<button class="btn" onclick={() => choose('dismiss')}>{preview.person_id ? 'Remove name and ignore' : 'Ignore event'}</button>
					{/if}
					{#if actions.includes('add_reference')}
						<p class="learning">For future recognition, check the current name and face first.</p>
						<button class="btn" onclick={() => choose('add_reference')}>Add reference photo</button>
					{/if}
					{#if actions.includes('undo')}
						<button class="btn" onclick={() => choose('undo')}>Undo last review</button>
					{/if}
				</div>
			{/if}
		{/if}
	</section>
</Modal>

<style>
	/* The shared sheet, with text and controls that follow the reader's text size. */
	.sheet.review { width: min(27.5rem, 93vw); padding: clamp(14px, 4vw, 24px); font-size: 0.9375rem; overflow-wrap: anywhere; }
	header { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin: -6px -8px 0 0; }
	.sheet.review h2 { font-size: 1.25rem; }
	h2:focus { outline: none; }
	.sheet.review p { font-size: 0.875rem; line-height: 1.45; margin-top: 12px; }
	.sheet.review p.where { font-size: 0.8125rem; margin-top: 2px; color: var(--muted); }
	.subject { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-top: 14px; padding: 12px; background: var(--canvas); border: 1px solid var(--edge); border-radius: 12px; }
	.subject div { flex: 1 1 8rem; min-width: 0; }
	.subject span { color: var(--accent); font-size: 0.8125rem; font-weight: 550; }
	.subject strong { display: block; font-size: 1.125rem; color: var(--heading); }
	.subject small { color: var(--muted); font-size: 0.75rem; }
	.sheet.review .subject p { font-size: 0.8125rem; margin-top: 4px; }
	img { width: min(118px, 30vw); aspect-ratio: 1; object-fit: contain; border-radius: 8px; background: var(--panel); }
	.choices { display: grid; grid-template-columns: minmax(0, 1fr); gap: 10px; margin-top: 14px; font-size: 0.9375rem; }
	.sheet.review .choices p { margin-top: 0; }
	.review .btn { min-height: 2.75rem; padding-block: 0.3rem; font-size: 0.9375rem; white-space: normal; }
	.sheet.review .close { flex: none; width: 2.75rem; }
	.sheet.review input.field { width: 100%; min-height: 2.75rem; font-size: max(16px, 0.9375rem); }
	.sheet.review .buttons .btn { flex: 1 1 max-content; }
	.sheet.review .buttons .btn:first-child { flex-grow: 0; white-space: nowrap; }
	.sheet.review .choices p.learning { border-top: 1px solid var(--edge); padding-top: 12px; margin-top: 2px; }
	.sheet.review :is(p.warning, p[role="alert"]) { color: var(--amber); }
</style>
