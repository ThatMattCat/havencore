<script>
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import ReferenceGuide from '$lib/components/ReferenceGuide.svelte';
	import {
		getPerson,
		updatePerson,
		deletePerson,
		enrollImage,
		setPrimaryImage,
		deleteFaceImage,
		faceImageUrl,
		ACCESS_LEVELS,
	} from '$lib/api';
	import ImageLightbox from '$lib/components/ImageLightbox.svelte';

	let personId = $derived(page.params.id);
	let person = $state(null);
	let loading = $state(true);
	let error = $state('');
	let message = $state('');
	let coverage = $state([]);
	let generation = 0;
	let busy = $state(false);
	let lightboxSrc = $state(null);

	let uploadFile = $state(null);
	let uploadPrimary = $state(false);
	let uploading = $state(false);

	let accessDraft = $state('unknown');
	let notesDraft = $state('');
	let metaSaving = $state(false);

	async function refresh(result = '', issue = '') {
		const token = ++generation;
		const id = personId;
		message = result;
		coverage = [];
		lightboxSrc = null;
		uploadFile = null;
		uploadPrimary = false;
		loading = true;
		error = issue;
		try {
			const fetched = await getPerson(id);
			if (token !== generation || fetched.id !== id) throw Error('Profile changed.');
			if (person?.id !== id || accessDraft === person.access_level) accessDraft = fetched.access_level;
			if (person?.id !== id || notesDraft === (person.notes ?? '')) notesDraft = fetched.notes ?? '';
			person = fetched;
		} catch (e) {
			if (token !== generation) return;
			error = e.message ?? String(e);
			person = null;
		}
		loading = false;
	}

	async function saveMeta() {
		if (!person) return;
		metaSaving = true;
		error = '';
		try {
			const updated = await updatePerson(personId, {
				access_level: accessDraft,
				notes: notesDraft,
			});
			person = { ...person, ...updated };
		} catch (e) {
			error = e.message ?? String(e);
		}
		metaSaving = false;
	}

	function pickFile(event) {
		const f = event.target.files?.[0];
		uploadFile = f ?? null;
	}

	async function submitUpload(event) {
		event.preventDefault();
		if (!uploadFile) return;
		uploading = true;
		error = '';
		try {
			await enrollImage(personId, uploadFile, { isPrimary: uploadPrimary });
			await refresh();
		} catch (e) {
			error = e.message ?? String(e);
		}
		uploading = false;
	}

	async function makePrimary(imageId) {
		busy = true;
		error = '';
		try {
			await setPrimaryImage(personId, imageId);
			await refresh();
		} catch (e) {
			error = e.message ?? String(e);
		}
		busy = false;
	}

	async function removeImage(imageId) {
		if (!confirm('Delete this image? This also removes its embedding from the index.')) return;
		busy = true;
		error = '';
		try {
			await deleteFaceImage(personId, imageId);
			await refresh();
		} catch (e) {
			error = e.message ?? String(e);
		}
		busy = false;
	}

	async function destroyPerson() {
		if (!person) return;
		const prompt1 = `Delete ${person.name}? This removes all images and embeddings.`;
		if (!confirm(prompt1)) return;
		busy = true;
		error = '';
		try {
			await deletePerson(personId);
			await goto('/people');
		} catch (e) {
			error = e.message ?? String(e);
			busy = false;
		}
	}

	function formatTime(iso) {
		if (!iso) return '';
		return new Date(iso).toLocaleString();
	}

	function sourceLabel(s) {
		const map = {
			upload: 'Approved upload',
			guided: 'Approved capture',
			detection_auto: 'Automatic',
			detection_confirmed: 'Approved event',
			agent_enroll: 'Camera enrollment',
			camera_event: 'Named camera event',
		};
		return map[s] ?? s;
	}

	function details(view) {
		const c = view.conditions;
		return [view.camera, c.angle, c.lighting === 'ir' ? 'infrared' : c.lighting === 'day' ? 'daylight' : null,
			c.outdoor && 'outdoors', c.hat && 'hat'].filter(Boolean).join(' · ');
	}

	$effect(() => {
		if (personId) refresh();
	});
</script>

<div class="page">
	<div class="breadcrumb">
		<a href="/people">← People</a>
	</div>

	{#if loading}
		<p class="muted">Loading...</p>
	{:else if !person}
		<div class="error-banner">{error || 'Person not found.'}</div>
	{:else}
		<header class="page-header">
			<div>
				<h1 class="page-title">{person.name}</h1>
				<p class="page-subtitle">
					{person.image_count} {person.image_count === 1 ? 'image' : 'images'}
					· created {formatTime(person.created_at)}
				</p>
			</div>
		</header>

		{#if message}<p role="status">{message}</p>{/if}
		{#if error}
			<div class="error-banner" role="alert">{error}</div>
		{/if}

		<section class="meta-card">
			<div class="meta-row">
				<label>
					Access level
					<select bind:value={accessDraft} disabled={metaSaving}>
						{#each ACCESS_LEVELS as lvl}
							<option value={lvl}>{lvl}</option>
						{/each}
					</select>
				</label>
				<label class="grow">
					Notes
					<input type="text" bind:value={notesDraft} disabled={metaSaving} placeholder="Optional notes" />
				</label>
				<button
					class="primary"
					onclick={saveMeta}
					disabled={metaSaving ||
						(accessDraft === person.access_level && (notesDraft || '') === (person.notes ?? ''))}
				>
					{metaSaving ? 'Saving...' : 'Save'}
				</button>
			</div>
		</section>

		<ReferenceGuide {person} onresult={refresh} oncoverage={images => coverage = images} />

		<details class="upload-card">
			<summary>Upload an existing photo</summary>
			<form onsubmit={submitUpload}>
				<div class="upload-row">
					<input type="file" accept="image/*" onchange={pickFile} disabled={uploading} />
					<label class="checkbox">
						<input type="checkbox" bind:checked={uploadPrimary} disabled={uploading} />
						Set as primary
					</label>
					<button type="submit" class="primary" disabled={uploading || !uploadFile}>
						{uploading ? 'Enrolling...' : 'Enroll image'}
					</button>
				</div>
				<p class="hint">
					Enroll image saves the photo immediately for future recognition. Use a photo of one person with their permission.
				</p>
			</form>
		</details>

		<h2 class="section-title">Gallery</h2>
		{#if person.images.length === 0}
			<p class="muted">No reference photos yet.</p>
		{:else}
			<div class="gallery">
				{#each person.images as img (img.id)}
					{@const view = coverage.find(i => i.id === img.id)}
					<div class="thumb" class:primary={img.is_primary}>
						<button
							type="button"
							class="thumb-img"
							onclick={() => (lightboxSrc = faceImageUrl(img.id))}
							title="Click to view full image"
						>
							<img src={faceImageUrl(img.id)} alt={person.name} />
						</button>
						<div class="thumb-meta">
							<span class="src">{sourceLabel(img.source)}</span>
							{#if img.quality_score != null}
								<span class="q">q={img.quality_score.toFixed(2)}</span>
							{/if}
						</div>
						{#if view}<p class="source">{view.available ? details(view) : 'Photo unavailable'}</p>{/if}
						<div class="thumb-actions">
							{#if img.is_primary}
								<span class="primary-chip">primary</span>
							{:else}
								<button onclick={() => makePrimary(img.id)} disabled={busy}>
									Set primary
								</button>
								<button class="danger" onclick={() => removeImage(img.id)} disabled={busy}>
									Delete
								</button>
							{/if}
						</div>
					</div>
				{/each}
			</div>
		{/if}

		<section class="danger-zone">
			<h2 class="section-title">Danger zone</h2>
			<p class="muted">
				Permanently removes this person, every enrolled image, and their entries
				in the embedding index. Detection rows survive but lose their identity.
			</p>
			<button class="danger" onclick={destroyPerson} disabled={busy}>
				Delete {person.name}
			</button>
		</section>
	{/if}
</div>

{#if lightboxSrc}
	<ImageLightbox src={lightboxSrc} alt="full image" onclose={() => (lightboxSrc = null)} />
{/if}

<style>
	.source { font-size:13px; padding:6px 10px; color:var(--secondary); overflow-wrap:anywhere; }
	[role="status"] { margin-bottom:16px; color:var(--accent); }
	summary { cursor:pointer; }
	form { margin-top:12px; }
	.upload-row input { max-width:100%; }
	.page {
		max-width: 1100px;
		margin: 0 auto;
	}
	.breadcrumb {
		margin-bottom: 12px;
	}
	.breadcrumb a {
		font-size: 13px;
		color: var(--muted);
	}
	.breadcrumb a:hover {
		color: var(--text);
	}
	.page-header {
		margin-bottom: 20px;
	}
	.page-title {
		font-size: 27px;
		font-weight: 600;
		color: var(--heading);
	}
	.page-subtitle {
		color: var(--muted);
		font-size: 13px;
		margin-top: 2px;
	}
	.error-banner {
		background: rgba(239, 68, 68, 0.08);
		border: 1px solid rgba(239, 68, 68, 0.4);
		color: #fca5a5;
		padding: 10px 14px;
		border-radius: 8px;
		margin-bottom: 16px;
		font-size: 13px;
	}
	.meta-card,
	.upload-card {
		background: var(--panel);
		border: 1px solid var(--edge);
		border-radius: var(--radius);
		padding: 16px;
		margin-bottom: 20px;
	}
	.meta-row {
		display: flex;
		gap: 12px;
		align-items: flex-end;
		flex-wrap: wrap;
	}
	.meta-row label {
		display: flex;
		flex-direction: column;
		gap: 4px;
		font-size: 12px;
		color: var(--muted);
	}
	.meta-row .grow {
		flex: 1;
		min-width: min(100%, 200px);
	}
	.meta-row select,
	.meta-row input,
	.upload-row input[type='file'] {
		background: var(--canvas);
		border: 1px solid var(--edge);
		color: var(--text);
		padding: 8px 10px;
		border-radius: 6px;
		font-size: 13px;
	}
	.upload-row {
		display: flex;
		gap: 12px;
		align-items: center;
		flex-wrap: wrap;
	}
	.checkbox {
		display: flex;
		gap: 6px;
		align-items: center;
		font-size: 13px;
		color: var(--secondary);
		cursor: pointer;
	}
	.hint {
		margin-top: 8px;
		font-size: 12px;
		color: var(--muted);
	}
	button {
		background: var(--edge);
		color: var(--text);
		border: 0;
		padding: 8px 14px;
		border-radius: 6px;
		font-size: 13px;
		font-weight: 500;
		cursor: pointer;
	}
	button:hover:not(:disabled) {
		background: var(--strong-edge);
	}
	button.primary {
		background: var(--primary);
		color: white;
	}
	button.primary:hover:not(:disabled) {
		background: #5558e6;
	}
	button.danger {
		background: rgba(239, 68, 68, 0.15);
		color: var(--danger);
	}
	button.danger:hover:not(:disabled) {
		background: rgba(239, 68, 68, 0.25);
	}
	button:disabled {
		opacity: 0.5;
		cursor: not-allowed;
	}
	.section-title {
		font-size: 16px;
		font-weight: 600;
		color: var(--text);
		margin: 24px 0 12px;
	}
	.muted {
		color: var(--muted);
		font-size: 13px;
		margin-bottom: 8px;
	}
	.gallery {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
		gap: 12px;
	}
	.thumb {
		background: var(--panel);
		border: 1px solid var(--edge);
		border-radius: 10px;
		overflow: hidden;
		display: flex;
		flex-direction: column;
	}
	.thumb.primary {
		border-color: var(--primary);
		box-shadow: 0 0 0 1px rgba(99, 102, 241, 0.4);
	}
	.thumb-img {
		display: block;
		width: 100%;
		padding: 0;
		border: 0;
		background: transparent;
		cursor: zoom-in;
	}
	.thumb-img img {
		width: 100%;
		aspect-ratio: 1;
		object-fit: cover;
		background: var(--canvas);
		display: block;
	}
	.thumb-meta {
		padding: 8px 10px 0;
		display: flex;
		justify-content: space-between;
		font-size: 11px;
		color: var(--muted);
	}
	.thumb-actions {
		padding: 8px 10px 10px;
		display: flex;
		gap: 6px;
		align-items: center;
	}
	.thumb-actions button {
		padding: 4px 10px;
		font-size: 12px;
	}
	.primary-chip {
		font-size: 11px;
		font-weight: 600;
		color: var(--accent);
		text-transform: uppercase;
		letter-spacing: 0.5px;
	}
	.danger-zone {
		margin-top: 32px;
		padding: 16px;
		background: rgba(239, 68, 68, 0.04);
		border: 1px solid rgba(239, 68, 68, 0.2);
		border-radius: var(--radius);
	}
</style>
