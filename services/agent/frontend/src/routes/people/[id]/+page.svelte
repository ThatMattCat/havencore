<script>
	// One person: the access level and notes, the coverage of the reference
	// photos with the guide to a new one, and the gallery. Photos can be
	// selected and deleted together; the primary one is kept. The gallery's
	// filters live in the address.
	import { untrack } from 'svelte';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import UserRoundX from '@lucide/svelte/icons/user-round-x';
	import { ArrowLeft, Images, RefreshCw, Search, Trash2, TriangleAlert, UserRound } from '$lib/icons';
	import {
		BULK_LIMITS, deleteFaceImages, deletePerson, detectionFacets, enrollImage, faceImageUrl, getPerson, setPrimaryImage, updatePerson
	} from '$lib/api';
	import * as selection from '$lib/bulk/selection.js';
	import { active, change, defaults, href, read } from '$lib/bulk/filters.js';
	import { run } from '$lib/bulk/runner.js';
	import { GALLERY, matchesGallery } from '$lib/people/filters.js';
	import { STOPPED, confirmDeletePhotos, confirmDeleteProfile, photoFacts, photoFailure, photoPlan, plural, result, resultText, settle } from '$lib/people/actions.js';
	import { LEVELS, accessLabel, accessTone, localCounts, sourceLabel } from '$lib/people/words.js';
	import { report, withProgress } from '$lib/people/jobs.js';
	import BulkResult from '$lib/people/BulkResult.svelte';
	import ChipLine from '$lib/people/ChipLine.svelte';
	import PeopleHeader from '$lib/people/PeopleHeader.svelte';
	import PickCard from '$lib/people/PickCard.svelte';
	import SelectList from '$lib/people/SelectList.svelte';
	import ImageLightbox from '$lib/components/ImageLightbox.svelte';
	import ReferenceGuide from '$lib/components/ReferenceGuide.svelte';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import FilterChips from '$lib/ui/FilterChips.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import { fail, show } from '$lib/ui/toasts.svelte.js';

	let personId = $derived(page.params.id);
	let person = $state.raw(null);
	let loading = $state(true);
	let error = $state.raw(null); // { title, text, gone }
	let coverage = $state.raw([]);
	let reads = $state(0); // counts the reads of the profile: the coverage is checked again after each
	let generation = 0;
	let busy = $state(false);
	let lightboxSrc = $state(null);

	let uploadFile = $state(null);
	let uploadPrimary = $state(false);
	let uploading = $state(false);
	let fileInput = $state();

	let accessDraft = $state('unknown');
	let notesDraft = $state('');
	let metaSaving = $state(false);

	let picked = $state.raw(selection.none());
	let ask = $state.raw(null); // { kind: 'photos', plan, words } | { kind: 'profile', words, events }
	let flaws = $state.raw({});
	let details = $state.raw(null);

	const n = (value) => value.toLocaleString('en');
	const images = $derived(person?.images ?? []);
	// The gallery's filters live in the address, so a narrowed gallery can be reloaded.
	const values = $derived(read(GALLERY, page.url.searchParams));
	const link = $derived(href(GALLERY, values, page.url));
	const narrowed = $derived(active(GALLERY, values).length > 0);
	const photos = $derived(narrowed ? images.filter((image) => matchesGallery(image, values)) : images);
	// The primary photo cannot be deleted, so it cannot be selected.
	const order = $derived(photos.filter((image) => !image.is_primary).map((image) => image.id));

	async function refresh(done = '', issue = '') {
		const token = ++generation;
		const id = personId;
		if (done) show(done);
		if (issue) fail(issue);
		lightboxSrc = null;
		uploadFile = null;
		uploadPrimary = false;
		if (fileInput) fileInput.value = '';
		loading = true;
		error = null;
		try {
			const fetched = await getPerson(id);
			if (token !== generation || fetched.id !== id) throw Error('Profile changed.');
			if (person?.id !== id || accessDraft === person.access_level) accessDraft = fetched.access_level;
			if (person?.id !== id || notesDraft === (person.notes ?? '')) notesDraft = fetched.notes ?? '';
			coverage = [];
			person = { ...fetched, images: fetched.images ?? [] };
			reads++;
			// A photo that is gone leaves the selection too.
			picked = selection.only(picked, person.images.filter((image) => !image.is_primary).map((image) => image.id));
		} catch (e) {
			if (token !== generation) return;
			const gone = e.message?.startsWith('404:');
			person = null;
			picked = selection.none();
			error = gone
				? { title: 'No such profile', text: 'This profile does not exist, or it was deleted.', gone }
				: { title: 'This profile could not be loaded', text: 'The face service did not answer. Nothing was changed.', gone };
		}
		loading = false;
	}

	async function saveMeta() {
		if (!person || metaSaving) return;
		metaSaving = true;
		try {
			const updated = await updatePerson(personId, { access_level: accessDraft, notes: notesDraft });
			person = { ...person, ...updated, images: person.images };
			show(`Saved. ${person.name} is ${accessLabel(person.access_level)}.`);
		} catch {
			fail('The access level and notes may not have been saved: the face service did not confirm it. Refresh and check before trying again.');
		}
		metaSaving = false;
	}

	async function submitUpload(event) {
		event.preventDefault();
		if (!uploadFile || uploading) return;
		uploading = true;
		try {
			await enrollImage(personId, uploadFile, { isPrimary: uploadPrimary });
			await refresh(`Reference photo added for ${person.name}.`);
		} catch (e) {
			const status = /^(\d{3})/.exec(e.message ?? '')?.[1];
			fail(status === '422' ? 'The photo was not saved: it must show one clear face.'
				: status === '409' ? 'The photo was not saved: the gallery has this exact photo already.'
				: 'The photo may not have been saved: the face service did not confirm it. Check the gallery before trying again.');
			if (status !== '422' && status !== '409') await refresh();
		}
		uploading = false;
	}

	async function makePrimary(imageId) {
		if (busy) return;
		busy = true;
		try {
			await setPrimaryImage(personId, imageId);
			await refresh('Primary photo changed.');
		} catch {
			await refresh('', 'The primary photo may not have changed: the face service did not confirm it. Check the gallery before trying again.');
		}
		busy = false;
	}

	function filter(patch) {
		let changed = values;
		for (const [key, value] of Object.entries(patch)) changed = change(GALLERY, changed, key, value);
		goto(href(GALLERY, changed, page.url), { replaceState: true, keepFocus: true, noScroll: true });
	}
	const clearFilters = () => filter(defaults(GALLERY));

	const STEPS = [
		{ value: 'good', label: 'Good', tone: 'var(--mint)' },
		{ value: 'usable', label: 'Usable', tone: '#7d86a3' },
		{ value: 'low', label: 'Low', tone: 'var(--amber)' }
	];
	const sources = $derived([...new Set([...images.map((image) => image.source), values.source].filter(Boolean))]
		.map((value) => ({ value, label: sourceLabel(value) })));
	const groups = $derived([
		{ id: 'quality', label: 'Photo quality', options: STEPS },
		{ id: 'source', label: 'Source', menu: true, icon: Images, options: sources }
	]);
	const chosen = $derived(Object.fromEntries(['quality', 'source'].filter((key) => values[key]).map((key) => [key, [values[key]]])));
	const counts = $derived(localCounts(images, values, { quality: STEPS.map((step) => step.value), source: sources.map((option) => option.value) }, matchesGallery));
	// One value for a filter: a second chip of a group replaces the first.
	function chips(wanted) {
		const patch = {};
		for (const key of ['quality', 'source']) {
			const now = wanted[key] ?? [];
			patch[key] = now.find((item) => item !== values[key]) ?? (now.includes(values[key]) ? values[key] : '');
		}
		filter(patch);
	}

	function photoName(image) {
		const view = coverage.find((item) => item.id === image.id);
		return [sourceLabel(image.source), image.quality_score != null && `quality ${image.quality_score.toFixed(2)}`,
			view?.available && view.camera, image.id.slice(0, 8)].filter(Boolean).join(' · ');
	}
	const describe = (id) => {
		const image = images.find((item) => item.id === id);
		return image ? photoName(image) : id.slice(0, 8);
	};

	function viewWords(view) {
		const c = view.conditions;
		return [view.camera, c.angle, c.lighting === 'ir' ? 'infrared' : c.lighting === 'day' ? 'daylight' : null,
			c.outdoor && 'outdoors', c.hat && 'hat'].filter(Boolean).join(' · ');
	}

	// One question for one photo or many: how many go, and what recognition
	// of this person rests on afterwards.
	function askPhotos(only = null) {
		if (busy || !person) return;
		const wanted = only ? [only] : images.filter((image) => picked.ids.has(image.id)).map((image) => image.id);
		const plan = photoPlan(images, wanted.filter((id) => !images.find((image) => image.id === id)?.is_primary));
		if (!plan.ids.length) {
			return fail('The primary photo cannot be deleted. Make another photo the primary first.');
		}
		ask = { kind: 'photos', plan, words: confirmDeletePhotos(plan.ids.length, person.name) };
	}

	async function removePhotos() {
		const { plan } = ask;
		const id = personId;
		ask = null;
		busy = true;
		flaws = {};
		let dependent = 0;
		const count = plan.ids.length;
		const outcome = settle(await withProgress(`Deleting ${plural(count, 'reference photo')}`, count, ({ progress, stopped }) => run(plan.ids, {
			size: BULK_LIMITS.images,
			key: (item) => item,
			progress,
			send: async (chunk) => {
				if (stopped()) return chunk.map((item) => ({ id: item, ok: false, status: STOPPED }));
				const reply = await deleteFaceImages(id, chunk);
				dependent += Math.max(0, (reply.removed ?? 0) - (reply.deleted ?? 0));
				return reply.results.map(({ id: item, status }) => ({ id: item, status, ok: status === 'deleted' || status === 'missing' }));
			}
		})));
		const said = result(outcome, { done: 'Deleted', one: 'reference photo', describe: photoFailure, gone: 'missing' });
		const done = outcome.results.filter((item) => item.ok).map((item) => item.id);
		flaws = Object.fromEntries(outcome.results.filter((item) => !item.ok).map((item) => [item.id, photoFailure(item.status)]));
		picked = selection.without(picked, done);
		busy = false;
		const also = dependent ? ` ${plural(dependent, 'automatic photo')} learned from them ${dependent === 1 ? 'was' : 'were'} removed too.` : '';
		report(resultText(said, { not: 'not deleted' }) + also, {
			clean: said.clean,
			details: said.failed.length ? () => (details = said) : null
		});
		await refresh();
	}

	// Deleting the profile: the facts say what goes with it. The number of
	// face events that lose the name is counted while the dialog is open.
	function askProfile() {
		if (busy || !person) return;
		const question = { kind: 'profile', words: confirmDeleteProfile(person.name), photos: images.length, events: undefined };
		ask = question;
		detectionFacets({ person_id: person.id }, AbortSignal.timeout(25000)).then(
			(facets) => { if (ask === question) ask = { ...question, events: Number.isSafeInteger(facets?.total) ? facets.total : null }; },
			() => { if (ask === question) ask = { ...question, events: null }; }
		);
	}
	const profileFacts = $derived(ask?.kind === 'profile' ? [
		{ label: 'Reference photos removed', value: n(ask.photos) },
		ask.events === null
			? { label: 'Face events that lose this name', value: 'Could not be counted', warn: true }
			: { label: 'Face events that lose this name', value: ask.events === undefined ? 'Counting…' : n(ask.events), warn: ask.events > 0 }
	] : []);

	async function removeProfile() {
		const { name } = person;
		const count = images.length;
		ask = null;
		busy = true;
		try {
			await deletePerson(personId);
			generation++;
			show(`Deleted the profile of ${name}. ${count ? `${plural(count, 'reference photo')} removed.` : 'It had no reference photos.'}`);
			await goto('/people');
		} catch {
			await refresh('', `The profile of ${name} may not have been deleted: the face service did not confirm it. Check before trying again.`);
		}
		busy = false;
	}

	$effect(() => {
		if (personId) untrack(() => refresh());
	});
	// A changed filter shows a different gallery, so it starts with nothing selected.
	$effect(() => {
		link;
		untrack(() => {
			picked = selection.none();
			flaws = {};
		});
	});
</script>

<div class="ui people">
	<a class="btn quiet sm back" href="/people"><ArrowLeft aria-hidden="true" />People</a>
	<PeopleHeader
		title={person?.name ?? 'Profile'}
		subtitle={person ? `${plural(images.length, 'reference photo')} · created ${new Date(person.created_at).toLocaleDateString()}` : error ? '' : 'Loading…'}
	>
		{#if person}<StatusPill tone={accessTone(person.access_level)}>{accessLabel(person.access_level)}</StatusPill>{/if}
	</PeopleHeader>

	{#if error}
		<div class="panel">
			{#if error.gone}
				<EmptyState icon={UserRoundX} title={error.title} text={error.text} action="Back to People" href="/people" />
			{:else}
				<EmptyState icon={TriangleAlert} tone="bad" title={error.title} text={error.text} action="Try again" onaction={() => refresh()} />
			{/if}
		</div>
	{:else if !person}
		<div class="stack" role="status" aria-busy="true" aria-label="Loading the profile">
			<div class="panel sk-panel"><Skeleton width="140px" height="16px" /><Skeleton width="60%" height="36px" radius="10px" /></div>
			<div class="panel sk-panel"><Skeleton width="180px" height="16px" /><Skeleton width="80%" height="30px" radius="10px" /><Skeleton width="40%" height="12px" /></div>
			<div class="panel sk-grid">{#each Array(4) as _}<Skeleton height="150px" radius="12px" />{/each}</div>
		</div>
	{:else}
		<div class="stack">
			<section class="panel" aria-label="Profile">
				<div class="panel-head"><h2><UserRound aria-hidden="true" />Profile</h2></div>
				<div class="meta-row">
					<label>Access level
						<select class="field" bind:value={accessDraft} disabled={metaSaving}>
							{#each LEVELS as level}<option value={level}>{accessLabel(level)}</option>{/each}
						</select>
					</label>
					<label class="grow">Notes
						<input class="field" type="text" bind:value={notesDraft} disabled={metaSaving} placeholder="Optional notes" />
					</label>
					<button class="btn primary" onclick={saveMeta}
						disabled={metaSaving || (accessDraft === person.access_level && (notesDraft || '') === (person.notes ?? ''))}>
						{metaSaving ? 'Saving…' : 'Save'}
					</button>
				</div>
			</section>

			{#key reads}
				<ReferenceGuide {person} onresult={refresh} oncoverage={(list) => (coverage = list)} />
			{/key}

			<details class="panel upload">
				<summary>Upload an existing photo</summary>
				<form onsubmit={submitUpload}>
					<div class="upload-row">
						<input type="file" accept="image/*" aria-label="Photo to upload" bind:this={fileInput}
							onchange={(event) => (uploadFile = event.currentTarget.files?.[0] ?? null)} disabled={uploading} />
						<label class="check"><input type="checkbox" bind:checked={uploadPrimary} disabled={uploading} />Set as primary</label>
						<button type="submit" class="btn primary" disabled={uploading || !uploadFile}>{uploading ? 'Enrolling…' : 'Enroll image'}</button>
					</div>
					<p class="meta">Enroll image saves the photo immediately for future recognition. Use a photo of one person with their permission.</p>
				</form>
			</details>

			<section class="gallery" aria-label="Gallery">
				<h2 class="section">Gallery</h2>
				{#if images.length || narrowed}
					<ChipLine label="Gallery filters" dirty={narrowed} onclear={clearFilters}>
						<FilterChips {groups} {chosen} {counts} label="Gallery filters" onchange={chips} clear={false} />
					</ChipLine>
				{/if}

				{#snippet what()}
					<span role="status">
						{#if narrowed}
							<strong>{n(photos.length)} of {plural(images.length, 'reference photo')}</strong> {photos.length === 1 ? 'matches' : 'match'}
						{:else}
							<strong>{plural(images.length, 'reference photo')}</strong>
						{/if}
					</span>
				{/snippet}
				{#snippet tools()}
					<button class="btn sm refresh" onclick={() => refresh()} disabled={loading || busy}><RefreshCw aria-hidden="true" /><span>Refresh</span></button>
				{/snippet}

				<SelectList
					ids={order} {picked} onpick={(changed) => (picked = changed)} noun="reference photos" label="Reference photos"
					actions={[{ label: 'Delete', icon: Trash2, danger: true, run: () => askPhotos() }]} {flaws}
					busy={loading || busy || !!ask} ondelete={(id) => askPhotos(id)} onclear={() => (flaws = {})} {what} {tools}
				>
					{#if !images.length}
						<EmptyState icon={Images} title="No reference photos yet" text={`Guide a new photo or upload one. Without a photo, ${person.name} is not recognised.`} />
					{:else if !photos.length}
						<EmptyState icon={Search} title="No photo matches" text={`The filters look at ${images.length === 1 ? 'the one reference photo' : `all ${n(images.length)} reference photos`}.`} action="Clear filters" onaction={clearFilters} />
					{:else}
						<div class="cards">
							{#each photos as img (img.id)}
								{@const view = coverage.find((item) => item.id === img.id)}
								<PickCard id={img.id} label={`Select photo, ${photoName(img)}`}>
									<div class="photo" class:first={img.is_primary}>
										<button type="button" class="thumb" onclick={() => (lightboxSrc = faceImageUrl(img.id))} aria-label={`Enlarge photo, ${photoName(img)}`}>
											<img src={faceImageUrl(img.id)} alt="" loading="lazy" />
										</button>
										<div class="line">
											<span class="src">{sourceLabel(img.source)}</span>
											{#if img.is_primary}<span class="tag primary">Primary</span>{/if}
										</div>
										<div class="meta num">
											{#if img.quality_score != null}<span>Quality {img.quality_score.toFixed(2)}</span>{/if}
											{#if view}<span class="view">{view.available ? viewWords(view) : 'Photo unavailable'}</span>{/if}
										</div>
										{#if !img.is_primary}
											<div class="acts">
												<button class="btn sm" onclick={() => makePrimary(img.id)} disabled={busy || loading}>Set primary</button>
												<button class="btn sm icon danger" aria-label={`Delete this photo, ${photoName(img)}`} title="Delete this photo"
													onclick={() => askPhotos(img.id)} disabled={busy || loading}><Trash2 aria-hidden="true" /></button>
											</div>
										{/if}
									</div>
								</PickCard>
							{/each}
						</div>
					{/if}
				</SelectList>
			</section>

			<section class="panel" aria-label="Delete this profile">
				<ul class="rowlist">
					<li class="rowline">
						<span class="sym danger"><UserRoundX aria-hidden="true" /></span>
						<span class="what">Delete this profile
							<small>Removes {person.name}, every reference photo and their entries in the face index. Face events stay and lose the name.</small>
						</span>
						<span class="end"><button class="btn danger" onclick={askProfile} disabled={busy}>Delete this profile</button></span>
					</li>
				</ul>
			</section>
		</div>
	{/if}
</div>

{#if lightboxSrc}
	<ImageLightbox src={lightboxSrc} alt="full image" onclose={() => (lightboxSrc = null)} />
{/if}
{#if ask?.kind === 'photos'}
	<ConfirmDialog
		icon={Trash2} title={ask.words.title} text={ask.words.lines} facts={photoFacts(ask.plan, person.name)}
		confirm={ask.words.confirm} onconfirm={removePhotos} oncancel={() => (ask = null)}
	/>
{:else if ask?.kind === 'profile'}
	<ConfirmDialog
		icon={UserRoundX} title={ask.words.title} text={ask.words.lines} facts={profileFacts}
		confirm={ask.words.confirm} onconfirm={removeProfile} oncancel={() => (ask = null)}
	/>
{/if}
{#if details}
	<BulkResult result={details} {describe} onclose={() => (details = null)} />
{/if}

<style>
	.people { overflow-wrap: anywhere; }
	.back { margin: -4px 0 6px -8px; }
	.stack { display: grid; gap: 14px; grid-template-columns: minmax(0, 1fr); }
	.sk-panel { display: grid; gap: 12px; }
	.sk-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; }
	.meta-row { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 10px 12px; }
	.meta-row label { display: grid; gap: 6px; min-width: 0; font-size: 12.5px; font-weight: 550; color: var(--secondary); }
	.meta-row .grow { flex: 1 1 220px; }
	.meta-row .grow .field { width: 100%; }
	.upload summary { cursor: pointer; font-size: 14px; font-weight: 600; color: var(--heading); min-height: 24px; }
	.upload form { margin-top: 14px; display: grid; grid-template-columns: minmax(0, 1fr); gap: 10px; }
	.upload-row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 14px; }
	.upload-row input[type=file] { max-width: 100%; min-width: 0; font-size: 13px; color: var(--secondary); }
	.upload-row input[type=file]::file-selector-button { margin-right: 10px; min-height: 36px; padding: 0 13px; border-radius: var(--radius-control); border: 1px solid var(--strong-edge); background: var(--hover); color: var(--text); font: inherit; font-weight: 550; cursor: pointer; }
	.section { font-size: 17px; font-weight: 630; color: var(--heading); margin: 6px 0 10px; }
	.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 190px), 1fr)); gap: 10px; padding: 12px; }
	.photo { flex: 1 1 100%; min-width: 0; display: flex; flex-direction: column; gap: 8px; }
	.thumb { display: block; width: 100%; aspect-ratio: 1; border-radius: 9px; overflow: hidden; background: var(--panel); cursor: zoom-in; }
	.thumb img { width: 100%; height: 100%; object-fit: cover; display: block; }
	.thumb:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
	.line { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; min-height: 22px; }
	.src { font-size: 13px; font-weight: 600; color: var(--heading); }
	.tag.primary { color: var(--accent); background: var(--selected); }
	.photo .meta { display: flex; flex-direction: column; gap: 2px; font-size: 12px; }
	.acts { display: flex; flex-wrap: wrap; gap: 6px; margin-top: auto; }
	.acts .btn:first-child { flex: 1 1 auto; }
	.rowline .sym.danger { background: var(--tint-danger); color: var(--danger); }
	@media (max-width: 640px) {
		.back { min-height: 44px; }
		.meta-row label, .meta-row .btn { flex: 1 1 100%; }
		.meta-row .field { width: 100%; }
		.upload summary { min-height: 44px; display: flex; align-items: center; }
		.upload-row .btn { flex: 1 1 100%; }
		.upload-row .check { min-height: 44px; }
		.upload-row input[type=file] { min-height: 44px; width: 100%; }
		.upload-row input[type=file]::file-selector-button { min-height: 44px; }
		.cards { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; padding: 8px; }
		.cards :global(article.card) { padding: 8px; }
		.acts { flex-wrap: nowrap; }
		.acts .btn:first-child { min-width: 0; padding-inline: 6px; }
		.acts .btn.icon { flex: none; }
		.rowline .end, .rowline .end .btn { flex: 1 1 100%; }
		/* The heading keeps one line: Refresh is its icon. */
		.refresh { min-width: 44px; padding-inline: 0; }
		.refresh span { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
	}
	@media (max-width: 350px) {
		.cards { grid-template-columns: minmax(0, 1fr); }
		.thumb { max-width: 220px; }
	}
	@media (hover: none) and (pointer: coarse) {
		.upload summary { min-height: 44px; display: flex; align-items: center; }
		.upload-row input[type=file]::file-selector-button { min-height: 44px; }
	}
</style>
