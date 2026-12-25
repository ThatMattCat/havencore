<script>
	// Label or ignore several open faces. Choosing the faces is real work, so
	// it keeps a dialog of its own: every face is shown as the crop the review
	// will be bound to, and any can be left out. Then one confirmation. The
	// work itself runs in the page (`onapply`), with its progress and result
	// in toasts.
	import { onMount, tick } from 'svelte';
	import { listPeople, previewReviews } from '$lib/api';
	import { matchesEvent, profileOption } from '$lib/faceReview';
	import { failures } from '$lib/bulk/runner.js';
	import { MAX_REVIEW, confirmIgnore, confirmLabel, plural, reviewFailure } from '$lib/people/actions.js';
	import { previews } from '$lib/people/review.js';
	import Modal from '$lib/components/Modal.svelte';
	import WrappingSelect from '$lib/components/WrappingSelect.svelte';
	import Pick from '$lib/ui/Pick.svelte';

	let {
		action, // 'label' | 'dismiss'
		rows, // the detections, as listed
		held = 0, // selected faces beyond the limit of one review
		describe, // (id) => words for one face
		onapply, // ({ faces, person, name, goal }) => do it; the dialog closes
		onclose // () => nothing was sent
	} = $props();

	const CHUNK = 10;
	let phase = $state('loading'); // loading | choose | confirm
	let progress = $state({ done: 0, total: 0 });
	let faces = $state.raw([]);
	let refused = $state.raw([]);
	let unread = $state(0);
	let broken = $state.raw([]);
	let included = $state.raw(new Set());
	let ready = $state({});
	let people = $state.raw(null);
	let target = $state('');
	let name = $state('');
	let focus = $state();
	let active = true;

	const title = $derived(action === 'label' ? 'Label faces' : 'Ignore faces');
	const shown = $derived(faces.filter((face) => !broken.includes(face.id)));
	const chosen = $derived(shown.filter((face) => included.has(face.id)));
	const person = $derived(people?.find((item) => item.id === target));
	const goal = $derived(person?.name ?? name.trim());
	const duplicate = $derived(!person && !!people?.some((item) => item.name.toLowerCase() === goal.toLowerCase()));
	const valid = $derived(action === 'dismiss' || !!person ||
		(target === 'new' && !!goal && !duplicate && !/[\x00-\x1f\x7f]/.test(goal)));
	const waiting = $derived(shown.some((face) => !ready[face.id]));
	const problems = $derived([...refused, ...(broken.length ? [{ reason: reviewFailure('unverified'), ids: broken }] : [])]);
	const grouped = $derived(chosen.filter((face) => rows.find((row) => row.id === face.id)?.appearances > 1).length);
	const words = $derived(action === 'label'
		? confirmLabel(chosen.length, goal, !person, grouped) : confirmIgnore(chosen.length, grouped));

	onMount(() => {
		// Face crops are private. Leave them when the page is hidden.
		const hide = () => { if (document.hidden) onclose(); };
		document.addEventListener('visibilitychange', hide);
		load();
		return () => {
			active = false;
			document.removeEventListener('visibilitychange', hide);
		};
	});

	function verified(preview) {
		try {
			return matchesEvent(rows.find((row) => row.id === preview.id), preview) && preview.actions.includes(action);
		} catch {
			return false;
		}
	}

	async function load() {
		const [loaded, list] = await Promise.all([
			previews(rows.map((row) => row.id), {
				size: CHUNK, send: previewReviews, check: verified,
				progress: (done, total) => (progress = { done, total })
			}),
			action === 'label' ? listPeople(AbortSignal.timeout(25000)).catch(() => null) : []
		]);
		if (!active) return;
		faces = loaded.results.filter((item) => item.ok).map((item) => item.detail);
		refused = failures(loaded, reviewFailure);
		unread = loaded.unknown.length + loaded.skipped.length;
		included = new Set(faces.map((face) => face.id));
		people = list;
		await show('choose');
	}

	async function show(next) {
		phase = next;
		await tick();
		focus?.focus();
	}

	function decoded({ currentTarget: img }, id) {
		if (img.naturalWidth && img.naturalHeight && Math.max(img.naturalWidth, img.naturalHeight) <= 512) ready[id] = true;
		else broken = [...broken, id];
	}

	function include(id) {
		const next = new Set(included);
		if (!next.delete(id)) next.add(id);
		included = next;
	}

	const apply = () => onapply({ faces: chosen, person: person ?? null, name, goal });
</script>

<Modal label={title} onclose={onclose}>
	<section class="ui sheet wide">
		{#if phase === 'loading'}
			<h2>{title}</h2>
			<p role="status">Checking each face… {progress.done} of {progress.total}</p>
			<div class="bar" role="progressbar" aria-label="Faces checked" aria-valuemin="0" aria-valuemax={progress.total} aria-valuenow={progress.done}>
				<i style:width={`${progress.total ? (progress.done / progress.total) * 100 : 0}%`}></i>
			</div>
			<div class="buttons"><button class="btn" onclick={() => onclose()}>Cancel</button></div>
		{:else if phase === 'choose'}
			<h2>{title}</h2>
			{#if shown.length}
				<p>Check each face and untick any to leave out. No reference photos are added.</p>
				<div class="faces">
					{#each shown as face (face.id)}
						<div class="face" data-picked={included.has(face.id) ? '' : null}>
							<span class="tick"><Pick checked={included.has(face.id)} disabled={!ready[face.id]} label={describe(face.id)} onchange={() => include(face.id)} /></span>
							<img src={'data:image/jpeg;base64,' + face.crop_jpeg} alt="Face crop"
								onload={(event) => decoded(event, face.id)} onerror={() => (broken = [...broken, face.id])} />
							<span class="words">{describe(face.id)}</span>
						</div>
					{/each}
				</div>
				<p class="count" role="status">{chosen.length} selected · {shown.length - chosen.length} left out</p>
			{:else}
				<p role="alert" class="warning">None of the selected faces can be reviewed now. Refresh the list.</p>
			{/if}
			{#each problems as problem}
				<p class="warning">{problem.reason} · {problem.ids.length}. {problem.ids.length === 1 ? 'It stays' : 'They stay'} selected.</p>
			{/each}
			{#if unread}<p class="warning">Could not check {plural(unread, 'face')}. {unread === 1 ? 'It stays' : 'They stay'} selected.</p>{/if}
			{#if held}<p>Up to {MAX_REVIEW} faces are handled at a time. {plural(held, 'more face')} will stay selected.</p>{/if}
			{#if action === 'label' && shown.length}
				{#if !people}
					<p role="alert" class="warning">Cannot load profiles. Close and reopen to try again.</p>
				{:else}
					<div class="target">
						<WrappingSelect label="Label as" value={target}
							options={[{ value: '', text: 'Choose a profile…' }, { value: 'new', text: 'New profile' },
								...people.map(profileOption)]}
							onchange={(id) => (target = id)} />
						{#if target === 'new'}
							<input class="field" type="text" aria-label="New person name" placeholder="New person name" maxlength="200" autocomplete="off" bind:value={name} />
							{#if duplicate}<p role="alert" class="warning">This name already has a profile. Choose it from the list.</p>{/if}
						{/if}
					</div>
				{/if}
			{/if}
			<div class="buttons">
				<button class="btn" bind:this={focus} onclick={() => onclose()}>Cancel</button>
				{#if shown.length && people}
					<button class="btn primary" disabled={!chosen.length || !valid || waiting} onclick={() => show('confirm')}>
						{action === 'label' ? 'Label selected' : 'Ignore selected'}
					</button>
				{/if}
			</div>
		{:else}
			<h2>{words.title}</h2>
			{#each words.lines as line}<p>{line}</p>{/each}
			<div class="buttons">
				<button class="btn" bind:this={focus} onclick={() => show('choose')}>Back</button>
				<button class="btn primary" onclick={apply}>{words.confirm}</button>
			</div>
		{/if}
	</section>
</Modal>

<style>
	section { overflow-wrap: anywhere; }
	.bar { height: 4px; margin-top: 14px; border-radius: 2px; background: #2b3046; overflow: hidden; }
	.bar i { display: block; height: 100%; background: var(--violet); border-radius: 2px; transition: width .2s linear; }
	.faces { display: grid; grid-template-columns: repeat(auto-fill, minmax(112px, 1fr)); gap: 8px; margin-top: 14px; }
	.face { position: relative; display: grid; gap: 6px; padding: 8px; border-radius: 12px; border: 1px solid var(--edge); background: var(--canvas); min-width: 0; }
	.face[data-picked] { border-color: var(--selected-edge); }
	.tick { position: absolute; top: 4px; left: 4px; border-radius: 10px; background: #12141ed9; }
	img { width: 100%; aspect-ratio: 1; object-fit: contain; border-radius: 8px; background: var(--panel); }
	.face:not([data-picked]) img { opacity: .45; }
	.words { font-size: 12px; line-height: 1.4; color: var(--secondary); }
	section p.count { font-variant-numeric: tabular-nums; }
	section p.warning { color: var(--amber); }
	.target { display: grid; gap: 10px; margin-top: 14px; font-size: 14px; }
	.target .field { width: 100%; min-height: 44px; }
</style>
