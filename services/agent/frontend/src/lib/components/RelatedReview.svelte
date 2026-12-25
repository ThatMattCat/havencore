<script>
	// The other appearances of one visit: every crop is shown, any can be left
	// out, and the chosen ones get one label or are ignored together. The saved
	// reviews can be undone here until the dialog closes.
	import { onMount, tick } from 'svelte';
	import { applyRelated, listPeople, relatedFaces } from '$lib/api';
	import { clock, matchesEvent, profileOption, reviewCommand, uuid, verifiedReceipt } from '$lib/faceReview';
	import Modal from './Modal.svelte';
	import WrappingSelect from './WrappingSelect.svelte';
	import Pick from '$lib/ui/Pick.svelte';

	let { event, onclose, onresult } = $props();
	let preview = $state(null);
	let people = $state([]);
	let included = $state([]);
	let ready = $state({});
	let target = $state('');
	let action = $state('');
	let saved = $state(null);
	let saving = $state(false);
	let error = $state('');
	let title;
	let active = true;
	let person = $derived(people.find(p => p.id === target));
	let selected = $derived(preview?.items.filter(i => included.includes(i.id)) ?? []);

	onMount(() => {
		const controller = new AbortController();
		const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(25000)]);
		const timer = setTimeout(() => {
			if (!saving) onresult('', 'This preview expired. Refresh the queue. Check Face events for saved changes.');
		}, 120000);
		async function load() {
			try {
				const result = await relatedFaces(event, signal);
				if (!uuid(result.token) || result.items[0].id !== event.id ||
					result.items[0].revision !== event.revision || result.items.length > 8 ||
					new Set(result.items.map(i => i.id)).size !== result.items.length) throw new Error();
				for (const item of result.items) {
					const row = {...event, id:item.id, revision:item.revision, review_state:item.review_state};
					const details = {...item, person_id:null, person_name:null, embedding_contributed:false,
						actions:['label','dismiss'], undo:null};
					if (!uuid(item.id) || item.camera !== event.camera || !Number.isFinite(Date.parse(item.captured_at)) ||
						!matchesEvent(row, details)) throw new Error();
					item.details = details;
				}
				if (result.items.length > 1) people = await listPeople(signal);
				included = [event.id];
				preview = result;
			} catch {
				if (active) error = 'Could not verify the group. Refresh the queue before choosing again.';
			}
		}
		load();
		return () => { active = false; clearTimeout(timer); controller.abort(); };
	});

	const words = (item) => `${item.camera}, ${new Date(item.captured_at).toLocaleDateString()} ${clock(item.captured_at)}, ${item.id.slice(0, 8)}`;
	function include(id) {
		included = included.includes(id) ? included.filter((item) => item !== id) : [...included, id];
	}

	async function choose(next) {
		action = next;
		await tick();
		title?.focus();
	}

	function close(e) {
		if (saving) e?.preventDefault();
		else if (saved) onresult('Review saved. You can undo individual changes in Face events.');
		else onclose();
	}

	async function submit() {
		if (saving || !action || !selected.length || error) return;
		saving = true;
		try {
			const undo = action === 'undo';
			const before = selected.map((i, index) => undo ? {
				...saved[index], actions:['undo'], undo:{...i.details, request_id:saved[index].request_id}
			} : i.details);
			const items = before.map(p => ({id:p.id, command:reviewCommand(p, action, person)}));
			const receipts = await applyRelated(event.id, preview.token, items);
			if (receipts.length !== items.length || !items.every((item, index) =>
				verifiedReceipt(before[index], item.command, person?.name, receipts[index]))) throw new Error();
			if (!active) return;
			if (undo) onresult('Selected appearances restored.');
			else {
				saved = receipts;
				await choose('');
			}
		} catch {
			if (active) onresult('', 'Could not verify the group. Refresh and check Face events before trying again.');
		} finally {
			saving = false;
		}
	}
</script>

<Modal label="Related appearances" onclose={close}>
	<section class="ui sheet wide related">
		<header>
			<h2 tabindex="-1" bind:this={title}>{saved ? 'Review saved' : 'Related appearances'}</h2>
			<button class="btn" onclick={close} disabled={saving}>{saved ? 'Done' : 'Close'}</button>
		</header>
		{#if error}
			<p role="alert">{error}</p>
		{:else if !preview || saving}
			<p role="status">{saving ? 'Checking the result…' : 'Comparing nearby appearances…'}</p>
		{:else if preview.items.length === 1}
			<p>No other clear matches found nearby. Use Review face to change just this event.</p>
		{:else}
			{#if !saved && !action}
				<p>These may be different people. Check each crop and include only the events you want to change. Suggestions expire after two minutes.</p>
			{/if}
			<div class="items">
				{#each action || saved ? selected : preview.items as item (item.id)}
					{@const choosing = !saved && !action}
					<div class="item" data-picked={choosing && included.includes(item.id) ? '' : null}>
						{#if choosing}
							<Pick checked={included.includes(item.id)} disabled={!ready[item.id]} label={words(item)} onchange={() => include(item.id)} />
						{/if}
						<img src={'data:image/jpeg;base64,' + item.crop_jpeg} alt="Face crop"
							onload={({currentTarget: img}) => { if (img.naturalWidth && img.naturalHeight && Math.max(img.naturalWidth,img.naturalHeight) <= 512) ready[item.id] = true; }}
							onerror={() => (error = 'Photo unavailable. Refresh the queue.')} />
						<span>{item.camera}<br/>{new Date(item.captured_at).toLocaleDateString()} · {clock(item.captured_at)} · {item.id.slice(0, 8)}</span>
					</div>
				{/each}
			</div>
			{#if saved}
				<p role="status">{selected.length} saved · {saved[0].person_name ?? 'Ignored'}. No reference photos added.</p>
				{#if action}
					<p>Restore these events to Needs review?</p>
					<div class="buttons">
						<button class="btn" onclick={() => choose('')}>Back</button>
						<button class="btn primary" onclick={submit}>Confirm undo</button>
					</div>
				{:else}
					<div class="buttons"><button class="btn" onclick={() => choose('undo')}>Undo selected reviews</button></div>
				{/if}
			{:else if action}
				<p>{action === 'label' ? 'Label as ' + person.name : 'Ignore in Needs review'} · {selected.length} selected. No reference photos will be added.</p>
				<div class="buttons">
					<button class="btn" onclick={() => choose('')}>Back</button>
					<button class="btn primary" onclick={submit}>Confirm changes</button>
				</div>
			{:else}
				<p role="status">{selected.length} selected · {preview.items.length - selected.length} excluded</p>
				<div class="target">
					<WrappingSelect label="Existing profile" value={target}
						options={[{value:'', text:'Choose an existing profile…'},
							...people.map(profileOption)]}
						onchange={id => target = id} />
				</div>
				<div class="buttons">
					<button class="btn" disabled={!selected.length || Object.keys(ready).length !== preview.items.length}
						onclick={() => choose('dismiss')}>Ignore selected</button>
					<button class="btn primary" disabled={!person || !selected.length || Object.keys(ready).length !== preview.items.length}
						onclick={() => choose('label')}>Label selected</button>
				</div>
			{/if}
		{/if}
	</section>
</Modal>

<style>
	/* The shared sheet, with text and controls that follow the reader's text size. */
	.sheet.wide.related { width: min(31.25rem, 93vw); padding: clamp(14px, 4vw, 24px); font-size: 0.9375rem; overflow-wrap: anywhere; }
	header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px 12px; }
	.sheet.related h2 { font-size: 1.25rem; }
	h2:focus { outline: none; }
	.sheet.related p { font-size: 0.875rem; line-height: 1.5; margin-top: 12px; }
	.items { display: grid; grid-template-columns: minmax(0, 1fr); gap: 8px; margin-top: 14px; }
	.item { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 12px; padding: 10px; border-radius: 12px; border: 1px solid var(--edge); background: var(--canvas); font-size: 0.8125rem; min-width: 0; }
	.item[data-picked] { border-color: var(--selected-edge); background: var(--tint-violet); }
	.item span { flex: 1 1 10rem; color: var(--secondary); line-height: 1.5; }
	img { width: min(22vw, 94px); aspect-ratio: 1; object-fit: contain; border-radius: 8px; background: var(--panel); }
	.target { margin-top: 14px; font-size: 0.9375rem; }
	.related .btn { min-height: 2.75rem; padding-block: 0.3rem; font-size: 0.9375rem; white-space: normal; }
	.sheet.related .buttons .btn { flex: 1 1 max-content; }
	.sheet.related p[role="alert"] { color: var(--amber); }
</style>
