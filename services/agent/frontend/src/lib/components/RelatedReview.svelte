<script>
	import { onMount, tick } from 'svelte';
	import { applyRelated, listPeople, relatedFaces } from '$lib/api';
	import { clock, matchesEvent, profileOption, reviewCommand, uuid, verifiedReceipt } from '$lib/faceReview';
	import Modal from './Modal.svelte';
	import WrappingSelect from './WrappingSelect.svelte';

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
	<section>
		<header>
			<h2 tabindex="-1" bind:this={title}>{saved ? 'Review saved' : 'Related appearances'}</h2>
			<button onclick={close} disabled={saving}>{saved ? 'Done' : 'Close'}</button>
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
			{#each action || saved ? selected : preview.items as item (item.id)}
				<label class="item">
					{#if !saved && !action}
						<input type="checkbox" value={item.id} bind:group={included} disabled={!ready[item.id]} />
					{/if}
					<img src={'data:image/jpeg;base64,' + item.crop_jpeg} alt="Face crop"
						onload={({currentTarget: img}) => { if (img.naturalWidth && img.naturalHeight && Math.max(img.naturalWidth,img.naturalHeight) <= 512) ready[item.id] = true; }}
						onerror={() => (error = 'Photo unavailable. Refresh the queue.')} />
					<span>{item.camera}<br/>{new Date(item.captured_at).toLocaleDateString()} · {clock(item.captured_at)} · {item.id.slice(0, 8)}</span>
				</label>
			{/each}
			{#if saved}
				<p role="status">{selected.length} saved · {saved[0].person_name ?? 'Ignored'}. No reference photos added.</p>
				{#if action}
					<p>Restore these events to Needs review?</p>
					<button onclick={submit}>Confirm undo</button>
				{:else}
					<button onclick={() => choose('undo')}>Undo selected reviews</button>
				{/if}
			{:else if action}
				<p>{action === 'label' ? 'Label as ' + person.name : 'Ignore in Needs review'} · {selected.length} selected. No reference photos will be added.</p>
				<button onclick={submit}>Confirm changes</button>
				<button onclick={() => choose('')}>Back</button>
			{:else}
				<p role="status">{selected.length} selected · {preview.items.length - selected.length} excluded</p>
				<WrappingSelect label="Existing profile" value={target}
					options={[{value:'', text:'Choose an existing profile…'},
						...people.map(profileOption)]}
					onchange={id => target = id} />
				<button disabled={!person || !selected.length || Object.keys(ready).length !== preview.items.length}
					onclick={() => choose('label')}>Label selected</button>
				<button disabled={!selected.length || Object.keys(ready).length !== preview.items.length}
					onclick={() => choose('dismiss')}>Ignore selected</button>
			{/if}
		{/if}
	</section>
</Modal>

<style>
	section { display:grid; gap:12px; width:min(31.25rem,93vw); max-width:100%; grid-template-columns:minmax(0,1fr); padding:16px; background:var(--panel);
		border:1px solid var(--strong-edge); border-radius:var(--radius); font-size:0.9375rem; overflow-wrap:anywhere; }
	header,.item { display:flex; flex-wrap:wrap; gap:12px; align-items:center; }
	header { justify-content:space-between; }
	h2 { font-size:1.25rem; }
	p,span { color:var(--secondary); line-height:1.5; }
	.item { padding:10px; border-radius:10px; background:var(--surface); font-size:0.8125rem; min-width:0; }
	.item span { flex:1 1 10rem; }
	.item:has(input) { cursor:pointer; }
	img { width:min(22vw,94px); aspect-ratio:1; object-fit:contain; background:var(--canvas); }
	input { width:20px; height:20px; flex:none; }
	button { min-width:0; min-height:44px; padding:8px; border:1px solid var(--strong-edge);
		border-radius:8px; background:var(--surface); color:var(--text); }
	button:enabled:hover { background:var(--hover); }
	button:disabled { opacity:.5; }
	[role="alert"] { color:var(--amber); }
</style>
