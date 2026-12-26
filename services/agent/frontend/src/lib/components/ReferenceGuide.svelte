<script>
	// A person's reference coverage on their profile: which views the gallery
	// has, the photos the service suggests, and the guide to one new photo
	// (one still on demand, shown before it is saved, gone after a minute).
	// It belongs on a page that has the class `ui`.
	import { onMount } from 'svelte';
	import { listFaceCameras, previewReview } from '$lib/api';
	import { matchesEvent, requestId, reviewCommand, uuid, verifiedReceipt } from '$lib/faceReview';
	import { ScanFace } from '$lib/icons';
	import Modal from './Modal.svelte';

	let { person, onresult, oncoverage } = $props();
	let report = $state(null);
	let issue = $state('');
	let phase = $state('');
	let cameras = $state([]);
	let camera = $state('');
	let hat = $state(false);
	let proposal = $state(null);
	let sample = $state(null);
	let preview = $state(null);
	let ready = $state(false);
	let consent = $state(false);
	let generation = 0;
	let timer;
	let active = true;
	const labels = { front:'Front', left:'Left', right:'Right', day:'Daylight', ir:'Infrared', outdoor:'Outdoors', hat:'Hat' };
	const reasons = { weak_match:'Weak match', gallery_full:'Automatic limit reached',
		unverified_basis:'Match needs verification', review_only:'Manual review requested' };
	const prompts = { front:'Look straight at the camera.', left:'Turn slightly to the left.', right:'Turn slightly to the right.' };
	const prompt = $derived(prompts[report?.missing.find(tag => tag in prompts)] ?? 'Choose a missing view when convenient.');
	const views = c => [c.angle, c.lighting, c.outdoor && 'outdoor', c.hat && 'hat'].filter(Boolean).map(k => labels[k]).join(' · ');

	async function gallery(body) {
		const response = await fetch('/api/face/people/' + encodeURIComponent(person.id) + '/gallery/v1', {
			method: body ? 'POST' : 'GET', cache:'no-store', redirect:'error',
			headers: body ? {'Content-Type':'application/json'} : {},
			body: body && JSON.stringify(body), keepalive:body?.action === 'discard',
			signal:AbortSignal.timeout(25000)
		});
		if (!response.ok) throw new Error(String(response.status));
		return response.json();
	}

	async function load() {
		const token = ++generation;
		issue = '';
		try {
			const data = await gallery();
			if (!active || token !== generation) return;
			if (data.person_id !== person.id || !Array.isArray(data.missing) || !data.coverage ||
				data.images.length !== person.images.length || !data.images.every(i => person.images.some(p => p.id === i.id)) ||
				!data.suggestions.every(s => uuid(s.detection_id) && Number.isSafeInteger(s.revision))) throw Error();
			report = data;
			oncoverage(data.images);
		} catch {
			if (active && token === generation) issue = 'Coverage unavailable. Refresh the profile to check for changes.';
		}
	}

	function close(event) {
		if (phase === 'saving') return event?.preventDefault();
		generation++;
		clearTimeout(timer);
		if (sample) gallery({action:'discard', ...sample}).catch(() => {});
		sample = proposal = preview = null;
		ready = consent = hat = false;
		camera = phase = '';
		cameras = [];
	}

	onMount(() => {
		load();
		const hidden = () => { if (document.hidden && phase) close(); };
		document.addEventListener('visibilitychange', hidden);
		return () => {
			document.removeEventListener('visibilitychange', hidden);
			active = false;
			close();
		};
	});

	async function guide() {
		const token = ++generation;
		phase = 'choosing';
		try {
			const options = await listFaceCameras();
			if (token !== generation) return;
			cameras = [...new Set(options.filter(c => c.camera_exists).map(c => c.camera_entity))];
			if (cameras.length === 1) camera = cameras[0];
			phase = cameras.length ? 'guide' : 'offline';
		} catch {
			if (token === generation) phase = 'offline';
		}
	}

	async function inspect(row = null) {
		const token = ++generation;
		proposal = row;
		phase = 'waiting';
		try {
			if (row) {
				const result = await previewReview(row.detection_id, AbortSignal.timeout(25000));
				if (token !== generation) return;
				const event = {id:row.detection_id, revision:row.revision, review_state:row.review_state,
					person_id:person.id, person_name:person.name, outcome:'identified', embedding_contributed:false,
					snapshot_available:true, review_eligible:false};
				if (!matchesEvent(event, result) || !result.actions.includes('add_reference')) throw Error();
				preview = result;
			} else {
				if (!cameras.includes(camera)) throw Error();
				sample = {sample_id:requestId(), camera};
				const result = await gallery({action:'capture', ...sample, hat});
				if (token !== generation) return;
				if (result.person_id !== person.id || result.sample_id !== sample.sample_id || result.camera !== camera ||
					result.action !== 'capture' || result.conditions.hat !== hat || !/^[a-f0-9]{64}$/.test(result.proof) ||
					!result.crop_jpeg || !(result.ttl_seconds > 0 && result.ttl_seconds <= 60)) throw Error();
				preview = result;
				timer = setTimeout(() => {
					if (token === generation) {
						close();
						phase = 'expired';
					}
				}, result.ttl_seconds * 1000);
			}
			phase = 'review';
		} catch (e) {
			if (token === generation) phase = e.message === '422' ? 'unclear' : 'unavailable';
		}
	}

	async function decide(approve) {
		if (phase !== 'review' || !ready || (approve ? !consent : !proposal)) return;
		clearTimeout(timer);
		phase = 'saving';
		const existing = id => report.images.some(photo => photo.id === id);
		try {
			if (proposal && approve) {
				const command = reviewCommand(preview, 'add_reference');
				const receipt = await gallery({action:'approve', detection_id:proposal.detection_id, command});
				if (!verifiedReceipt(preview, command, person.name, receipt) || existing(receipt.reference_id)) throw Error();
			} else if (proposal) {
				const receipt = await gallery({action:'skip', detection_id:proposal.detection_id, expected_revision:proposal.revision});
				if (receipt.person_id !== person.id || receipt.action !== 'skip' || receipt.detection_id !== proposal.detection_id) throw Error();
			} else {
				const receipt = await gallery({action:'save_reference', ...sample, proof:preview.proof});
				if (receipt.person_id !== person.id || receipt.action !== 'save_reference' || !uuid(receipt.reference_id) ||
					receipt.sample_id !== sample.sample_id || receipt.camera !== sample.camera || existing(receipt.reference_id)) throw Error();
			}
			if (active) onresult(approve ? 'Reference photo added for ' + person.name + '.' : 'Suggestion skipped. The event and name are unchanged.');
		} catch {
			if (active) onresult('', 'Could not verify the change. Check the refreshed gallery before trying again.');
		}
	}
</script>

<section class="panel coverage" aria-label="Reference coverage">
	{#if issue}
		<p role="alert">{issue}</p><button class="btn" onclick={() => onresult('')}>Refresh profile</button>
	{:else}
		<!-- The head is there from the start, and the wait is as tall as a report with no suggestion. -->
		<div class="panel-head">
			<h2><ScanFace aria-hidden="true" />Reference coverage</h2>
			<span class="grow"></span>
			<button class="btn primary" disabled={!report} onclick={guide}>Guide a new photo</button>
		</div>
	{/if}
	{#if issue}
	{:else if report}
		<div class="counts">
			{#each Object.entries(labels) as [tag, name]}
				<span class="view" class:present={report.coverage[tag] > 0}>{name} <strong>{report.coverage[tag]}</strong></span>
			{/each}
		</div>
		<p>{report.missing.length ? 'Missing views · ' + report.missing.map(k => labels[k]).join(', ') : 'All seven views represented.'}</p>
		<h3>Suggested photos</h3>
		<ul class="rowlist">
			{#each report.suggestions as row (row.detection_id)}
				<li class="rowline">
					<span class="what">
						<span><strong>{row.camera}</strong> · {views(row.conditions)}</span>
						<small>{reasons[row.reason]} · {new Date(row.captured_at).toLocaleString()}</small>
					</span>
					<span class="end">
						<button class="btn" onclick={() => inspect(row)} aria-label={'Check face from ' + row.camera + ' · ' + new Date(row.captured_at).toLocaleString()}>Check face</button>
					</span>
				</li>
			{:else}
				<li class="none">No suggestions waiting.</li>
			{/each}
		</ul>
	{:else}
		<p role="status" class="checking">Checking reference coverage…</p>
	{/if}
</section>

{#if phase}
	<Modal label="Reference photo" onclose={close}>
		<section class="ui sheet guide">
			<h2>{person.name}</h2>
			{#if phase === 'guide'}
				<p>Ask {person.name} first. Stand alone in view. {prompt}</p>
				<label class="camera">Home camera
					<select class="field" bind:value={camera}>
						<option value="">Choose a camera</option>
						{#each cameras as key}<option value={key}>{key}</option>{/each}
					</select>
				</label>
				<label class="check"><input type="checkbox" bind:checked={hat} /> Wearing a hat</label>
				<p>Capture requests one still. It expires after one minute unless you save it.</p>
			{:else if phase === 'review'}
				<div class="subject">
					<img alt="Selected face for {person.name}" src={'data:image/jpeg;base64,' + preview.crop_jpeg}
						onload={e => {
							const size = Math.max(e.currentTarget.naturalWidth, e.currentTarget.naturalHeight);
							if (size > 0 && size <= 512) ready = true;
							else phase = 'unavailable';
						}} onerror={() => phase = 'unavailable'} />
					<div>
						<strong>{proposal?.camera ?? camera}</strong>
						<p>{views(proposal?.conditions ?? preview.conditions)}</p>
						<p>{proposal ? reasons[proposal.reason] : 'Guided photo · expires in one minute'}</p>
					</div>
				</div>
				<label class="check consent"><input type="checkbox" bind:checked={consent} disabled={!ready} />
					I have permission to save this full photo to recognize {person.name}.</label>
				{#if proposal}
					<p>Skipping keeps the original event and name.</p>
				{/if}
			{:else if phase === 'saving'}
				<p role="status">Checking the saved result…</p>
			{:else if phase === 'choosing' || phase === 'waiting'}
				<p role="status">{phase === 'choosing' ? 'Finding home cameras…' : 'Checking the selected face…'}</p>
			{:else}
				<p role="alert">{phase === 'offline' ? 'No home cameras available.' : phase === 'unclear'
					? 'Show one clear face. No photo was saved.' : phase === 'expired'
					? 'The photo expired without being saved.' : 'Photo unavailable or changed. Refresh the profile before trying again.'}</p>
			{/if}
			{#if phase !== 'saving'}
				<div class="buttons">
					<button class="btn" onclick={close}>{sample && preview ? 'Discard photo' : 'Cancel'}</button>
					{#if phase === 'unavailable'}
						<button class="btn" onclick={() => { close(); onresult(''); }}>Refresh profile</button>
					{:else if phase === 'guide'}
						<button class="btn primary" disabled={!camera} onclick={() => inspect()}>Capture one photo</button>
					{:else if phase === 'review'}
						{#if proposal}
							<button class="btn" disabled={!ready} onclick={() => decide(false)}>Skip suggestion</button>
						{/if}
						<button class="btn primary" disabled={!ready || !consent} onclick={() => decide(true)}>Add reference photo</button>
					{/if}
				</div>
			{/if}
		</section>
	</Modal>
{/if}

<style>
	.coverage { font-size: 14px; line-height: 1.45; overflow-wrap: anywhere; }
	.coverage p { margin-top: 10px; font-size: 13px; color: var(--secondary); }
	.coverage > p[role="alert"] { margin: 0 0 12px; }
	.coverage > .checking { margin-top: 0; min-height: 136px; }
	@media (max-width: 640px) { .coverage > .checking { min-height: 190px; } }
	.counts { display: flex; flex-wrap: wrap; gap: 6px; }
	.view { padding: 4px 10px; border: 1px dashed var(--strong-edge); border-radius: var(--radius-tag); font-size: 13px; color: var(--muted); }
	.view strong { margin-left: 5px; font-variant-numeric: tabular-nums; }
	.view.present { border-style: solid; border-color: transparent; background: var(--well); color: var(--heading); }
	h3 { margin-top: 16px; padding-top: 14px; border-top: 1px solid var(--edge); font-size: 14px; font-weight: 620; color: var(--heading); }
	.rowline .what strong { font-weight: 600; color: var(--heading); }
	.none { padding-top: 8px; font-size: 13px; color: var(--muted); }
	.coverage p[role="alert"], .sheet.guide p[role="alert"] { color: var(--amber); }
	.guide { overflow-wrap: anywhere; }
	.guide .camera { display: grid; gap: 6px; margin-top: 14px; font-size: 13px; font-weight: 550; color: var(--secondary); }
	.guide .camera .field { width: 100%; min-height: 44px; font-size: max(16px, 0.875rem); }
	.guide .check { display: flex; align-items: flex-start; gap: 10px; margin-top: 12px; min-height: 44px; padding-block: 11px; font-size: 14px; line-height: 1.45; color: var(--text); }
	.guide .check input { width: 20px; height: 20px; margin-top: 1px; }
	.subject { display: flex; align-items: center; gap: 12px; margin-top: 14px; padding: 12px; border-radius: 12px; border: 1px solid var(--edge); background: var(--canvas); }
	.subject img { width: min(120px, 30vw); aspect-ratio: 1; object-fit: contain; border-radius: 8px; background: var(--panel); }
	.subject div { min-width: 0; }
	.subject strong { color: var(--heading); }
	.guide .subject p { margin-top: 3px; font-size: 13px; }
	.guide .btn { min-height: 44px; white-space: normal; }
</style>
