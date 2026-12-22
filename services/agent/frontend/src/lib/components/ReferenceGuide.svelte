<script>
	import { onMount } from 'svelte';
	import { listFaceCameras, previewReview } from '$lib/api';
	import { matchesEvent, requestId, reviewCommand, uuid, verifiedReceipt } from '$lib/faceReview';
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

<section class="coverage">
	{#if issue}
		<p role="alert">{issue}</p><button onclick={() => onresult('')}>Refresh profile</button>
	{:else if report}
		<header>
			<h2>Reference coverage</h2>
			<button class="primary" onclick={guide}>Guide a new photo</button>
		</header>
		<div class="counts">
			{#each Object.entries(labels) as [tag, name]}
				<span class:present={report.coverage[tag] > 0}>{name} <strong>{report.coverage[tag]}</strong></span>
			{/each}
		</div>
		<p>{report.missing.length ? 'Missing views · ' + report.missing.map(k => labels[k]).join(', ') : 'All seven views represented.'}</p>
		<h3>Suggested photos</h3>
		{#each report.suggestions as row (row.detection_id)}
			<div class="suggestion">
				<div>
					<strong>{row.camera}</strong> · {views(row.conditions)}
					<p>{reasons[row.reason]} · {new Date(row.captured_at).toLocaleString()}</p>
				</div>
				<button onclick={() => inspect(row)} aria-label={'Check face from ' + row.camera + ' · ' + new Date(row.captured_at).toLocaleString()}>Check face</button>
			</div>
		{:else}
			<p>No suggestions waiting.</p>
		{/each}
	{:else}
		<p role="status">Checking reference coverage…</p>
	{/if}
</section>

{#if phase}
	<Modal label="Reference photo" onclose={close}>
		<section class="guide">
			<h2>{person.name}</h2>
			{#if phase === 'guide'}
				<p>Ask {person.name} first. Stand alone in view. {prompt}</p>
				<label>Home camera
					<select bind:value={camera}>
						<option value="">Choose a camera</option>
						{#each cameras as key}<option value={key}>{key}</option>{/each}
					</select>
				</label>
				<label class="check"><input type="checkbox" bind:checked={hat} /> Wearing a hat</label>
				<p>Capture requests one still. It expires after one minute unless you save it.</p>
				<button class="primary" disabled={!camera} onclick={() => inspect()}>Capture one photo</button>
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
				<label class="check"><input type="checkbox" bind:checked={consent} disabled={!ready} />
					I have permission to save this full photo to recognize {person.name}.</label>
				<button class="primary" disabled={!ready || !consent} onclick={() => decide(true)}>Add reference photo</button>
				{#if proposal}
					<p>Skipping keeps the original event and name.</p>
					<button disabled={!ready} onclick={() => decide(false)}>Skip suggestion</button>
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
			{#if phase === 'unavailable'}
				<button onclick={() => { close(); onresult(''); }}>Refresh profile</button>
			{/if}
			{#if phase !== 'saving'}
				<button onclick={close}>{sample && preview ? 'Discard photo' : 'Cancel'}</button>
			{/if}
		</section>
	</Modal>
{/if}

<style>
	section { background:var(--panel); border:1px solid var(--edge); border-radius:var(--radius); padding:16px;
		display:grid; gap:12px; font-size:15px; line-height:1.45; overflow-wrap:anywhere; }
	.coverage { margin-bottom:20px; }
	.guide { width:min(440px,93vw); grid-template-columns:minmax(0,1fr); }
	header, .counts, .suggestion, .subject, .check { display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
	header, .suggestion { justify-content:space-between; }
	.subject, .check { flex-wrap:nowrap; }
	.subject { padding:12px; border-radius:12px; background:var(--surface); }
	.subject img { width:min(120px,30vw); aspect-ratio:1; object-fit:contain; border-radius:8px; background:var(--canvas); }
	h2 { font-size:20px; letter-spacing:-.025em; }
	h3 { font-size:16px; padding-top:14px; border-top:1px solid var(--edge); }
	p { color:var(--secondary); }
	span { padding:6px 10px; border:1px dashed var(--strong-edge); border-radius:10px; font-size:14px; }
	.present { color:var(--accent); border-style:solid; background:var(--surface); }
	span strong { margin-left:6px; }
	select, button { min-height:44px; border:1px solid var(--strong-edge); border-radius:9px;
		color:var(--text); background:var(--surface); font-weight:600; padding:8px 12px; }
	select { width:100%; margin-top:6px; background:var(--canvas); }
	input { width:20px; height:20px; flex:none; }
	.check { min-height:44px; cursor:pointer; }
	button.primary { background:var(--primary); color:white; border:none; }
	button:enabled:hover { filter:brightness(1.15); }
	button:disabled { opacity:.5; }
	[role="alert"] { color:var(--amber); }
</style>
