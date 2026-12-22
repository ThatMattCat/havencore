<script>
	import { onMount, tick } from 'svelte';
	import { Activity, FlaskConical, RefreshCw, Settings2 } from '$lib/icons';

	const examples = {
		entry: 'Entry · Distant visitors', garden: 'Garden · Moving leaves',
		path: 'Path · Brief visits', drive: 'Drive · Passing lights', gate: 'Gate · At the limit'
	};
	const modes = {
		normal: 'Normal', timeout: 'Lost acknowledgement', offline: 'Readback offline',
		conflict: 'Another editor', mismatch: 'Wrong value returned'
	};
	const outcomes = {
		applied: 'Change verified', restored: 'Restore verified',
		mismatch: 'Readback differs from the reviewed change. Restart the example.',
		conflict: 'Another editor changed this setting. Restart the example.',
		unavailable: 'Readback unavailable. Check the setting before continuing.'
	};
	let example = $state('entry');
	let mode = $state('normal');
	let run = $state('');
	let result = $state(null);
	let busy = $state(false);
	let error = $state('');
	let heading = $state();
	let notice = $state();
	let current = $derived(result?.preview?.current);
	let change = $derived(result?.preview?.change);
	let restore = $derived(change?.operation === 'restore');
	let review = $derived(result?.review);
	let delay = $derived(current?.control === 'delay');
	let unit = $derived(delay ? ' ms' : '');
	let active;
	let timer;

	function clear(message = '') {
		active?.abort();
		clearTimeout(timer);
		result = null;
		error = message;
		busy = false;
	}

	function hide() {
		clear(run ? 'Simulation hidden. Check the setting to resume.' : 'Restart the example to begin.');
	}

	function matches(data, body, before) {
		if (data.schema_version !== 1 || data.simulation !== true || !data.run || (run && run !== data.run)) return false;
		if ((body.action === 'review') !== Boolean(data.review)) return false;
		if (data.status === 'unavailable') return !data.review && data.preview === null;
		const reading = data.preview?.current;
		if (reading?.camera !== 'demo_' + example) return false;
		if (data.review) {
			return data.mode === mode && data.preview.change?.operation === body.operation &&
				reading.revision === body.expected && reading.entity === before.current.entity &&
				reading.value === before.current.value && data.preview.change.target === before.change.target;
		}
		if (body.action === 'confirm' && data.status !== 'mismatch') {
			return data.status === (before.change.operation === 'apply' ? 'applied' : 'restored') &&
				reading.entity === before.current.entity && reading.value === before.change.target &&
				reading.revision === before.current.revision + 1;
		}
		return data.status === 'ready' || Object.hasOwn(outcomes, data.status);
	}

	async function send(action) {
		if (busy || document.hidden) return;
		const before = result?.preview;
		const body = {schema_version:1, action};
		if (action === 'start') {
			run = '';
			mode = 'normal';
			body.example = example;
		} else body.run = run;
		if (action === 'review') Object.assign(body, {operation:change.operation, expected:current.revision, mode});
		if (action === 'confirm') Object.assign(body, {review, approved:true});

		clear();
		active = new AbortController();
		const {signal} = active;
		busy = true;
		const deadline = setTimeout(() => clear(run ? 'No reply. Check the setting again.' : 'No reply. Restart the example.'), 10000);
		try {
			const reply = await fetch('/api/camera-calibration', {
				method:'POST', credentials:'omit', redirect:'error', cache:'no-store', signal,
				headers:{'X-HavenCore-Dashboard':'camera-calibration','Content-Type':'application/json'},
				body:JSON.stringify(body)
			});
			const data = await reply.json();
			if (signal.aborted) return;
			if (reply.status === 410) {
				run = '';
				error = 'This simulation ended. Restart the example.';
			} else if (reply.status === 409) {
				error = 'The review expired or the setting changed. Check the setting again.';
			} else if (!reply.ok || !matches(data, body, before)) {
				throw new Error();
			} else {
				run = data.run;
				result = data;
				if (data.review) timer = setTimeout(() => clear('Review expired. Check the setting again.'), 90000);
				else mode = 'normal';
			}
		} catch {
			if (signal.aborted) return;
			error = run ? 'No verified reply. Check the setting before continuing.' : 'Simulation unavailable. Restart to try again.';
		} finally {
			clearTimeout(deadline);
			if (!signal.aborted) {
				busy = false;
				await tick();
				if (error || !current) notice?.focus();
				else if (action !== 'start') heading?.focus();
			}
		}
	}

	onMount(() => {
		if (!document.hidden) send('start');
		else hide();
		return () => clear();
	});
</script>

<svelte:document onvisibilitychange={() => { if (document.hidden) hide(); }} />
<svelte:window onpagehide={hide} />

<div class="intro">
	<h2><FlaskConical size={21}/> Calibration simulator</h2>
	<p>Changes stay on a simulated Home Assistant device. Cameras and alerts stay untouched.</p>
</div>
<div class="bar">
	<label>Example
		<select value={example} disabled={busy} onchange={e => { example = e.currentTarget.value; send('start'); }}>
			{#each Object.entries(examples) as [id, name]}<option value={id}>{name}</option>{/each}
		</select>
	</label>
	<button disabled={busy} onclick={() => send('start')}><RefreshCw size={16}/> Restart example</button>
</div>
<div role="status" bind:this={notice} tabindex="-1">
	{#if busy}
		<p>Checking the simulated device…</p>
	{:else if error || result?.status === 'unavailable'}
		<p class="warning">{error || outcomes.unavailable}</p>
		{#if run}<button onclick={() => send('read')}>Check setting</button>{/if}
	{:else if current && !review && result.status !== 'ready'}
		<p class:success={change} class:warning={!change}>
			{result.timed_out ? 'Lost acknowledgement. ' : ''}{outcomes[result.status]}{change ? ' · Read back ' + current.value + unit + ' at revision ' + current.revision : ''}
		</p>
	{/if}
</div>
{#if current}
	{@const baseline = result.preview.baseline}
	<div class="grid">
		<section>
			<h3 tabindex="-1" bind:this={heading}><Settings2 size={19}/>
				{review ? 'Owner review' : restore ? 'Restore option' : change ? 'Suggested change' : 'Current setting'}
			</h3>
			<p>{current.camera} · {delay ? 'Detection delay' : 'Sensitivity'} · Revision {current.revision}</p>
			<div class="values">
				{current.value}{unit}
				{#if change}
					{@const delta = change.target - current.value}
					<span>to {change.target}{unit}</span>
					<small>({delta > 0 ? '+' : ''}{delta}{unit})</small>
				{/if}
			</div>
			<p>Range {current.minimum}–{current.maximum}{unit} · Step {current.step}{unit}</p>
			<code>{current.entity}</code>
			<h4>Affected automations</h4>
			<p>{current.automations.join(' · ')}</p>
		</section>

		<section>
			<h3><Activity size={19}/> Synthetic replay</h3>
			<table>
				<thead><tr><th scope="col">Outcome</th><th scope="col">Now</th>{#if change}<th scope="col">{restore ? 'Restored' : 'Proposed'}</th>{/if}</tr></thead>
				<tbody>
					<tr><th scope="row">Visitors detected</th><td>{baseline.detected} / {baseline.visitors}</td>
						{#if change}<td>{change.projected.detected} / {change.projected.visitors}</td>{/if}</tr>
					<tr><th scope="row">False triggers</th><td>{baseline.false_triggers} / {baseline.distractions}</td>
						{#if change}<td>{change.projected.false_triggers} / {change.projected.distractions}</td>{/if}</tr>
				</tbody>
			</table>
			{#if restore}
				<p>Restoring the previous value also brings back the original replay results.</p>
			{:else if change}
				{#if change.projected.detected > baseline.detected}
					<p>{delay ? 'A shorter delay catches brief visits' : 'Higher sensitivity catches weaker movement'} without adding false triggers here.</p>
				{:else}
					<p>{delay ? 'A longer delay filters brief movement' : 'Lower sensitivity filters weaker movement'} while keeping all the same visitors in this example.</p>
				{/if}
			{:else if result.status === 'ready'}
				<p class="warning">Sensitivity is at its limit. No single step improves these results.</p>
			{/if}
			<p>Real camera history cannot show events the device never reported.</p>
		</section>
	</div>

	{#if change}
		<div class="actions">
			{#if review}
				<p>Simulated response · {modes[result.mode]}. Confirm only the change above.</p>
				<div class="bar">
					<button class="primary" onclick={() => send('confirm')}>{restore ? 'Confirm simulated restore' : 'Confirm simulated change'}</button>
					<button onclick={() => send('read')}>Cancel</button>
				</div>
			{:else}
				<div class="bar">
					<label>Simulated response
						<select bind:value={mode}>
							{#each Object.entries(modes) as [id, name]}<option value={id}>{name}</option>{/each}
						</select>
					</label>
					<button class="primary" onclick={() => send('review')}>{restore ? 'Review restore' : 'Review change'}</button>
				</div>
			{/if}
		</div>
	{/if}
{/if}

<style>
	.intro { margin-bottom:1rem; }
	h2, h3, button, .bar, .values { display:flex; gap:.6rem; align-items:center; }
	h2 { font-size:1.2rem; }
	h3 { font-size:1.04rem; color:var(--accent); }
	h4 { margin-top:1.1rem; font-size:.95rem; }
	p, label, code, th { font-size:.92rem; line-height:1.55; color:var(--secondary); }
	p { margin:.4rem 0; }
	code { display:block; overflow-wrap:anywhere; color:var(--text); }
	.bar, .values { flex-wrap:wrap; }
	.bar { align-items:end; gap:.8rem; margin:.7rem 0 1rem; }
	label { display:grid; gap:.25rem; min-width:0; }
	button, select { background:var(--surface); border:1px solid var(--strong-edge); border-radius:10px; min-height:44px; padding:.5rem .85rem; max-width:100%; }
	button { font-weight:600; font-size:.93rem; color:var(--accent); }
	select { color:var(--heading); }
	button.primary { background:var(--primary); color:white; border-color:transparent; }
	button:hover { border-color:var(--accent); }
	button:disabled { color:var(--muted); }
	.grid { display:grid; gap:var(--gap); grid-template-columns:repeat(auto-fit,minmax(min(100%,22rem),1fr)); margin:1rem 0; }
	section { padding:clamp(.95rem,2vw,1.35rem); background:var(--panel); border:1px solid var(--edge); border-radius:var(--radius); }
	.values { margin:.85rem 0; font-size:1.65rem; font-weight:650; font-variant-numeric:tabular-nums; }
	.values span { color:var(--accent); }
	small { font-size:1rem; color:var(--secondary); }
	table { width:100%; border-collapse:collapse; margin:.65rem 0 .9rem; }
	th { font-weight:500; text-align:left; }
	td, th { border-bottom:1px solid var(--edge); padding:.6rem 0; }
	td, thead th:not(:first-child) { padding-left:.45rem; text-align:right; }
	td { font-weight:600; white-space:nowrap; }
	.actions { margin-top:1.2rem; }
	.warning { color:var(--amber); }
	.success { color:var(--mint); }
</style>
