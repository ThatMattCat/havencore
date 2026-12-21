<script>
	import { onMount } from 'svelte';
	import Card from '$lib/components/Card.svelte';
	import { comfyEnhance, comfyGenerate, comfyStatus, getComfyHealth } from '$lib/api';

	let prompt = $state('A watercolor painting of a cabin in a snowy forest at dusk. Warm light spills from the windows onto the snow.');
	let seed = $state();
	let steps = $state();
	let advanced = $state(false);
	let sizes = $state([]);
	let ratio = $state('1:1');
	let size = $derived(sizes.find(s => s.ratio === ratio));
	let supportsEnhance = $state(false);
	let suggestion = $state(null);
	let original = $state(null);
	let pendingRewrite = $state(null);
	let rewriteError = $state('');

	let jobId = $state('');
	let status = $state('idle'); // idle | pending | done | error
	let images = $state([]);
	let elapsedMs = $state(0);
	let error = $state('');

	let pollTimer = null;

	onMount(() => {
		getComfyHealth().then(health => {
			sizes = health.aspect_ratios ?? [];
			supportsEnhance = health.enhance === true;
		}).catch(() => {
			// Keep ordinary square generation available on older agents.
		});
		return () => {
			clearTimeout(pollTimer);
			pendingRewrite?.abort();
		};
	});

	function discard() {
		pendingRewrite?.abort();
		pendingRewrite = null;
		suggestion = null;
		rewriteError = '';
	}

	async function enhance() {
		const controller = new AbortController();
		pendingRewrite = controller;
		rewriteError = '';
		try {
			const result = await comfyEnhance(prompt.trim(), ratio, controller.signal);
			if (controller.signal.aborted) return;
			if (!result.prompt?.trim() || result.prompt.length > 4000) throw new Error();
			suggestion = result.prompt;
		} catch {
			if (!controller.signal.aborted) rewriteError = 'Couldn’t enhance this prompt. Try again or use the original.';
		} finally {
			if (pendingRewrite === controller) pendingRewrite = null;
		}
	}

	function accept() {
		original = prompt;
		prompt = suggestion.trim();
		discard();
	}

	async function generate() {
		error = '';
		images = [];
		elapsedMs = 0;
		status = 'pending';
		try {
			const res = await comfyGenerate({
				prompt: prompt.trim(),
				aspect_ratio: size?.ratio,
				seed: seed ?? undefined,
				steps: steps ?? undefined
			});
			jobId = res.job_id;
			poll();
		} catch (e) {
			error = e.message || String(e);
			status = 'error';
		}
	}

	async function poll() {
		if (!jobId) return;
		try {
			const s = await comfyStatus(jobId);
			status = s.status;
			elapsedMs = s.elapsed_ms;
			if (s.status === 'done') {
				images = s.images;
			} else if (s.status === 'error') {
				error = s.error || 'generation failed';
			} else {
				pollTimer = setTimeout(poll, 1000);
			}
		} catch (e) {
			error = e.message || String(e);
			status = 'error';
		}
	}
</script>

<div class="page">
	<div class="header">
		<a href="/playgrounds" class="back">← Playgrounds</a>
		<h1>Image Generation</h1>
	</div>

	<div class="layout">
		<Card title="Qwen-Image 2.1">
			<div class="field">
				<div class="bar">
					<label for="prompt">Prompt</label>
					{#if pendingRewrite}
						<button class="quiet" onclick={discard}>Cancel</button>
					{:else if suggestion === null}
						{#if original !== null}
							<button class="quiet" onclick={() => { prompt = original; original = null; discard(); }}>Undo</button>
						{/if}
						{#if supportsEnhance}
							<button class="enhance" onclick={enhance} disabled={!prompt.trim() || prompt.length > 4000 || status === 'pending'}>
								<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" aria-hidden="true">
									<path d="M10 4l2.2 6.8L19 13l-6.8 2.2L10 22l-2.2-6.8L1 13l6.8-2.2zM19 1l1.1 3.9L24 6l-3.9 1.1L19 11l-1.1-3.9L14 6l3.9-1.1z"/>
								</svg>
								Enhance
							</button>
						{/if}
					{/if}
				</div>
				<textarea id="prompt" rows="5" bind:value={prompt} oninput={() => { original = null; discard(); }}></textarea>
				<span class="hint">Describe the scene and style in sentences. Put any text to draw in double quotes.</span>
				{#if supportsEnhance && prompt.length > 4000}
					<span class="hint">Enhance accepts up to 4,000 characters.</span>
				{/if}
			</div>
			<div aria-live="polite">
				{#if pendingRewrite}<p class="meta">Enhancing with local AI…</p>{/if}
				{#if rewriteError}<p class="error">{rewriteError}</p>{/if}
			</div>
			{#if suggestion !== null}
				<div class="preview">
					<label class="field">
						<span>Enhanced prompt</span>
						<textarea rows="10" maxlength="4000" bind:value={suggestion} readonly={!!pendingRewrite}></textarea>
					</label>
					<div class="row actions">
						<button disabled={!!pendingRewrite || !suggestion.trim()} onclick={accept}>Use enhanced prompt</button>
						<button class="quiet" disabled={!!pendingRewrite} onclick={enhance}>Try again</button>
						<button class="quiet" onclick={discard}>Discard</button>
					</div>
				</div>
			{/if}

			{#if sizes.length}
				<fieldset>
					<legend>Aspect ratio</legend>
					{#if size}<span class="dimensions">{size.width} × {size.height}</span>{/if}
					<div class="sizes">
						{#each sizes as preset}
							<label class="preset">
								<input type="radio" name="ratio" value={preset.ratio} bind:group={ratio} onchange={discard} />
								<span class="shape" style:width={24 * Math.min(1, preset.width / preset.height) + 'px'}
									style:height={24 * Math.min(1, preset.height / preset.width) + 'px'}></span>
								{preset.ratio}
							</label>
						{/each}
					</div>
				</fieldset>
			{/if}

			<button class="toggle" onclick={() => (advanced = !advanced)}>
				{advanced ? '▾' : '▸'} Advanced
			</button>
			{#if advanced}
				<div class="row">
					<label class="field">
						<span>Seed</span>
						<input type="number" bind:value={seed} min="0" placeholder="random" />
					</label>
					<label class="field">
						<span>Steps</span>
						<input type="number" bind:value={steps} min="1" placeholder="25" />
					</label>
				</div>
			{/if}

			<button class="generate" onclick={generate} disabled={status === 'pending' || !prompt.trim() || !!pendingRewrite || suggestion !== null}>
				{status === 'pending' ? 'Generating…' : 'Generate'}
			</button>
		</Card>

		<Card title="Result">
			{#if error}
				<div class="error">{error}</div>
			{:else if status === 'pending'}
				<div class="generating">
					<div class="spinner"></div>
					<p>Queued… {Math.round(elapsedMs / 1000)}s</p>
				</div>
			{:else if images.length > 0}
				<div class="meta">Completed in {Math.round(elapsedMs / 1000)}s</div>
				<div class="grid">
					{#each images as img}
						<a href={img.url} target="_blank">
							<img src={img.url} alt={img.filename} />
						</a>
					{/each}
				</div>
			{:else}
				<p class="muted">Submit a prompt to generate an image.</p>
			{/if}
		</Card>
	</div>
</div>

<style>
	.header { display: flex; align-items: baseline; gap: 16px; margin-bottom: 20px; }
	.back { color: var(--accent); font-size: 13px; }
	h1 { font-size: 27px; font-weight: 600; color: var(--heading); }
	.layout {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 370px), 1fr));
		align-items: start;
		gap: 16px;
	}
	.field {
		display: flex;
		flex-direction: column;
		gap: 4px;
		margin-bottom: 12px;
		font-size: 13px;
		color: var(--secondary);
	}
	textarea, input[type="number"] {
		background: var(--canvas);
		border: 1px solid var(--edge);
		color: var(--text);
		border-radius: 8px;
		padding: 8px 10px;
		font-size: 14px;
		font-family: inherit;
	}
	textarea { resize: vertical; line-height: 1.5; }
	.bar, .enhance { display: flex; gap: 7px; align-items: center; }
	.bar label { margin-right: auto; }
	.bar { margin-bottom: 4px; }
	.hint, .dimensions { color: #a9b1c3; line-height: 1.45; font-size: 12px; }
	.preview { margin: 16px 0; padding: 14px; border-radius: 10px; background: #22233a; }
	.preview label { gap: 8px; color: #d3c5ff; }
	.preview textarea { field-sizing: content; min-height: 8lh; max-height: min(18lh, 45vh); width: 100%; }
	.actions { flex-wrap: wrap; align-items: center; }
	.actions button { font-size: 13px; padding: 10px; }
	fieldset { container-type: inline-size; border: none; min-width: 0; margin: 20px 0 16px; font-size: 13px; color: var(--secondary); }
	legend { float: left; }
	.dimensions { display: block; text-align: right; font-variant-numeric: tabular-nums; }
	.sizes { clear: both; display: grid; grid-template-columns: repeat(7, 1fr); gap: 6px; padding-top: 9px; }
	.preset {
		position: relative; cursor: pointer; display: grid; justify-items: center; align-items: center;
		grid-template-rows: 26px auto; gap: 6px; padding: 9px 0 7px;
		border: 1px solid #333952; background: #10131e; border-radius: 8px; font-size: 12px;
	}
	.preset input { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0; cursor: pointer; }
	.preset:has(:focus-visible) { outline: 2px solid white; outline-offset: 2px; }
	.preset:hover { border-color: #9083c7; }
	.preset:has(:checked) { background: #322755; color: #ede9fe; border-color: #ab90ff; font-weight: 600; }
	.shape { border: 1.5px solid currentColor; border-radius: 3px; }
	.preset:has(:checked) .shape { background: #8565ce; }
	@container (max-width: 380px) { .sizes { grid-template-columns: repeat(4, 1fr); } }
	@media (max-width: 460px) {
		.actions button:first-child { width: 100%; }
		.actions { justify-content: space-between; }
	}
	.row { display: flex; gap: 10px; }
	.row .field { flex: 1; min-width: 0; }
	button {
		background: linear-gradient(125deg, var(--primary), #7454cf);
		color: white;
		border: none;
		border-radius: 8px;
		padding: 10px 20px;
		font-size: 14px;
		font-weight: 500;
		cursor: pointer;
	}
	button.toggle {
		background: none;
		color: var(--accent);
		padding: 4px 0;
		font-size: 13px;
		text-align: left;
	}
	button.enhance { background: #2b2548; border: 1px solid #594589; color: #decfff; padding: 8px 12px; font-size: 13px; }
	button.quiet { background: none; padding: 8px 5px; color: #c0abff; font-size: 13px; }
	button.generate { width: 100%; margin-top: 10px; min-height: 44px; }
	button:hover:not(:disabled) { filter: brightness(1.16); }
	input[type="number"] { min-width: 0; }
	button:disabled { opacity: 0.5; cursor: not-allowed; }
	.grid {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
		gap: 10px;
	}
	.grid a:only-child { grid-column: 1 / -1; }
	img {
		width: 100%;
		border-radius: 8px;
		border: 1px solid var(--edge);
	}
	.muted { color: var(--muted); font-size: 13px; }
	.meta { color: var(--muted); font-size: 12px; margin-bottom: 10px; }
	.error {
		background: rgba(239, 68, 68, 0.1);
		color: var(--danger);
		padding: 10px 12px;
		border-radius: 8px;
		font-size: 13px;
	}
	.generating {
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 12px;
		padding: 20px;
		color: var(--muted);
	}
	.spinner {
		width: 32px;
		height: 32px;
		border: 3px solid var(--edge);
		border-top-color: var(--violet);
		border-radius: 50%;
		animation: spin 1s linear infinite;
	}
	@keyframes spin { to { transform: rotate(360deg); } }
</style>
