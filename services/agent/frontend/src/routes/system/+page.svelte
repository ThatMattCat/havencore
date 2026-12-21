<script>
	import { onMount } from 'svelte';
	import Card from '$lib/components/Card.svelte';
	import Modal from '$lib/components/Modal.svelte';
	import StatusBadge from '$lib/components/StatusBadge.svelte';
	import LogStream from '$lib/components/LogStream.svelte';
	import { getStatus, getTools, getLLMProvider, setLLMProvider } from '$lib/api';
	import { currentDeviceName, setDeviceName } from '$lib/stores/chat';

	let status = $state(null);
	let tools = $state(null);
	let loading = $state(true);
	let filter = $state('');
	let matches = $derived(Object.entries(tools?.tools_by_server ?? {}).map(([server, entries]) => ({
		server,
		entries: entries.filter(tool => [server, tool.name, tool.description].some(field =>
			field?.toLowerCase().includes(filter.trim().toLowerCase())))
	})).filter(group => group.entries.length));

	let deviceNameDraft = $state($currentDeviceName ?? '');
	let savedFlash = $state(false);
	let savedFlashTimer = null;

	// Agent-LLM provider toggle (vllm | anthropic | openai).
	let llmProvider = $state(null); // { provider, model, valid, since } | null
	let llmSaving = $state(false);
	let llmSavedFlash = $state(false);
	let llmSavedFlashTimer = null;
	let llmError = $state('');
	let pendingProvider = $state(null);

	function saveDeviceName() {
		setDeviceName(deviceNameDraft || null);
		savedFlash = true;
		if (savedFlashTimer) clearTimeout(savedFlashTimer);
		savedFlashTimer = setTimeout(() => (savedFlash = false), 1500);
	}

	function selectProvider(name) {
		if (!llmSaving && llmProvider?.provider !== name) pendingProvider = name;
	}

	async function confirmProvider() {
		if (!pendingProvider || llmSaving) return;
		const name = pendingProvider;
		pendingProvider = null;
		llmSaving = true;
		llmError = '';
		try {
			const updated = await setLLMProvider(name);
			llmProvider = { ...llmProvider, ...updated };
			llmSavedFlash = true;
			if (llmSavedFlashTimer) clearTimeout(llmSavedFlashTimer);
			llmSavedFlashTimer = setTimeout(() => (llmSavedFlash = false), 1500);
		} catch (e) {
			llmError = e?.message ?? String(e);
		} finally {
			llmSaving = false;
		}
	}

	onMount(async () => {
		[status, tools, llmProvider] = await Promise.all([
			getStatus().catch(() => null), getTools().catch(() => null), getLLMProvider().catch(() => null)
		]);
		loading = false;
	});

	function getModelName(models) {
		try {
			return models?.data?.[0]?.id || 'Unknown';
		} catch {
			return 'Unknown';
		}
	}
</script>

<div class="system-page">
	<h1 class="page-title">System</h1>

	{#if loading}
		<p class="muted">Loading system info...</p>
	{:else}
		<div class="grid">
			<Card title="Service health">
				{#if status}
					<div class="status-list">
						<div class="status-row">
							<span>{status.agent.name}</span>
							<StatusBadge status={status.agent.healthy ? 'healthy' : 'unhealthy'} label={status.agent.healthy ? 'Running' : 'Down'}/>
						</div>
						<div class="status-row">
							<span>PostgreSQL</span>
							<StatusBadge status={status.database.connected ? 'healthy' : 'unhealthy'} label={status.database.connected ? 'Connected' : 'Disconnected'}/>
						</div>
						<div class="status-row">
							<span>Local vLLM</span>
							<StatusBadge status={status.llm.healthy ? 'healthy' : 'unhealthy'} label={status.llm.healthy ? 'Online' : 'Offline'}/>
						</div>
						{#if status.llm.healthy && status.llm.models}
							<div class="mono">{getModelName(status.llm.models)}</div>
						{:else if status.llm.error}
							<div class="error-detail">{status.llm.error}</div>
						{/if}
					</div>
				{:else}
					<p class="muted">Service status unavailable</p>
				{/if}
			</Card>

			<!-- Model provider (runtime toggle) -->
			<Card title="Model provider">
				{#if llmProvider}
					<div class="status-list">
						<div class="provider-options">
							<button
								class="btn {llmProvider.provider === 'vllm' ? 'primary' : 'ghost'}"
								aria-pressed={llmProvider.provider === 'vllm'}
								disabled={llmSaving}
								onclick={() => selectProvider('vllm')}
							>
								vLLM (local)
							</button>
							<button
								class="btn {llmProvider.provider === 'anthropic' ? 'primary' : 'ghost'}"
								aria-pressed={llmProvider.provider === 'anthropic'}
								disabled={llmSaving}
								onclick={() => selectProvider('anthropic')}
							>
								Anthropic
							</button>
							<button
								class="btn ghost"
								disabled
								title="OpenAI provider not wired yet"
							>
								OpenAI (soon)
							</button>
						</div>
						<div class="status-row">
							<span>Active</span>
							<span class="value mono">{llmProvider.provider}{llmProvider.model ? ` · ${llmProvider.model}` : ''}</span>
						</div>
						<p class="provider-hint">
							Applies to chat and autonomy. The compatibility API always uses vLLM.
							{#if llmSavedFlash}<span class="saved-flash">· saved</span>{/if}
						</p>
						{#if llmError}
							<div class="error-detail" role="alert">{llmError}</div>
						{/if}
					</div>
				{:else}
					<p class="muted">Provider unavailable</p>
				{/if}
			</Card>

			<!-- This browser (device-name attribution for chat turns) -->
			<Card title="This browser">
				<div class="status-list">
					<div class="status-row">
						<span>Device name</span>
						<span class="value">{$currentDeviceName ?? 'Not set'}</span>
					</div>
					<div class="device-edit">
						<input
							class="device-input"
							type="text"
							maxlength="64"
							aria-label="Device name" placeholder="e.g. Office laptop"
							bind:value={deviceNameDraft}
							onkeydown={(e) => e.key === 'Enter' && saveDeviceName()}
						/>
						<button class="device-save" onclick={saveDeviceName}>
							{savedFlash ? 'Saved' : 'Save'}
						</button>
					</div>
					<p class="device-hint">
						Identifies turns from this browser in History and Metrics.
						Stored locally — leave blank to send unattributed.
					</p>
				</div>
			</Card>

		</div>

		<div class="catalog">
			<!-- MCP Servers -->
			<Card title="MCP Servers">
				{#if status}
					<div class="status-list">
						<div class="status-row">
							<span>Connected</span>
							<span class="value">{status.mcp.connected_servers?.length || 0} / {status.mcp.configured_servers?.length || 0}</span>
						</div>
						<div class="status-row">
							<span>Total Tools</span>
							<span class="value">{status.mcp.total_mcp_tools || 0}</span>
						</div>
					</div>

					{#if status.mcp.connected_servers?.length > 0}
						<div class="server-list">
							<h3 class="sub-header">Connected</h3>
							{#each status.mcp.connected_servers as server}
								<div class="server-row">
									<StatusBadge status="healthy" label={server} />
									{#if status.mcp.tools_by_server?.[server]}
										<span class="tool-badge">{status.mcp.tools_by_server[server]} tools</span>
									{/if}
								</div>
							{/each}
						</div>
					{/if}

					{#if status.mcp.failed_servers && Object.keys(status.mcp.failed_servers).length > 0}
						<div class="server-list">
							<h3 class="sub-header">Failed</h3>
							{#each Object.entries(status.mcp.failed_servers) as [name, err]}
								<div class="server-row">
									<StatusBadge status="unhealthy" label={name} />
									<span class="error-text">{err}</span>
								</div>
							{/each}
						</div>
					{/if}
				{:else}
					<p class="muted">Server status unavailable</p>
				{/if}
			</Card>

			<Card title="Tools by server">
				{#if tools?.tools_by_server}
					<input class="device-input" type="search" placeholder="Search tools, servers and descriptions…" aria-label="Search tools" bind:value={filter}/>
					{#each matches as group (group.server)}
						<details open={!!filter.trim()}>
							<summary>{group.server} <span class="tool-badge">{group.entries.length}</span></summary>
							<div class="tool-list">
								{#each group.entries as tool}
									<div class="tool-item">
										<span class="tool-name">{tool.name}</span>
										{#if tool.description}<span class="tool-desc">{tool.description}</span>{/if}
									</div>
								{/each}
							</div>
						</details>
					{:else}
						<p class="muted">{filter.trim() ? 'No matching tools' : 'No tools registered'}</p>
					{/each}
				{:else}
					<p class="muted">Tools unavailable</p>
				{/if}
			</Card>
		</div>

		<div class="logs-section">
			<Card title="Live logs">
				<LogStream />
			</Card>
		</div>
	{/if}
</div>

{#if pendingProvider}
	<Modal label="Change model provider" onclose={() => pendingProvider = null}>
		<div class="confirm">
			<h2>Switch to {pendingProvider === 'anthropic' ? 'Anthropic' : 'local vLLM'}?</h2>
			<p>This changes the next chat turn and autonomy run for everyone using HavenCore.</p>
			{#if pendingProvider === 'anthropic'}
				<p>Prompts and their context will be sent to Anthropic outside your home network. Usage charges may apply.</p>
			{/if}
			<div class="provider-options">
				<button class="btn ghost" onclick={() => pendingProvider = null}>Cancel</button>
				<button class="btn primary" onclick={confirmProvider}>Switch provider</button>
			</div>
		</div>
	</Modal>
{/if}

<style>
	.confirm { width: min(430px, 90vw); padding: 24px; background: var(--panel); border: 1px solid var(--strong-edge); border-radius: var(--radius); }
	.confirm h2 { font-size: 20px; }
	.confirm p { margin-top: 12px; font-size: 15px; line-height: 1.5; color: var(--secondary); }
	.confirm .provider-options { justify-content: end; margin-top: 24px; }
	.logs-section {
		margin-top: 16px;
	}
	.page-title {
		font-size: 27px;
		font-weight: 600;
		margin-bottom: 20px;
		color: var(--heading);
	}

	.system-page { overflow-wrap: anywhere; }
	.catalog { display: grid; grid-template-columns: minmax(264px, 1fr) minmax(0, 2fr); gap: 16px; margin-top: 16px; align-items: start; }
	.catalog .device-input { width: 100%; margin-bottom: 14px; min-height: 42px; }
	details { border-top: 1px solid var(--edge); }
	summary { font-size: 14px; padding: 11px 0; cursor: pointer; }
	summary:hover, details[open] summary { color: var(--accent); }
	summary span { float: right; }
	@media(max-width: 900px) { .catalog { grid-template-columns: minmax(0, 1fr); } }

	.muted {
		color: var(--muted);
		font-size: 13px;
	}

	.grid {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(100%, 284px), 1fr));
		gap: 16px;
	}

	.status-list {
		display: flex;
		flex-direction: column;
		gap: 10px;
	}

	.status-row {
		gap: 10px; flex-wrap: wrap;
		display: flex;
		justify-content: space-between;
		align-items: center;
		font-size: 14px;
		color: var(--secondary);
	}

	.value {
		color: var(--text);
		font-weight: 500;
	}

	.mono {
		font-family: monospace;
		font-size: 13px;
	}

	.error-detail {
		font-size: 12px;
		color: var(--danger);
		background: rgba(239, 68, 68, 0.1);
		padding: 8px 10px;
		border-radius: 6px;
		word-break: break-word;
	}

	.server-list {
		margin-top: 12px;
		padding-top: 10px;
		border-top: 1px solid var(--edge);
	}

	.sub-header {
		font-size: 11px;
		font-weight: 600;
		text-transform: uppercase;
		color: var(--muted);
		margin-bottom: 8px;
	}

	.server-row {
		gap: 5px; flex-wrap: wrap;
		display: flex;
		justify-content: space-between;
		align-items: center;
		padding: 6px 0;
	}

	.tool-badge {
		font-size: 11px;
		color: var(--muted);
		background: var(--selected);
		padding: 2px 8px;
		border-radius: 10px;
	}

	.error-text {
		font-size: 11px;
		color: var(--danger);
		max-width: 200px;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.tool-list {
		display: flex;
		flex-direction: column;
		gap: 8px;
	}

	.tool-item {
		display: flex;
		flex-direction: column;
		gap: 2px;
		padding: 6px 0;
		border-bottom: 1px solid var(--hover);
	}

	.tool-item:last-child {
		border-bottom: none;
	}

	.tool-name {
		font-size: 13px;
		font-weight: 500;
		color: var(--accent);
		font-family: monospace;
	}

	.tool-desc {
		font-size: 12px;
		color: var(--muted);
		line-height: 1.4;
	}

	.device-edit {
		display: flex;
		gap: 8px;
		margin-top: 4px;
	}

	.device-input {
		flex: 1;
		min-width: 0;
		background: var(--canvas);
		border: 1px solid var(--edge);
		border-radius: 6px;
		padding: 8px 10px;
		color: var(--text);
		font-size: 13px;
		font-family: inherit;
		outline: none;
		transition: border-color 0.15s;
	}

	.device-input:focus {
		border-color: var(--primary);
	}

	.device-input::placeholder {
		color: var(--muted);
	}

	.device-save {
		padding: 6px 14px;
		background: var(--selected);
		border: 1px solid var(--edge);
		border-radius: 6px;
		color: var(--accent);
		font-size: 12px;
		cursor: pointer;
		transition: background 0.15s, border-color 0.15s;
	}

	.device-save:hover {
		background: var(--edge);
		border-color: var(--primary);
	}

	.device-hint {
		font-size: 12px;
		color: var(--muted);
		line-height: 1.4;
		margin-top: 4px;
	}

	.provider-options {
		display: flex;
		gap: 8px;
		flex-wrap: wrap;
	}

	.btn {
		padding: 8px 14px;
		border-radius: 8px;
		font-size: 13px;
		font-weight: 500;
		border: 1px solid transparent;
		cursor: pointer;
		transition: all 0.15s;
		font-family: inherit;
	}

	.btn:disabled {
		opacity: 0.5;
		cursor: not-allowed;
	}

	.btn.primary {
		background: linear-gradient(125deg, var(--primary), #7454cf);
		color: white;
	}

	.btn.primary:hover:not(:disabled) {
		filter: brightness(1.1);
	}

	.btn.ghost {
		background: var(--hover);
		border-color: var(--edge);
		color: var(--secondary);
	}

	.btn.ghost:hover:not(:disabled) {
		background: var(--selected);
	}

	.provider-hint {
		font-size: 12px;
		color: var(--muted);
		line-height: 1.4;
		margin-top: 4px;
	}

	.saved-flash {
		color: var(--mint);
		font-weight: 500;
	}
</style>
