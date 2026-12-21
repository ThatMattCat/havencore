<script>
	import { onMount } from 'svelte';
	import { goto, replaceState } from '$app/navigation';
	import { page } from '$app/state';
	import { ArrowLeft, MessagesSquare, Trash2 } from '$lib/icons';
	import { listConversations, getConversation, resumeConversation, deleteConversation, deleteAllConversations, getConversationDeviceName } from '$lib/api';
	import { setSessionId, messages as chatMessages, clearMessages } from '$lib/stores/chat';

	let conversations = $state([]);
	let selectedConv = $state(null);
	let selectedMessages = $state(null);
	let viewMode = $state('llm');
	let loading = $state(true);
	let loadingDetail = $state(false);
	let error = $state('');
	let offset = $state(0);
	let atEnd = $state(false);
	const limit = 20;

	onMount(async () => {
		await loadConversations();
		const id = page.url.searchParams.get('entry');
		const match = id && conversations.find(conv => String(conv.id) === id);
		if (error) return;
		if (match) await selectConversation(match);
		else if (id) error = 'This save is no longer in the most recent conversations.';
	});

	async function loadConversations() {
		loading = true;
		error = '';
		try {
			const data = await listConversations(limit, offset);
			conversations = data.conversations;
			atEnd = conversations.length < limit;
		} catch (e) {
			error = e.message;
		}
		loading = false;
	}

	let detail;
	function setSelection(conv) {
		const url = new URL(page.url);
		if (conv) url.searchParams.set('entry', conv.id);
		else url.searchParams.delete('entry');
		replaceState(url, page.state);
		selectedConv = conv;
		selectedMessages = null;
		loadingDetail = false;
	}

	async function selectConversation(conv) {
		setSelection(conv);
		error = '';
		detail?.scrollTo(0, 0);
		viewMode = 'llm';
		loadingDetail = true;
		try {
			const data = await getConversation(conv.session_id, conv.id);
			if (selectedConv?.id !== conv.id) return;
			selectedMessages = data.conversation;
		} catch (e) {
			if (selectedConv?.id !== conv.id) return;
			error = e.message;
		}
		loadingDetail = false;
	}

	const SUMMARY_PREFIX = '[Prior conversation summary]';

	function isSummaryMessage(msg) {
		return (
			msg.role === 'system' &&
			typeof msg.content === 'string' &&
			msg.content.startsWith(SUMMARY_PREFIX)
		);
	}

	function summaryBody(msg) {
		const rest = msg.content.slice(SUMMARY_PREFIX.length);
		return rest.startsWith('\n') ? rest.slice(1) : rest.trimStart();
	}

	function shouldRenderMessage(msg) {
		if (msg.role !== 'system') return true;
		return isSummaryMessage(msg);
	}

	function formatTime(iso) {
		if (!iso) return '';
		return new Date(iso).toLocaleString();
	}

	async function nextPage() {
		if (atEnd) return;
		const prevOffset = offset;
		offset += limit;
		await loadConversations();
		if (conversations.length === 0) {
			// Rolled past the end — restore prior page and mark as end.
			offset = prevOffset;
			atEnd = true;
			await loadConversations();
			atEnd = true;
		}
	}

	function prevPage() {
		offset = Math.max(0, offset - limit);
		loadConversations();
	}

	let resumingSid = $state(null);
	let deletingId = $state(null);
	let deletingAll = $state(false);

	async function handleDeleteAll() {
		if (!window.confirm('Delete all stored conversations? This cannot be undone. Active sessions can save again.')) {
			return;
		}
		deletingAll = true;
		try {
			await deleteAllConversations();
			conversations = [];
			setSelection(null);
			offset = 0;
			atEnd = true;
		} catch (e) {
			error = `Delete all failed: ${e.message || e}`;
		} finally {
			deletingAll = false;
		}
	}

	async function handleDelete(conv, event) {
		if (event) event.stopPropagation();
		const dname = getConversationDeviceName(conv);
		const label = dname ? `"${dname}"` : conv.session_id.slice(-8);
		const when = formatTime(conv.created_at);
		if (!window.confirm(`Delete the ${label} conversation from ${when}? This cannot be undone.`)) {
			return;
		}
		deletingId = conv.id;
		try {
			await deleteConversation(conv.session_id, conv.id);
			conversations = conversations.filter((c) => c.id !== conv.id);
			if (selectedConv?.id === conv.id) {
				setSelection(null);
			}
		} catch (e) {
			error = `Delete failed: ${e.message || e}`;
		} finally {
			deletingId = null;
		}
	}

	const USER_MESSAGE_RE = /### User Message\n([\s\S]*)/;

	function stripUserMessageWrapper(content) {
		if (typeof content !== 'string') return '';
		const match = content.match(USER_MESSAGE_RE);
		return match ? match[1].trim() : content.trim();
	}

	function lastUserIndex(messages) {
		if (!Array.isArray(messages)) return -1;
		for (let i = messages.length - 1; i >= 0; i--) {
			if (messages[i]?.role === 'user') return i;
		}
		return -1;
	}

	function mapResumedMessages(raw) {
		if (!Array.isArray(raw)) return [];
		const now = Date.now();
		const lastUser = lastUserIndex(raw);
		const out = [];
		for (let i = 0; i < raw.length; i++) {
			const m = raw[i];
			if (!m || typeof m !== 'object') continue;
			const role = m.role;
			const content = typeof m.content === 'string' ? m.content : '';
			if (role === 'system' && content.startsWith(SUMMARY_PREFIX)) {
				out.push({
					role: 'summary',
					content: summaryBody(m),
					events: [],
					timestamp: now,
				});
			} else if (role === 'user') {
				const text = stripUserMessageWrapper(content);
				if (text) {
					out.push({ role: 'user', content: text, events: [], timestamp: now });
				}
			} else if (role === 'assistant') {
				// Mirror GLM-4.5-Air's chat_template.jinja: reasoning_content is
				// only rendered for assistant messages newer than the most
				// recent user message — those are the ones the model will
				// actually see <think>…</think> for on the next turn. Older
				// assistants get an empty <think></think> from the template
				// regardless of what's stored, so we hide their reasoning here
				// to keep the resumed view faithful to what the AI sees.
				const events = [];
				if (
					i > lastUser &&
					typeof m.reasoning_content === 'string' &&
					m.reasoning_content.trim()
				) {
					events.push({
						type: 'reasoning',
						content: m.reasoning_content,
						iteration: 1,
					});
				}
				if (content.trim()) {
					out.push({ role: 'assistant', content, events, timestamp: now });
				}
				// assistant with empty content (tool-call-only step) is dropped
				// — no live events array to drive ToolCallCard.
			}
			// 'tool' messages and base 'system' messages are dropped.
		}
		return out;
	}

	async function handleResume(conv, event) {
		// Prevent the row's selectConversation click.
		if (event) event.stopPropagation();
		resumingSid = conv.session_id;
		try {
			const result = await resumeConversation(conv.session_id);
			clearMessages();
			chatMessages.set(mapResumedMessages(result.messages));
			setSessionId(result.session_id);
			await goto('/chat');
		} catch (e) {
			error = `Resume failed: ${e.message || e}`;
		} finally {
			resumingSid = null;
		}
	}

</script>

<div class="history-page">
	<div class="page-header">
		<h1 class="page-title">History</h1>
		{#if conversations.length > 0}
			<button
				class="delete-all-btn"
				onclick={handleDeleteAll}
				disabled={deletingAll}
				title="Delete every stored conversation"
			>
				{deletingAll ? 'Deleting…' : 'Delete all'}
			</button>
		{/if}
	</div>

	{#if error}
		<div class="error-banner">{error}</div>
	{/if}

	<div class="history-layout" class:reading={!!selectedConv}>
		<div class="conversation-list-panel">
			{#if loading}
				<p class="muted">Loading...</p>
			{:else if conversations.length === 0}
				<p class="muted">No conversations stored yet</p>
			{:else}
				{#each conversations as conv}
					{@const dname = getConversationDeviceName(conv)}
					<div class="conv-row" class:selected={selectedConv?.id === conv.id}>
						<button
							class="conv-item"
							onclick={() => selectConversation(conv)}
						>
							{#if dname}
								<div class="conv-device">{dname}</div>
							{/if}
							<div class="conv-time">{formatTime(conv.created_at)}</div>
							<div class="conv-info">
								{conv.message_count} {conv.message_count === 1 ? 'message' : 'messages'}
								{#if !dname}<span class="conv-sid">· {conv.session_id.slice(-8)}</span>{/if}
							</div>
						</button>
						<button
							class="resume-btn"
							onclick={(e) => handleResume(conv, e)}
							disabled={resumingSid === conv.session_id}
							title="Resume this conversation in /chat"
						>
							{resumingSid === conv.session_id ? '…' : 'Resume'}
						</button>
						<button
							class="delete-btn"
							onclick={(e) => handleDelete(conv, e)}
							disabled={deletingId === conv.id}
							title="Delete this conversation"
							aria-label="Delete conversation"
						>
							{#if deletingId === conv.id}…{:else}<Trash2 size={16}/>{/if}
						</button>
					</div>
				{/each}

				<div class="pagination">
					<button onclick={prevPage} disabled={offset === 0}>Previous</button>
					<span class="page-info">
						Page {Math.floor(offset / limit) + 1}
						{#if atEnd}<span class="end-hint">· end</span>{/if}
					</span>
					<button onclick={nextPage} disabled={atEnd}>Next</button>
				</div>
			{/if}
		</div>

		<div class="conversation-detail-panel" bind:this={detail}>
			{#if selectedConv}
				<div class="mobile-actions">
					<button onclick={() => setSelection(null)}><ArrowLeft size={16}/>Conversations</button>
					<button disabled={!!resumingSid} onclick={() => handleResume(selectedConv)}>Resume</button>
				</div>
			{/if}
			{#if !selectedConv}
				<div class="empty-detail">
					<MessagesSquare size={35}/>
					<p>{conversations.length ? 'Choose a conversation to view its messages' : 'No saved conversations'}</p>
					<a href="/chat">Open chat →</a>
				</div>
			{:else if loadingDetail}
				<p class="muted">Loading conversation...</p>
			{:else if selectedMessages}
				{@const rollingSummary = selectedMessages[0]?.metadata?.rolling_summary}
				{@const hasRollingSummary = typeof rollingSummary === 'string' && rollingSummary.trim().length > 0}
				<div class="detail-header">
					<div class="detail-header-meta">
						<h2>{formatTime(selectedConv.created_at)}</h2>
						<span class="muted">
							{#if getConversationDeviceName(selectedConv)}{getConversationDeviceName(selectedConv)} · {/if}
							{selectedConv.message_count} {selectedConv.message_count === 1 ? 'message' : 'messages'} · {selectedConv.session_id.slice(-8)}
						</span>
					</div>
					{#if hasRollingSummary}
						<button
							class="view-toggle"
							onclick={() => (viewMode = viewMode === 'llm' ? 'raw' : 'llm')}
							title={viewMode === 'llm'
								? 'Show the pre-summary message buffer (debug view)'
								: 'Show the rolling summary the LLM saw on subsequent turns'}
						>
							{viewMode === 'llm' ? 'Show raw transcript' : 'Show summary view'}
						</button>
					{/if}
				</div>
				{#if hasRollingSummary && viewMode === 'llm'}
					<div class="message-list">
						<div class="msg summary">
							<span class="msg-role">Prior conversation summary</span>
							<div class="msg-content">{rollingSummary}</div>
						</div>
					</div>
				{:else if selectedMessages.length > 0}
					{@const rawMessages = selectedMessages[0].messages}
					{@const detailLastUser = lastUserIndex(rawMessages)}
					<div class="message-list">
						{#each rawMessages as msg, idx}
							{#if shouldRenderMessage(msg)}
								{#if isSummaryMessage(msg)}
									<div class="msg summary">
										<span class="msg-role">Prior conversation summary</span>
										<div class="msg-content">{summaryBody(msg)}</div>
									</div>
								{:else}
									<div class="msg" class:user={msg.role === 'user'} class:assistant={msg.role === 'assistant'} class:tool={msg.role === 'tool'}>
										<span class="msg-role">{msg.role}</span>
										{#if msg.role === 'assistant' && idx > detailLastUser && typeof msg.reasoning_content === 'string' && msg.reasoning_content.trim()}
											<details class="reasoning-card">
												<summary class="reasoning-card-header">
													<span class="reasoning-card-label">Reasoning</span>
													<span class="reasoning-card-hint">click to view</span>
												</summary>
												<div class="reasoning-card-body">{msg.reasoning_content}</div>
											</details>
										{/if}
										<div class="msg-content">
											{#if typeof msg.content === 'string'}
												{msg.content}
											{:else}
												<pre>{JSON.stringify(msg.content, null, 2)}</pre>
											{/if}
										</div>
									</div>
								{/if}
							{/if}
						{/each}
					</div>
				{/if}
			{/if}
		</div>
	</div>
</div>

<style>
	.history-page { display: flex; flex-direction: column; height: 100%; }
	.mobile-actions { display: none; }
	.empty-detail { flex-direction: column; gap: 14px; font-size: 15px; color: var(--muted); text-align: center; }
	.empty-detail a { color: var(--accent); }
	.detail-header { flex-wrap: wrap; overflow-wrap: anywhere; }
	.msg { overflow-wrap: anywhere; }
	.page-header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		margin-bottom: 20px;
		gap: 12px;
	}

	.page-title {
		font-size: 27px;
		font-weight: 600;
		color: var(--heading);
	}

	.delete-all-btn {
		padding: 6px 14px;
		background: var(--hover);
		border: 1px solid var(--edge);
		border-radius: 8px;
		color: var(--danger);
		font-size: 13px;
		font-weight: 500;
		cursor: pointer;
		transition: background 0.15s, border-color 0.15s;
	}

	.delete-all-btn:hover:not(:disabled) {
		background: #2a1a1f;
		border-color: #7f1d1d;
	}

	.delete-all-btn:disabled {
		opacity: 0.5;
		cursor: wait;
	}

	.error-banner {
		background: rgba(239, 68, 68, 0.1);
		border: 1px solid #7f1d1d;
		color: var(--danger);
		padding: 12px 16px;
		border-radius: 8px;
		margin-bottom: 16px;
		font-size: 14px;
	}

	.muted {
		color: var(--muted);
		font-size: 13px;
	}

	.history-layout {
		display: flex;
		gap: 16px;
		flex: 1; min-height: 0;
	}

	.conversation-list-panel {
		width: min(39%, 380px);
		flex-shrink: 0;
		overflow-y: auto;
		display: flex;
		flex-direction: column;
		gap: 9px;
	}

	.conv-row { display: flex; gap: 5px; align-items: center; background: var(--panel); border: 1px solid var(--edge); padding: 9px; border-radius: 14px; }
	.conv-row:hover { background: var(--surface); }
	.conv-row.selected { background: var(--selected); border-color: var(--violet); }
	.conv-item { flex: 1; padding: 5px; text-align: left; border-radius: 5px; }
	.resume-btn, .mobile-actions button { border-radius: 9px; padding: 10px; background: var(--hover); font-size: 13px; font-weight: 550; color: var(--accent); }
	.resume-btn:hover, .mobile-actions button:hover { background: var(--primary); color: white; }
	.delete-btn { padding: 9px; display: flex; color: var(--muted); }
	.delete-btn:hover { color: var(--danger); }
	.conv-row button:disabled { opacity: .5; }
	@media(max-width: 1050px) {
		.history-layout:not(.reading) .conversation-detail-panel, .reading .conversation-list-panel { display: none; }
		.history-layout .conversation-list-panel { width: 100%; }
		.mobile-actions { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 18px; }
		.mobile-actions button { display: flex; gap: 6px; align-items: center; }
	}
	.conv-device {
		font-size: 11px;
		font-weight: 600;
		text-transform: uppercase;
		letter-spacing: 0.04em;
		color: var(--accent);
		margin-bottom: 4px;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.conv-time {
		font-size: 13px;
		color: var(--text);
		margin-bottom: 4px;
	}

	.conv-info {
		font-size: 12px;
		color: var(--muted);
	}

	.conv-sid {
		margin-left: 4px;
		color: var(--muted);
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}

	.pagination {
		display: flex;
		justify-content: space-between;
		align-items: center;
		padding: 12px 0;
		gap: 8px;
	}

	.pagination button {
		padding: 6px 12px;
		background: var(--selected);
		border: 1px solid var(--edge);
		border-radius: 6px;
		color: var(--muted);
		font-size: 12px;
		cursor: pointer;
	}

	.pagination button:disabled {
		opacity: 0.4;
		cursor: not-allowed;
	}

	.page-info {
		font-size: 12px;
		color: var(--muted);
	}

	.end-hint {
		color: var(--muted);
		margin-left: 4px;
	}

	.conversation-detail-panel {
		flex: 1;
		background: var(--panel);
		border: 1px solid var(--edge);
		border-radius: var(--radius);
		padding: 16px;
		overflow-y: auto;
	}

	.empty-detail {
		display: flex;
		align-items: center;
		justify-content: center;
		height: 100%;
	}

	.detail-header {
		display: flex;
		justify-content: space-between;
		align-items: center;
		gap: 12px;
		margin-bottom: 16px;
		padding-bottom: 12px;
		border-bottom: 1px solid var(--edge);
	}

	.detail-header-meta {
		display: flex;
		flex-direction: column;
		gap: 2px;
	}

	.detail-header h2 {
		font-size: 16px;
		font-weight: 600;
		color: var(--heading);
	}

	.view-toggle {
		padding: 6px 10px;
		background: var(--hover);
		border: 1px solid var(--edge);
		border-radius: 6px;
		color: var(--accent);
		font-size: 12px;
		cursor: pointer;
		flex-shrink: 0;
		transition: background 0.15s, border-color 0.15s;
	}

	.view-toggle:hover {
		background: var(--selected);
		border-color: var(--primary);
	}

	.message-list {
		display: flex;
		flex-direction: column;
		gap: 8px;
	}

	.msg {
		padding: 10px 12px;
		border-radius: 8px;
		font-size: 13px;
	}

	.msg.user {
		background: var(--hover);
	}

	.msg.assistant {
		background: var(--surface);
	}

	.msg.tool {
		background: #1a2218;
		border-left: 3px solid var(--mint);
	}

	.msg.summary {
		background: var(--surface);
		border-left: 3px solid var(--accent);
		font-style: italic;
	}

	.msg.summary .msg-role {
		color: var(--accent);
		font-style: normal;
		letter-spacing: 0.04em;
	}

	.msg-role {
		display: block;
		font-size: 11px;
		font-weight: 600;
		text-transform: uppercase;
		color: var(--muted);
		margin-bottom: 4px;
	}

	.msg.user .msg-role { color: #818cf8; }
	.msg.assistant .msg-role { color: var(--accent); }
	.msg.tool .msg-role { color: var(--mint); }

	.msg-content {
		color: var(--secondary);
		line-height: 1.5;
		white-space: pre-wrap;
		word-break: break-word;
	}

	.msg-content pre {
		background: var(--canvas);
		padding: 8px;
		border-radius: 6px;
		font-size: 11px;
		overflow-x: auto;
	}

	.reasoning-card {
		background: #15182a;
		border: 1px solid var(--edge);
		border-left: 3px solid #c4b5fd;
		border-radius: 8px;
		padding: 8px 12px;
		margin: 6px 0;
		font-size: 12px;
	}

	.reasoning-card-header {
		display: flex;
		align-items: center;
		gap: 8px;
		cursor: pointer;
		color: #c4b5fd;
		font-weight: 600;
		list-style: none;
		user-select: none;
	}

	.reasoning-card-header::-webkit-details-marker {
		display: none;
	}

	.reasoning-card-label {
		letter-spacing: 0.04em;
		text-transform: uppercase;
		font-size: 11px;
	}

	.reasoning-card-hint {
		margin-left: auto;
		color: var(--muted);
		font-weight: 400;
		font-size: 11px;
		font-style: italic;
	}

	.reasoning-card[open] .reasoning-card-hint {
		display: none;
	}

	.reasoning-card-body {
		color: var(--secondary);
		line-height: 1.5;
		margin-top: 8px;
		white-space: pre-wrap;
		word-break: break-word;
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 12px;
	}
</style>
