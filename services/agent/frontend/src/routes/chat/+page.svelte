<script>
	import { onMount, onDestroy, tick } from 'svelte';
	import { quickPrompt, messages, isConnected, isProcessing, connectionState, currentSessionId, currentDeviceName, connect, sendMessage, disconnect, clearMessages, retryNow, startNewChat } from '$lib/stores/chat';
	import { Plus, Eraser, UserRound, CloudSun, Lightbulb, CalendarDays, ArrowUp, ChevronDown } from '$lib/icons';
	import ToolCallCard from '$lib/components/ToolCallCard.svelte';
	import { sttTranscribe, ttsSpeakStream, base64ToBlob } from '$lib/api';
	// Assistant content is untrusted (LLM output that echoes web pages, GitHub
	// issues, Signal messages). renderMarkdown sanitizes before {@html}.
	import { renderMarkdown } from '$lib/markdown';

	let inputText = $state('');
	let messagesContainer = $state(null);
	let composer;
	let pinned = $state(true);
	const suggestions = [
		{icon: Lightbulb, label: 'Check lights', text: 'Which lights are on right now?'},
		{icon: CloudSun, label: 'Weather', text: 'What’s the weather forecast for today?'},
		{icon: CalendarDays, label: 'My day', text: 'What’s on my calendar today?'}
	];

	function choose(text) {
		inputText = text;
		composer.focus();
	}

	onMount(() => {
		const initial = $quickPrompt;
		$quickPrompt = '';
		inputText = initial;
		connect(() => {
			if (initial && inputText === initial) handleSend();
		});
		try {
			autoSpeak = localStorage.getItem('chat.autoSpeak') === '1';
		} catch {}
	});

	onDestroy(() => {
		disconnect();
		stopPlayback();
		cancelRecording();
	});

	function handleSend() {
		if (!inputText.trim() || $isProcessing || recording || transcribing || !$isConnected) return;
		stopPlayback();
		if (!sendMessage(inputText)) return;
		inputText = '';
		scrollToBottom();
	}

	function handleKeyDown(e) {
		if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
			e.preventDefault();
			handleSend();
		}
	}

	async function scrollToBottom() {
		await tick();
		if (messagesContainer) {
			messagesContainer.scrollTop = messagesContainer.scrollHeight;
			pinned = true;
		}
	}

	// Auto-scroll on new messages
	$effect(() => {
		if ($messages.length > 0 && pinned) {
			scrollToBottom();
		}
	});

	function fmtMs(n) {
		if (n == null) return '';
		if (n < 1000) return `${Math.round(n)}ms`;
		return `${(n / 1000).toFixed(2)}s`;
	}

	function getErrorEvent(events) {
		if (!events) return null;
		return events.find((e) => e.type === 'error') || null;
	}

	function shortSessionId(sid) {
		if (!sid) return '—';
		return sid.slice(-8);
	}

	function handleNewChat() {
		stopPlayback();
		cancelRecording();
		inputText = '';
		micError = '';
		pinned = true;
		startNewChat();
	}

	const bannerLabels = {
		connecting: 'Connecting to agent…',
		reconnecting: 'Connection lost. Reconnecting…',
		disconnected: 'Disconnected from agent.',
	};

	// --- Push-to-talk (mic → STT → auto-send) ---
	let recording = $state(false);
	let transcribing = $state(false);
	let micError = $state('');
	let mediaRecorder = null;
	let voiceGeneration = 0;
	let requesting = $state(false);

	function cancelRecording() {
		voiceGeneration++;
		if (mediaRecorder) {
			mediaRecorder.onstop = null;
			mediaRecorder.ondataavailable = null;
			stopRecording();
		}
		audioStream?.getTracks().forEach(t => t.stop());
		audioStream = mediaRecorder = null;
		requesting = recording = transcribing = false;
	}
	let audioStream = null;
	let recordedChunks = [];
	let recordedMime = 'audio/webm';

	function pickMimeType() {
		const candidates = [
			'audio/webm;codecs=opus',
			'audio/webm',
			'audio/ogg;codecs=opus',
			'audio/mp4',
		];
		for (const t of candidates) {
			if (typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported?.(t)) {
				return t;
			}
		}
		return '';
	}

	async function startRecording() {
		if (!$isConnected || $isProcessing || transcribing || requesting) return;
		const generation = ++voiceGeneration;
		requesting = true;
		micError = '';
		recordedChunks = [];
		stopPlayback();
		try {
			const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
			if (generation !== voiceGeneration) {
				stream.getTracks().forEach(t => t.stop());
				return;
			}
			requesting = false;
			audioStream = stream;
		} catch (e) {
			if (generation !== voiceGeneration) return;
			requesting = false;
			micError = `Microphone access denied: ${e.message || e}`;
			return;
		}
		const mimeType = pickMimeType();
		try {
			mediaRecorder = mimeType
				? new MediaRecorder(audioStream, { mimeType })
				: new MediaRecorder(audioStream);
		} catch (e) {
			micError = `Recorder init failed: ${e.message || e}`;
			audioStream.getTracks().forEach((t) => t.stop());
			audioStream = null;
			return;
		}
		recordedMime = mediaRecorder.mimeType || mimeType || 'audio/webm';
		mediaRecorder.ondataavailable = (ev) => {
			if (ev.data && ev.data.size > 0) recordedChunks.push(ev.data);
		};
		mediaRecorder.onstop = () => onRecordingStopped(generation);
		mediaRecorder.start();
		recording = true;
	}

	function stopRecording() {
		if (!mediaRecorder || mediaRecorder.state === 'inactive') return;
		try {
			mediaRecorder.stop();
		} catch (e) {
			micError = `Stop failed: ${e.message || e}`;
		}
		recording = false;
	}

	async function onRecordingStopped(generation) {
		if (generation !== voiceGeneration) return;
		try {
			audioStream?.getTracks().forEach((t) => t.stop());
		} catch {}
		audioStream = null;
		mediaRecorder = null;

		if (recordedChunks.length === 0) {
			micError = 'No audio captured.';
			return;
		}

		const blob = new Blob(recordedChunks, { type: recordedMime });
		const ext = recordedMime.includes('mp4')
			? 'm4a'
			: recordedMime.includes('ogg')
				? 'ogg'
				: 'webm';
		const audioFile = new File([blob], `chat-mic.${ext}`, { type: recordedMime });

		transcribing = true;
		try {
			const result = await sttTranscribe(audioFile);
			if (generation !== voiceGeneration) return;
			const text = (result.text || '').trim();
			if (text) {
				stopPlayback();
				if (!sendMessage(text)) {
					inputText = [inputText, text].filter(Boolean).join(' ');
					micError = 'Voice message not sent. Check the connection and review your draft.';
				}
				scrollToBottom();
			} else {
				micError = 'No speech detected.';
			}
		} catch (e) {
			if (generation === voiceGeneration) micError = e.message || String(e);
		} finally {
			if (generation === voiceGeneration) transcribing = false;
		}
	}

	function toggleMic() {
		if (recording) stopRecording();
		else startRecording();
	}

	// --- Auto-speak (TTS on assistant done) ---
	//
	// Playback uses the streaming endpoint: the server emits sentence-shaped
	// NDJSON events, the client enqueues each `audio` chunk and advances on
	// the player's `'ended'` callback. Time-to-first-audio on a multi-sentence
	// reply is ~1s vs ~5s for the buffered path. `viseme` events are received
	// but not yet consumed — Phase C will wire a Live2D scheduler here.
	let autoSpeak = $state(false);
	let speaking = $state(false);
	let lastSpokenIndex = -1;
	let speakInitialized = false;

	// Single per-utterance playback session. Holds the stream-cancel hook,
	// the active <audio> element, the pending Blob-URL queue, and every URL
	// we've minted (so stopPlayback can revoke them all even if some are
	// still queued and unplayed).
	let playback = null;

	function persistAutoSpeak() {
		try {
			localStorage.setItem('chat.autoSpeak', autoSpeak ? '1' : '0');
		} catch {}
	}

	function toggleAutoSpeak() {
		autoSpeak = !autoSpeak;
		persistAutoSpeak();
		if (!autoSpeak) stopPlayback();
	}

	function stopPlayback() {
		if (playback) {
			playback.stopped = true;
			try { playback.cancel?.(); } catch {}
			if (playback.audio) {
				try { playback.audio.pause(); } catch {}
				playback.audio = null;
			}
			for (const url of playback.urls) {
				try { URL.revokeObjectURL(url); } catch {}
			}
			playback = null;
		}
		speaking = false;
	}

	async function speak(text) {
		if (!text || !text.trim()) return;
		stopPlayback();
		speaking = true;

		const session = {
			stopped: false,
			cancel: null,
			audio: null,
			queue: [],   // pending Blob-URLs to play next
			urls: [],    // every URL minted this session (for revoke-on-stop)
			streamDone: false,
		};
		playback = session;

		const checkFinished = () => {
			if (playback !== session) return;
			if (session.streamDone && !session.audio && session.queue.length === 0) {
				// Everything synthesized has played out — release the session.
				playback = null;
				speaking = false;
			}
		};

		const advance = () => {
			if (session.stopped || playback !== session) return;
			const next = session.queue.shift();
			if (!next) {
				session.audio = null;
				checkFinished();
				return;
			}
			const audio = new Audio(next);
			session.audio = audio;
			const onDone = () => {
				if (session.audio === audio) {
					try { URL.revokeObjectURL(next); } catch {}
					session.audio = null;
					advance();
				}
			};
			audio.onended = onDone;
			audio.onerror = onDone;
			audio.play().catch(onDone);
		};

		try {
			// No voice field — the agent applies the configured assistant
			// voice (runtime override → engine default) so the speaker toggle
			// follows whatever is set in /playgrounds/tts → Voices.
			const handle = ttsSpeakStream({ text }, (event) => {
				if (session.stopped || playback !== session) return;
				if (event.type === 'audio') {
					const blob = base64ToBlob(event.data, 'audio/wav');
					const url = URL.createObjectURL(blob);
					session.urls.push(url);
					session.queue.push(url);
					if (!session.audio) advance();
				} else if (event.type === 'error') {
					micError = `TTS stream error: ${event.detail}`;
					stopPlayback();
				}
				// `start` / `visemes` / `done` are no-ops here. visemes will
				// drive Live2D once that pipeline lands; `done` is detected
				// via the awaited promise below.
			});
			session.cancel = handle.cancel;
			await handle.done;
			if (playback === session) {
				session.streamDone = true;
				checkFinished();
			}
		} catch (e) {
			if (e?.name === 'AbortError') return;
			if (playback === session) {
				micError = `TTS failed: ${e.message || e}`;
				stopPlayback();
			}
		}
	}

	// Watch for newly completed assistant messages and speak them.
	// On first run (fresh mount, possibly with existing messages from a prior
	// visit to this page) we snapshot the current length so we never replay
	// turns that finished before the user navigated to /chat this time.
	$effect(() => {
		const msgs = $messages;
		if (!speakInitialized) {
			lastSpokenIndex = msgs.length - 1;
			speakInitialized = true;
			return;
		}
		if (lastSpokenIndex >= msgs.length) {
			lastSpokenIndex = msgs.length - 1;
		}
		if (!autoSpeak) {
			lastSpokenIndex = msgs.length - 1;
			return;
		}
		for (let i = lastSpokenIndex + 1; i < msgs.length; i++) {
			const m = msgs[i];
			if (m.role === 'assistant' && m.content && m.metric) {
				lastSpokenIndex = i;
				speak(m.content);
			} else if (m.role === 'user') {
				lastSpokenIndex = i;
			}
		}
	});
</script>

<div class="chat-page">
	<div class="chat-header">
		<div class="title"><h1 class="page-title">Chat</h1>
			<span class="connection-status" class:connected={$isConnected}>
				<span class="dot"></span>
				{$isConnected ? 'Connected' : 'Disconnected'}
			</span>
			</div>
		<div class="header-actions">
			<span class="session-badge" title={$currentSessionId ?? 'No session yet'}>
				{#if $currentDeviceName}
					<span class="device-label">{$currentDeviceName}</span>
					<span class="badge-sep">·</span>
				{/if}
				session · <span class="session-id">{shortSessionId($currentSessionId)}</span>
			</span>
			<button
				class="icon-btn"
				class:active={autoSpeak}
				onclick={toggleAutoSpeak}
				title={autoSpeak ? 'Auto-speak on (click to disable)' : 'Auto-speak off (click to enable)'}
				aria-pressed={autoSpeak} aria-label="Toggle auto-speak"
			>
				{#if autoSpeak}
					<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>
				{:else}
					<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>
				{/if}
				{#if speaking}<span class="speaking-dot"></span>{/if}
			</button>
			<button class="icon-btn" onclick={clearMessages} disabled={!$messages.length || $isProcessing}
				aria-label="Clear visible messages" title="Clear visible messages (same session)"><Eraser size={17}/></button>
			<button class="clear-btn" onclick={handleNewChat} title="Start a fresh session" aria-label="New chat"><Plus size={16}/><span>New chat</span></button>
		</div>
	</div>

	{#if $connectionState !== 'connected'}
		<div class="conn-banner" class:disconnected={$connectionState === 'disconnected'}>
			<span class="conn-banner-dot"></span>
			<span class="conn-banner-text">{bannerLabels[$connectionState] ?? 'Connecting…'}</span>
			<button class="conn-banner-btn" onclick={retryNow}>Retry now</button>
		</div>
	{/if}

	<div class="messages" bind:this={messagesContainer} role="log" aria-label="Conversation"
		onscroll={() => pinned = messagesContainer.scrollHeight - messagesContainer.clientHeight - messagesContainer.scrollTop < 60}>
		{#if $messages.length === 0}
			<div class="empty-state">
				<span class="orb" style="--size: 74px"></span>
				<h2>How can I help?</h2>
				<div class="suggestions">
					{#each suggestions as suggestion}
						<button disabled={!!inputText.trim()} onclick={() => choose(suggestion.text)}><suggestion.icon size={16} />{suggestion.label}</button>
					{/each}
				</div>
			</div>
		{/if}

		{#each $messages as msg, i}
			{#if msg.role === 'summary'}
				<details class="summary-card">
					<summary class="summary-card-header">
						<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
						<span class="summary-card-label">Conversation summarized</span>
						<span class="summary-card-hint">click to view</span>
					</summary>
					<div class="summary-card-body">
						{msg.content || '(summary unavailable)'}
					</div>
				</details>
			{:else}
				<div class="message" class:user={msg.role === 'user'} class:assistant={msg.role === 'assistant'}>
					<div class="message-avatar">
						{#if msg.role === 'user'}
							<span class="avatar user-avatar"><UserRound size={17}/></span>
						{:else}
							<span class="orb" style="--size: 32px"></span>
						{/if}
					</div>
					<div class="message-body">
						<strong class="speaker">{msg.role === 'user' ? 'You' : 'Selene'}</strong>
						{#if msg.role === 'assistant'}
							<!-- Show tool events -->
							{#each msg.events.filter(e => e.type === 'tool_call' || e.type === 'tool_result') as event}
								<ToolCallCard {event} />
							{/each}

							<!-- Show reasoning (dashboard-only chain-of-thought) -->
							{#each msg.events.filter(e => e.type === 'reasoning') as event, i (i)}
								<details class="reasoning-card">
									<summary class="reasoning-card-header">
										<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z"/></svg>
										<span class="reasoning-card-label">Reasoning</span>
										<span class="reasoning-card-hint">click to view</span>
									</summary>
									<div class="reasoning-card-body">{event.content || ''}</div>
								</details>
							{/each}

							<!-- Show thinking indicator -->
							{#if !msg.content && $isProcessing && !msg.events.some(e => e.type === 'done' || e.type === 'error')}
								<div class="thinking" role="status" aria-label="Thinking">
									<span class="thinking-dot"></span>
									<span class="thinking-dot"></span>
									<span class="thinking-dot"></span>
								</div>
							{/if}
						{/if}

						{#if msg.role === 'assistant' && getErrorEvent(msg.events)}
							<div class="error-card">
								<div class="error-card-header">
									<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
									<span>Turn failed</span>
								</div>
								<div class="error-card-body">{getErrorEvent(msg.events).error || msg.content || 'An error occurred.'}</div>
							</div>
						{:else if msg.content}
							<div class="message-content">
								{#if msg.role === 'assistant'}
									{@html renderMarkdown(msg.content)}
								{:else}
									{msg.content}
								{/if}
							</div>
						{/if}

						{#if msg.role === 'assistant' && msg.metric}
							<details class="timing"><summary>Turn details · {fmtMs(msg.metric.total_ms)}</summary>
							<div class="metric-badges" title="Turn timings">
								<span class="badge">LLM {fmtMs(msg.metric.llm_ms)}</span>
								<span class="badge">Tools {fmtMs(msg.metric.tool_ms_total)}</span>
								<span class="badge">Total {fmtMs(msg.metric.total_ms)}</span>
								<span class="badge">{msg.metric.iterations} iter</span>
							</div></details>
						{/if}
					</div>
				</div>
			{/if}
		{/each}
	</div>

	{#if !pinned && $messages.length}
		<button class="jump" onclick={scrollToBottom}><ChevronDown size={16}/>Latest message</button>
	{/if}
	{#if micError}
		<div class="mic-error">{micError}</div>
	{/if}

	<div class="input-bar">
		<textarea
			class="chat-input"
			aria-label="Message Selene"
			bind:this={composer}
			bind:value={inputText}
			onkeydown={handleKeyDown}
			placeholder={$isConnected
				? recording
					? 'Recording… click mic to stop'
					: transcribing
						? 'Transcribing…'
						: 'Message Selene…'
				: 'Draft a message…'}
			disabled={recording || transcribing}
			rows="1"
		></textarea>
		<button
			class="mic-btn"
			class:recording
			onclick={toggleMic}
			disabled={!recording && (!$isConnected || $isProcessing || requesting || transcribing)}
			title={recording ? 'Stop recording' : 'Record voice message'}
			aria-label={recording ? 'Stop recording' : 'Record voice message'}
		>
			{#if recording}
				<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>
			{:else if transcribing}
				<svg class="spin" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21 12a9 9 0 1 1-6.219-8.56"/></svg>
			{:else}
				<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/><line x1="8" y1="23" x2="16" y2="23"/></svg>
			{/if}
		</button>
		<button
			class="send-btn" aria-label="Send message" title="Send (Enter)"
			onclick={handleSend}
			disabled={!$isConnected || $isProcessing || !inputText.trim() || recording || transcribing}
		>
			<ArrowUp size={22}/>
		</button>
	</div>
</div>

<style>
	.chat-page {
		display: flex;
		flex-direction: column;
		height: 100%;
		position: relative;
		max-width: 1050px;
		margin: 0 auto;
	}

	.chat-header {
		display: flex;
		justify-content: space-between;
		align-items: center;
		padding-bottom: 16px;
		border-bottom: 1px solid var(--edge);
		margin-bottom: 0;
		flex-shrink: 0;
	}

	.page-title {
		font-size: 26px;
		font-weight: 600;
		color: var(--heading);
	}

	.header-actions {
		display: flex;
		align-items: center;
		gap: 8px;
	}

	.connection-status {
		display: flex;
		align-items: center;
		gap: 6px;
		font-size: 12px;
		color: var(--danger);
	}

	.connection-status.connected {
		color: var(--mint);
	}

	.connection-status .dot {
		width: 8px;
		height: 8px;
		border-radius: 50%;
		background: var(--danger);
	}

	.connection-status.connected .dot {
		background: var(--mint);
	}

	.session-badge {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		padding: 3px 8px;
		background: var(--surface);
		border: 1px solid var(--edge);
		border-radius: 10px;
		color: var(--muted);
		font-size: 11px;
	}

	.session-badge .session-id {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		color: var(--secondary);
	}

	.session-badge .device-label {
		color: var(--accent);
		font-weight: 500;
	}

	.session-badge .badge-sep {
		color: var(--muted);
	}

	.title, .clear-btn, .suggestions, .suggestions button, .jump { display: flex; align-items: center; gap: 9px; }
	.title { gap: 16px; }
	.clear-btn { border-radius: 11px; padding: 0 14px; height: 39px; background: var(--primary); color: white; font-size: 13px; font-weight: 600; }
	.clear-btn:hover { background: #7862e9; }
	.messages { flex: 1; min-height: 0; overflow-y: auto; padding: 14px max(5px, (100% - 800px) / 2); }
	.empty-state {
		display: flex; flex-direction: column; align-items: center; justify-content: center;
		min-height: 100%; gap: 24px; background: radial-gradient(ellipse closest-side, #7360db17, transparent);
	}
	.empty-state h2 { font-size: clamp(26px, 3vw, 38px); font-weight: 570; letter-spacing: -.04em; }
	.suggestions { justify-content: center; flex-wrap: wrap; }
	.suggestions button, .jump {
		padding: 11px 14px; color: var(--secondary); background: var(--panel);
		font-size: 13px; border: 1px solid var(--edge); border-radius: 14px;
	}
	.suggestions :global(svg) { color: var(--accent); }
	.suggestions button:disabled { opacity: .55; }
	.suggestions button:enabled:hover, .jump:hover { color: var(--heading); border-color: var(--accent); }
	.jump { position: absolute; bottom: 110px; left: 50%; transform: translateX(-50%); box-shadow: 0 4px 16px #0004; }
	.speaker { display: block; margin: 5px 0 8px; font-size: 14px; font-weight: 620; }
	.timing { font-size: 12px; color: var(--muted); margin-top: 10px; }
	.timing summary { cursor: pointer; width: fit-content; }

	.message {
		display: flex;
		gap: 12px;
		padding: 12px 0;
	}

	.avatar {
		width: 32px;
		height: 32px;
		border-radius: 8px;
		display: flex;
		align-items: center;
		justify-content: center;
		font-size: 14px;
		font-weight: 600;
		flex-shrink: 0;
	}

	.user-avatar {
		background: #374151;
		color: #d1d5db;
	}

	.message-body {
		flex: 1;
		min-width: 0;
	}

	.message-content {
		overflow-wrap: anywhere;
		font-size: 15px;
		line-height: 1.6;
		color: var(--text);
	}

	.message-content :global(:is(ul,ol)) { padding-left: 1.5em; margin: 8px 0; }
	.message-content :global(a) { color: var(--accent); text-decoration: underline; }
	.message-content :global(img) { max-width: 100%; height: auto; border-radius: 14px; }
	.message-content :global(table) { display: block; overflow-x: auto; }
	.message-content :global(:is(td,th)) { padding: 7px; border: 1px solid var(--edge); }
	.message.user .message-content {
		white-space: pre-wrap;
		color: var(--secondary);
	}

	.message-content :global(p) {
		margin-bottom: 8px;
	}

	.message-content :global(p:last-child) {
		margin-bottom: 0;
	}

	.message-content :global(code) {
		background: var(--surface);
		padding: 2px 6px;
		border-radius: 4px;
		font-size: 13px;
	}

	.message-content :global(pre) {
		background: var(--canvas);
		padding: 12px;
		border-radius: 8px;
		overflow-x: auto;
		margin: 8px 0;
	}

	.message-content :global(pre code) {
		background: none;
		padding: 0;
	}

	.metric-badges {
		display: flex;
		flex-wrap: wrap;
		gap: 6px;
		margin-top: 6px;
	}

	.metric-badges .badge {
		background: var(--surface);
		color: var(--muted);
		border: 1px solid var(--edge);
		padding: 2px 8px;
		border-radius: 10px;
		font-size: 11px;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}

	.thinking {
		display: flex;
		gap: 4px;
		padding: 8px 0;
	}

	.thinking-dot {
		width: 8px;
		height: 8px;
		background: var(--muted);
		border-radius: 50%;
		animation: pulse 1.4s ease-in-out infinite;
	}

	.thinking-dot:nth-child(2) { animation-delay: 0.2s; }
	.thinking-dot:nth-child(3) { animation-delay: 0.4s; }

	@keyframes pulse {
		0%, 80%, 100% { opacity: 0.3; transform: scale(0.8); }
		40% { opacity: 1; transform: scale(1); }
	}

	.input-bar {
		width: min(100%, 820px); margin: 10px auto 0; display: flex; align-items: flex-end;
		gap: 6px; background: var(--panel); border: 1px solid var(--strong-edge);
		border-radius: 20px; padding: 9px; flex-shrink: 0;
	}
	.input-bar:focus-within { border-color: var(--violet); box-shadow: 0 0 0 3px #997dff16; }
	.chat-input {
		flex: 1; background: transparent; border: none; color: var(--heading); font-size: 16px;
		padding: 10px 12px; resize: none; outline: none; line-height: 24px;
		field-sizing: content; max-height: min(30dvh, 200px);
	}
	.send-btn {
		width: 44px;
		height: 44px;
		background: linear-gradient(125deg, var(--primary), #7454cf);
		border: none;
		border-radius: 10px;
		color: white;
		cursor: pointer;
		display: flex;
		align-items: center;
		justify-content: center;
		transition: opacity 0.15s;
		flex-shrink: 0;
	}

	.send-btn:hover:not(:disabled) {
		opacity: 0.9;
	}

	.send-btn:disabled {
		opacity: 0.4;
		cursor: not-allowed;
	}

	.icon-btn {
		position: relative;
		display: inline-flex;
		align-items: center;
		justify-content: center;
		width: 39px;
		height: 39px;
		padding: 0;
		background: var(--panel);
		border: 1px solid var(--edge);
		border-radius: 10px;
		color: var(--muted);
		cursor: pointer;
		transition: background 0.15s, color 0.15s, border-color 0.15s;
	}

	.icon-btn:hover {
		background: var(--edge);
		color: var(--text);
	}

	.icon-btn.active {
		background: rgba(99, 102, 241, 0.15);
		border-color: var(--primary);
		color: var(--accent);
	}

	.speaking-dot {
		position: absolute;
		top: -2px;
		right: -2px;
		width: 8px;
		height: 8px;
		background: var(--mint);
		border-radius: 50%;
		box-shadow: 0 0 0 2px var(--panel);
		animation: pulse 1.4s ease-in-out infinite;
	}

	.mic-btn {
		width: 44px;
		height: 44px;
		background: var(--panel);
		border: 1px solid var(--edge);
		border-radius: 10px;
		color: var(--secondary);
		cursor: pointer;
		display: flex;
		align-items: center;
		justify-content: center;
		flex-shrink: 0;
		transition: background 0.15s, color 0.15s, border-color 0.15s;
	}

	.mic-btn:hover:not(:disabled) {
		background: var(--edge);
		color: var(--text);
	}

	.mic-btn.recording {
		background: #dc2626;
		border-color: #dc2626;
		color: white;
		animation: rec-pulse 1.2s ease-in-out infinite;
	}

	.mic-btn:disabled {
		opacity: 0.4;
		cursor: not-allowed;
	}

	.mic-btn .spin {
		animation: spin 1s linear infinite;
	}

	@keyframes spin {
		to { transform: rotate(360deg); }
	}

	@keyframes rec-pulse {
		0%, 100% { box-shadow: 0 0 0 0 rgba(220, 38, 38, 0.5); }
		50% { box-shadow: 0 0 0 6px rgba(220, 38, 38, 0); }
	}

	.mic-error {
		background: rgba(239, 68, 68, 0.1);
		color: var(--danger);
		padding: 8px 12px;
		border-radius: 8px;
		font-size: 12px;
		margin-bottom: 8px;
	}

	.conn-banner {
		display: flex;
		align-items: center;
		gap: 10px;
		background: rgba(234, 179, 8, 0.08);
		border: 1px solid rgba(234, 179, 8, 0.3);
		color: var(--amber);
		padding: 8px 12px;
		border-radius: 8px;
		font-size: 12px;
		margin-top: 12px;
		flex-shrink: 0;
	}

	.conn-banner.disconnected {
		background: rgba(239, 68, 68, 0.1);
		border-color: rgba(239, 68, 68, 0.3);
		color: var(--danger);
	}

	.conn-banner-dot {
		width: 8px;
		height: 8px;
		border-radius: 50%;
		background: currentColor;
		animation: pulse 1.4s ease-in-out infinite;
	}

	.conn-banner-text {
		flex: 1;
	}

	.conn-banner-btn {
		background: transparent;
		border: 1px solid currentColor;
		color: inherit;
		padding: 3px 10px;
		border-radius: 6px;
		font-size: 11px;
		cursor: pointer;
	}

	.conn-banner-btn:hover {
		background: rgba(255, 255, 255, 0.05);
	}

	.error-card {
		background: rgba(239, 68, 68, 0.08);
		border: 1px solid rgba(239, 68, 68, 0.3);
		border-radius: 8px;
		padding: 10px 12px;
		margin-top: 4px;
	}

	.error-card-header {
		display: flex;
		align-items: center;
		gap: 6px;
		color: var(--danger);
		font-size: 12px;
		font-weight: 600;
		margin-bottom: 4px;
	}

	.error-card-body {
		color: #fca5a5;
		font-size: 13px;
		line-height: 1.5;
		white-space: pre-wrap;
		word-break: break-word;
	}

	.summary-card {
		background: var(--surface);
		border: 1px solid var(--edge);
		border-left: 3px solid var(--accent);
		border-radius: 8px;
		padding: 8px 12px;
		margin: 6px 0;
		font-size: 13px;
	}

	.summary-card-header {
		display: flex;
		align-items: center;
		gap: 8px;
		cursor: pointer;
		color: var(--accent);
		font-weight: 600;
		list-style: none;
		user-select: none;
	}

	.summary-card-header::-webkit-details-marker {
		display: none;
	}

	.summary-card-label {
		letter-spacing: 0.04em;
		text-transform: uppercase;
		font-size: 11px;
	}

	.summary-card-hint {
		margin-left: auto;
		color: var(--muted);
		font-weight: 400;
		font-size: 11px;
		font-style: italic;
	}

	.summary-card[open] .summary-card-hint {
		display: none;
	}

	.summary-card-body {
		color: var(--secondary);
		font-style: italic;
		line-height: 1.5;
		margin-top: 8px;
		white-space: pre-wrap;
		word-break: break-word;
	}

	.reasoning-card {
		background: var(--surface);
		border: 1px solid var(--edge);
		border-left: 3px solid #c4b5fd;
		border-radius: 8px;
		padding: 8px 12px;
		margin: 6px 0;
		font-size: 13px;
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
	.icon-btn:disabled { opacity: .45; }
	.chat-header { flex-wrap: wrap; gap: 12px; }
	.session-badge { overflow-wrap: anywhere; max-width: 250px; }
	@media(max-width: 1060px) {
		.session-badge { order: 4; flex-basis: 100%; width: fit-content; }
		.header-actions { justify-content: flex-end; }
	}
	@media(max-width: 620px) {
		.title { gap: 10px; }
		.page-title { font-size: 21px; }
		.connection-status { font-size: 11px; }
		.chat-header { gap: 9px; padding-bottom: 10px; }
		.header-actions { display: contents; }
		.title { margin-right: auto; }
		.clear-btn { gap: 4px; font-size: 12px; padding: 0 10px; }
		.session-badge { background: none; border: 0; max-width: 100%; padding: 0; }
		.suggestions { gap: 7px; }
		.suggestions button { padding: 11px 9px; gap: 6px; font-size: 12px; }
		.input-bar { padding: 6px; border-radius: 17px; }
		.message { gap: 10px; }
	}
	@media(max-width: 369px) {
		.clear-btn { width: 39px; justify-content: center; }
		.clear-btn span { display: none; }
		.suggestions { max-width: 220px; }
		.suggestions button { flex: 1 0 100%; justify-content: center; }
	}
</style>
