/**
 * API client for HavenCore backend endpoints.
 * All paths are relative — Vite proxy (dev) or same-origin (prod) handles routing.
 */

async function fetchJSON<T>(path: string, init?: RequestInit): Promise<T> {
	const res = await fetch(path, init);
	if (!res.ok) {
		const detail = await res.text().catch(() => res.statusText);
		throw new Error(`${res.status}: ${detail}`);
	}
	return res.json();
}

// --- Status ---

export interface SystemStatus {
	agent: { name: string; healthy: boolean };
	mcp: {
		configured_servers: string[];
		connected_servers: string[];
		failed_servers: Record<string, string>;
		total_mcp_tools: number;
		tools_by_server: Record<string, number>;
	};
	database: { connected: boolean };
	llm: { healthy: boolean; models?: any; error?: string };
}

export function getStatus(signal?: AbortSignal): Promise<SystemStatus> {
	return fetchJSON('/api/status', { signal });
}

// --- Tools ---

export interface ToolInfo {
	name: string;
	description: string;
	parameters: any;
}

export interface ToolsResponse {
	tools_by_server: Record<string, ToolInfo[]>;
	total: number;
}

export function getTools(signal?: AbortSignal): Promise<ToolsResponse> {
	return fetchJSON('/api/tools', { signal });
}

// --- LLM provider toggle ---

export interface LLMProviderInfo {
	provider: string;
	model: string | null;
	valid: string[];
	since: string | null;
}

export function getLLMProvider(): Promise<LLMProviderInfo> {
	return fetchJSON('/api/system/llm-provider');
}

export function setLLMProvider(provider: string): Promise<LLMProviderInfo> {
	return fetchJSON('/api/system/llm-provider', {
		method: 'POST',
		headers: { 'content-type': 'application/json' },
		body: JSON.stringify({ provider }),
	});
}

// --- Conversations ---

export interface ConversationSummary {
	id: number;
	session_id: string;
	created_at: string;
	message_count: number;
	agent_name: string;
	metadata: Record<string, any>;
}

export interface ConversationDetail {
	id: number;
	messages: any[];
	created_at: string;
	metadata: Record<string, any>;
}

export function getConversationDeviceName(c: { metadata?: Record<string, any> }): string | null {
	const v = c.metadata?.device_name;
	return typeof v === 'string' && v.trim() ? v : null;
}

export function listConversations(limit = 20, offset = 0, signal?: AbortSignal): Promise<{ conversations: ConversationSummary[]; limit: number; offset: number }> {
	return fetchJSON(`/api/conversations?limit=${limit}&offset=${offset}`, { signal });
}

export function getConversation(
	sessionId: string,
	flushId?: number,
): Promise<{ conversation: ConversationDetail[] }> {
	const qs = flushId != null ? `?id=${flushId}` : '';
	return fetchJSON(`/api/conversations/${sessionId}${qs}`);
}

export interface ResumeResponse {
	session_id: string;
	resumed: boolean;
	message_count: number;
	messages: any[];
}

export function resumeConversation(sessionId: string): Promise<ResumeResponse> {
	return fetchJSON(`/api/conversations/${sessionId}/resume`, {
		method: 'POST',
	});
}

export function deleteConversation(sessionId: string, flushId: number): Promise<{ deleted: number }> {
	return fetchJSON(`/api/conversations/${sessionId}?id=${flushId}`, {
		method: 'DELETE',
	});
}

export function deleteAllConversations(): Promise<{ deleted: number }> {
	return fetchJSON('/api/conversations', {
		method: 'DELETE',
	});
}

// --- Chat ---

export interface ChatResponse {
	response: string;
	events: ChatEvent[];
}

export interface ChatEvent {
	type: 'thinking' | 'tool_call' | 'tool_result' | 'reasoning' | 'metric' | 'done' | 'error' | 'summary_reset' | 'session' | 'avatar_state';
	[key: string]: any;
}

export interface TurnMetric {
	llm_ms: number;
	tool_ms_total: number;
	total_ms: number;
	iterations: number;
	tool_calls: { name: string; ms: number }[];
	cache_read_tokens?: number;
	cache_creation_tokens?: number;
}

export function chatSync(message: string): Promise<ChatResponse> {
	return fetchJSON('/api/chat', {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify({ message }),
	});
}

// --- Home Assistant ---

export interface HAEntity {
	entity_id: string;
	state: string;
	friendly_name: string;
	domain: string;
	last_changed: string;
}

export interface HADomainSummary {
	domain: string;
	total: number;
	active: number;
}

export function getEntities(domain?: string): Promise<{ entities: HAEntity[]; count: number }> {
	const q = domain ? `?domain=${domain}` : '';
	return fetchJSON(`/api/ha/entities${q}`);
}

export function getEntitySummary(signal?: AbortSignal): Promise<{ domains: HADomainSummary[] }> {
	return fetchJSON('/api/ha/entities/summary', { signal });
}

export function getAutomations(): Promise<{ automations: any[]; count: number }> {
	return fetchJSON('/api/ha/automations');
}

export function getScenes(): Promise<{ scenes: any[]; count: number }> {
	return fetchJSON('/api/ha/scenes');
}

// --- TTS ---

export interface TtsVoice {
	id: string;
	label: string;
	kind?: 'user' | 'bundled';
	deletable?: boolean;
}

export interface TtsVoicesResponse {
	voices: TtsVoice[];
	formats: string[];
	default: string;
	default_override?: string | null;
	user_voices?: string[];
	bundled_voices?: string[];
}

export function getTtsVoices(): Promise<TtsVoicesResponse> {
	return fetchJSON('/api/tts/voices');
}

export async function ttsSpeak(body: {
	text: string;
	voice?: string;
	format?: string;
	speed?: number;
	/**
	 * Bypass the runtime-default voice override and use `voice` as given.
	 * Only the TTS playground sets this — every other caller should follow
	 * the assistant's currently-configured voice.
	 */
	force_voice?: boolean;
}): Promise<Blob> {
	const res = await fetch('/api/tts/speak', {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(body),
	});
	if (!res.ok) {
		const detail = await res.text().catch(() => res.statusText);
		throw new Error(`${res.status}: ${detail}`);
	}
	return res.blob();
}

export function getTtsHealth(): Promise<{ status: string }> {
	return fetchJSON('/api/tts/health');
}

// --- TTS streaming ---
//
// NDJSON event stream from `POST /api/tts/speak/stream`. Server emits one
// JSON object per line: a `start`, then alternating `audio` + `visemes`
// keyed by `seq`, then `done` (or `error`). Audio chunks are base64-encoded
// self-contained WAV files; clients decode + enqueue them into a sequential
// player and align visemes via `offset_ms`. The full event schema lives in
// `services/text-to-speech/app/streaming.py`.

export type TtsVisemeCue = { start: number; end: number; value: string };

export type TtsStreamEvent =
	| {
			type: 'start';
			stream_id: string;
			sample_rate: number;
			audio_format: string;
			audio_mime: string;
			total_sentences: number;
			voice: string | null;
	  }
	| { type: 'audio'; seq: number; offset_ms: number; duration_ms: number; data: string }
	| {
			type: 'visemes';
			seq: number;
			offset_ms: number;
			duration_ms: number;
			cues: TtsVisemeCue[];
	  }
	| { type: 'done'; total_ms: number; sentences: number }
	| { type: 'error'; seq: number; detail: string };

export interface TtsStreamHandle {
	/** Abort the stream. Safe to call after the stream finishes (no-op). */
	cancel: () => void;
	/** Resolves when the server side has closed the connection. */
	done: Promise<void>;
}

/**
 * Decode a base64 string to a Blob with the given MIME type.
 *
 * Built for the streaming path's `audio` event, where each chunk is a
 * self-contained WAV file delivered as base64. Kept generic so other
 * streaming surfaces (image generation, etc.) can reuse it.
 */
export function base64ToBlob(b64: string, mime: string): Blob {
	const bin = atob(b64);
	const bytes = new Uint8Array(bin.length);
	for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
	return new Blob([bytes], { type: mime });
}

/**
 * Start a streaming TTS synthesis. The returned handle lets the caller
 * cancel mid-stream (via `AbortController`) and await final completion.
 *
 * The `onEvent` callback fires synchronously per parsed NDJSON line as
 * chunks arrive — for a 3-sentence input the order is:
 *   start → audio(0) → visemes(0) → audio(1) → visemes(1) → audio(2) → visemes(2) → done.
 *
 * Malformed lines are dropped silently so a single bad line doesn't
 * abort the stream; a server-side fault produces an `error` event
 * followed by stream close, which the caller should treat as terminal.
 */
export function ttsSpeakStream(
	body: {
		text: string;
		voice?: string;
		format?: string;
		speed?: number;
		force_voice?: boolean;
	},
	onEvent: (event: TtsStreamEvent) => void,
): TtsStreamHandle {
	const ctrl = new AbortController();

	const done = (async () => {
		const res = await fetch('/api/tts/speak/stream', {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(body),
			signal: ctrl.signal,
		});
		if (!res.ok) {
			const detail = await res.text().catch(() => res.statusText);
			throw new Error(`${res.status}: ${detail}`);
		}
		if (!res.body) throw new Error('Streaming TTS returned an empty body');

		const reader = res.body.getReader();
		const decoder = new TextDecoder('utf-8');
		let buf = '';
		try {
			while (true) {
				const { value, done: streamDone } = await reader.read();
				if (streamDone) break;
				buf += decoder.decode(value, { stream: true });
				// Drain every complete line currently in the buffer. The tail
				// (after the last newline) is held until the next chunk.
				let nl: number;
				while ((nl = buf.indexOf('\n')) !== -1) {
					const line = buf.slice(0, nl).trim();
					buf = buf.slice(nl + 1);
					if (!line) continue;
					try {
						onEvent(JSON.parse(line) as TtsStreamEvent);
					} catch {
						// Malformed line — keep streaming rather than aborting.
					}
				}
			}
			// Flush a trailing line if the server didn't end with `\n`.
			const tail = buf.trim();
			if (tail) {
				try {
					onEvent(JSON.parse(tail) as TtsStreamEvent);
				} catch {
					// ignore
				}
			}
		} finally {
			try {
				reader.releaseLock();
			} catch {
				// ignore
			}
		}
	})();

	return { cancel: () => ctrl.abort(), done };
}

export async function setTtsDefaultVoice(voice: string | null): Promise<{ voice: string | null }> {
	const res = await fetch('/api/tts/voices/default', {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify({ voice }),
	});
	if (!res.ok) {
		const detail = await res.text().catch(() => res.statusText);
		throw new Error(`${res.status}: ${detail}`);
	}
	return res.json();
}

export async function uploadTtsVoice(name: string, file: File): Promise<{
	name: string;
	path: string;
	duration_sec: number;
	original_sample_rate: number;
	stored_sample_rate: number;
}> {
	const form = new FormData();
	form.append('name', name);
	form.append('file', file);
	const res = await fetch('/api/tts/voices/upload', { method: 'POST', body: form });
	if (!res.ok) {
		const detail = await res.text().catch(() => res.statusText);
		throw new Error(`${res.status}: ${detail}`);
	}
	return res.json();
}

export async function deleteTtsVoice(name: string): Promise<{ deleted: string }> {
	const res = await fetch(`/api/tts/voices/${encodeURIComponent(name)}`, { method: 'DELETE' });
	if (!res.ok) {
		const detail = await res.text().catch(() => res.statusText);
		throw new Error(`${res.status}: ${detail}`);
	}
	return res.json();
}

// --- STT ---

export async function sttTranscribe(
	file: File,
	opts?: { language?: string; response_format?: string },
): Promise<{ text: string }> {
	const form = new FormData();
	form.append('file', file);
	if (opts?.language) form.append('language', opts.language);
	form.append('response_format', opts?.response_format || 'json');
	const res = await fetch('/api/stt/transcribe', { method: 'POST', body: form });
	if (!res.ok) {
		const detail = await res.text().catch(() => res.statusText);
		throw new Error(`${res.status}: ${detail}`);
	}
	return res.json();
}

export function getSttHealth(): Promise<{ status: string }> {
	return fetchJSON('/api/stt/health');
}

// --- Vision ---

export async function visionAsk(
	file: File,
	prompt: string,
	opts?: { max_tokens?: number; temperature?: number },
): Promise<{
	response: string;
	latency_ms: number;
	usage?: any;
	model?: string;
	media_type?: string;
}> {
	const form = new FormData();
	form.append('file', file);
	form.append('prompt', prompt);
	if (opts?.max_tokens !== undefined) form.append('max_tokens', String(opts.max_tokens));
	if (opts?.temperature !== undefined) form.append('temperature', String(opts.temperature));
	const res = await fetch('/api/vision/ask', { method: 'POST', body: form });
	if (!res.ok) {
		const detail = await res.text().catch(() => res.statusText);
		throw new Error(`${res.status}: ${detail}`);
	}
	return res.json();
}

export function getVisionHealth(): Promise<{ status: string; models?: any }> {
	return fetchJSON('/api/vision/health');
}

// --- ComfyUI ---

export interface ComfyJobStatus {
	job_id: string;
	status: 'pending' | 'done' | 'error';
	elapsed_ms: number;
	images: { filename: string; url: string }[];
	error?: string;
}

export function comfyGenerate(body: {
	prompt: string;
	aspect_ratio?: string;
	seed?: number;
	steps?: number;
}): Promise<{ job_id: string; status: string }> {
	return fetchJSON('/api/comfy/generate', {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(body),
	});
}

export function comfyStatus(jobId: string): Promise<ComfyJobStatus> {
	return fetchJSON(`/api/comfy/status/${jobId}`);
}

export function comfyEnhance(prompt: string, aspect_ratio: string, signal: AbortSignal): Promise<{ prompt: string }> {
	return fetchJSON('/api/comfy/enhance', {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify({ prompt, aspect_ratio }),
		signal
	});
}

export interface ImageSize {
	ratio: string;
	width: number;
	height: number;
}

export function getComfyHealth(): Promise<{ status: string; aspect_ratios?: ImageSize[]; enhance?: boolean }> {
	return fetchJSON('/api/comfy/health');
}

// --- Metrics ---

export interface TurnRow {
	id: number;
	session_id: string | null;
	device_name: string | null;
	created_at: string;
	llm_ms: number;
	tool_ms_total: number;
	total_ms: number;
	iterations: number;
	tool_calls: { name: string; ms: number }[];
	cache_read_tokens?: number;
	cache_creation_tokens?: number;
}

export interface MetricsSummary {
	server_day?: string;
	turns: number;
	avg_llm_ms: number;
	avg_total_ms: number;
	p95_total_ms: number;
	turns_today: number;
	per_day: { day: string; turns: number }[];
	cache_read_total?: number;
	cache_create_total?: number;
	cache_hit_rate?: number | null;
}

export interface TopTool {
	name: string;
	count: number;
	avg_ms: number;
}

export function getMetricTurns(limit = 50): Promise<{ turns: TurnRow[]; limit: number }> {
	return fetchJSON(`/api/metrics/turns?limit=${limit}`);
}

export function getMetricSummary(days = 7, signal?: AbortSignal): Promise<MetricsSummary> {
	return fetchJSON(`/api/metrics/summary?days=${days}`, { signal });
}

export function getTopTools(days = 7, limit = 10): Promise<{ tools: TopTool[]; days: number }> {
	return fetchJSON(`/api/metrics/top-tools?days=${days}&limit=${limit}`);
}

// --- Face recognition ---

export type AccessLevel = 'unknown' | 'resident' | 'guest' | 'blocked';
export const ACCESS_LEVELS: AccessLevel[] = ['unknown', 'resident', 'guest', 'blocked'];

export interface FaceImage {
	id: string;
	path: string;
	is_primary: boolean;
	source: string;
	quality_score: number | null;
	created_at: string;
}

export interface Person {
	id: string;
	name: string;
	access_level: AccessLevel;
	notes: string | null;
	image_count: number;
	created_at: string;
	updated_at: string;
}

export interface PersonDetail extends Person {
	images: FaceImage[];
}

export interface FaceDetection {
	group_revision?: string;
	appearances?: number;
	revision?: number;
	thumb_jpeg?: string | null;
	id: string;
	event_id: string;
	camera: string;
	captured_at: string;
	person_id: string | null;
	person_name: string | null;
	confidence: number | null;
	quality_score: number | null;
	snapshot_path: string;
	// Optional for responses from pre-CAM-01b servers.
	outcome?: 'identified' | 'unknown' | 'no_face' | 'uncertain';
	quality_reason?: string;
	snapshot_available?: boolean;
	review_eligible?: boolean;
	review_state: 'auto' | 'confirmed' | 'rejected' | 'pending';
	embedding_contributed: boolean;
	// InsightFace genderage outputs — informational, not used in matching.
	age: number | null;
	sex: 'M' | 'F' | null;
}

export interface FaceCamera {
	sensor_entity: string;
	camera_entity: string;
	camera_exists: boolean;
	current_state: string;
}

// URL helpers — return the agent-proxy stream URLs so callers can drop
// them straight into <img src=...>.
export function faceImageUrl(faceImageId: string): string {
	return `/api/face/face_images/${faceImageId}/bytes`;
}

export function detectionSnapshotUrl(detectionId: string): string {
	return `/api/face/detections/${detectionId}/snapshot`;
}

export function listPeople(signal?: AbortSignal): Promise<Person[]> {
	return fetchJSON('/api/face/people', {signal});
}

export function getPerson(personId: string): Promise<PersonDetail> {
	return fetchJSON(`/api/face/people/${personId}`);
}

export function createPerson(body: {
	name: string;
	access_level?: AccessLevel;
	notes?: string;
}): Promise<Person> {
	return fetchJSON('/api/face/people', {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(body),
	});
}

export function updatePerson(
	personId: string,
	body: { access_level?: AccessLevel; notes?: string },
): Promise<Person> {
	return fetchJSON(`/api/face/people/${personId}`, {
		method: 'PATCH',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(body),
	});
}

export function deletePerson(
	personId: string,
): Promise<{ id: string; images_removed: number; qdrant_points_removed: number }> {
	return fetchJSON(`/api/face/people/${personId}`, { method: 'DELETE' });
}

export async function enrollImage(
	personId: string,
	file: File,
	opts?: { isPrimary?: boolean; source?: string },
): Promise<{ id: string; quality_score: number; faces_detected: number }> {
	const form = new FormData();
	form.append('file', file);
	form.append('is_primary', opts?.isPrimary ? 'true' : 'false');
	form.append('source', opts?.source ?? 'upload');
	const res = await fetch(`/api/face/people/${personId}/images`, {
		method: 'POST',
		body: form,
	});
	if (!res.ok) {
		const detail = await res.text().catch(() => res.statusText);
		throw new Error(`${res.status}: ${detail}`);
	}
	return res.json();
}

export function setPrimaryImage(personId: string, faceImageId: string): Promise<FaceImage> {
	return fetchJSON(`/api/face/people/${personId}/images/${faceImageId}/set-primary`, {
		method: 'POST',
	});
}

export function deleteFaceImage(
	personId: string,
	faceImageId: string,
): Promise<{ id: string; deleted: boolean }> {
	return fetchJSON(`/api/face/people/${personId}/images/${faceImageId}`, {
		method: 'DELETE',
	});
}

export interface DetectionsQuery {
	grouped?: boolean;
	camera?: string;
	person_id?: string;
	since_seconds_ago?: number;
	review_state?: 'auto' | 'confirmed' | 'rejected' | 'pending';
	unknowns_only?: boolean;
	visitors_only?: boolean;
	limit?: number;
	// History filters of newer face services. An older one ignores them.
	linked?: boolean;
	outcome?: 'identified' | 'unknown' | 'no_face' | 'uncertain';
	captured_after?: string;
	captured_before?: string;
	min_quality?: number;
	below_quality?: number;
	cursor?: string;
}

function detectionQuery(q: DetectionsQuery): string {
	const params = new URLSearchParams();
	if (q.camera) params.set('camera', q.camera);
	if (q.person_id) params.set('person_id', q.person_id);
	if (q.since_seconds_ago != null) params.set('since_seconds_ago', String(q.since_seconds_ago));
	if (q.review_state) params.set('review_state', q.review_state);
	if (q.grouped) params.set('grouped', 'true');
	if (q.unknowns_only) params.set('unknowns_only', 'true');
	if (q.visitors_only) params.set('visitors_only', 'true');
	if (q.limit != null) params.set('limit', String(q.limit));
	if (q.linked != null) params.set('linked', String(q.linked));
	if (q.outcome) params.set('outcome', q.outcome);
	if (q.captured_after) params.set('captured_after', q.captured_after);
	if (q.captured_before) params.set('captured_before', q.captured_before);
	if (q.min_quality != null) params.set('min_quality', String(q.min_quality));
	if (q.below_quality != null) params.set('below_quality', String(q.below_quality));
	if (q.cursor) params.set('cursor', q.cursor);
	const qs = params.toString();
	return qs ? `?${qs}` : '';
}

export function listDetections(q: DetectionsQuery = {}): Promise<FaceDetection[]> {
	return fetchJSON(`/api/face/detections${detectionQuery(q)}`);
}

export interface DetectionPage {
	rows: FaceDetection[];
	// Rows matching the filters. null from a face service without paging:
	// it also ignores the newer filters and sends no row versions.
	total: number | null;
	// Pass as `cursor` for the rows after this page. null on the last page.
	next: string | null;
}

export async function pageDetections(q: DetectionsQuery = {}, signal?: AbortSignal): Promise<DetectionPage> {
	const res = await fetch(`/api/face/detections${detectionQuery(q)}`, { signal });
	if (!res.ok) {
		const detail = await res.text().catch(() => res.statusText);
		throw new Error(`${res.status}: ${detail}`);
	}
	const count = res.headers.get('X-Total-Count');
	const total = count !== null && /^\d+$/.test(count) ? Number(count) : null;
	return { rows: await res.json(), total, next: total === null ? null : res.headers.get('X-Next-Cursor') };
}

export type ReviewAction = 'label' | 'correct' | 'dismiss' | 'add_reference' | 'undo';
type Identity = Pick<FaceDetection, 'person_id' | 'person_name' | 'review_state'>;

export interface ReviewPreview extends Identity {
	id: string;
	revision: number;
	embedding_contributed: boolean;
	actions: ReviewAction[];
	evidence_id: string | null;
	crop_jpeg: string | null;
	undo: (Identity & {request_id: string; action: Exclude<ReviewAction, 'undo'>}) | null;
}

export interface ReviewCommand {
	action: ReviewAction;
	request_id: string;
	expected_revision: number;
	evidence_id?: string;
	person_id?: string;
	name?: string;
	undo_request_id?: string;
}

export interface ReviewReceipt extends Identity {
	id: string;
	request_id: string;
	action: ReviewAction;
	revision: number;
	embedding_contributed: boolean;
	reference_id: string | null;
	removed: number;
	undo_request_id: string | null;
}

export function previewReview(id: string, signal: AbortSignal): Promise<ReviewPreview> {
	return fetchJSON(`/api/face/detections/${encodeURIComponent(id)}/review/v2`, {
		cache: 'no-store', redirect: 'error', signal
	});
}

export function submitReview(id: string, command: ReviewCommand): Promise<ReviewReceipt> {
	return fetchJSON(`/api/face/detections/${encodeURIComponent(id)}/review/v2`, {
		method: 'POST', redirect: 'error', signal: AbortSignal.timeout(25000),
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(command),
	});
}

export function listFaceCameras(): Promise<FaceCamera[]> {
	return fetchJSON('/api/face/cameras');
}

export interface FaceJob {
	job_id: string;
	type: 'rescan_unknowns' | 'rebuild_embeddings';
	status: 'running' | 'done' | 'cancelled' | 'error';
	phase: string;
	dry_run?: boolean;
	preview_id?: string | null;
	total?: number;
	cursor?: number;
	high_water?: number;
	error_counts?: Record<string, number>;
	started_at: number;
	finished_at: number | null;
	elapsed_ms: number;
	totals: Record<string, number>;
	errors: { detection_id?: string | null; face_image_id?: string | null; reason: string; detail?: string }[];
}

export function latestRescan(): Promise<{ job: FaceJob | null }> {
	return fetchJSON('/api/face/admin/rescan-unknowns', { cache: 'no-store' });
}

export function previewRescan(): Promise<{ job_id: string }> {
	return fetchJSON('/api/face/admin/rescan-unknowns/preview', { method: 'POST' });
}

export function changeRescan(jobId: string, action: 'apply' | 'cancel' | 'resume'): Promise<{ job_id: string }> {
	return fetchJSON(`/api/face/admin/jobs/${jobId}/${action}`, { method: 'POST' });
}

export function getFaceJob(jobId: string): Promise<FaceJob> {
	return fetchJSON(`/api/face/admin/jobs/${jobId}`, { cache: 'no-store' });
}

export type Appearance = Pick<FaceDetection, 'id' | 'camera' | 'captured_at' | 'review_state'> & {
	revision: number; evidence_id: string; crop_jpeg: string;
};

export function relatedFaces(event: FaceDetection, signal: AbortSignal): Promise<{token:string; items: Appearance[]}> {
	return fetchJSON(`/api/face/detections/${encodeURIComponent(event.id)}/related/v1?group_revision=${encodeURIComponent(event.group_revision!)}`,
		{cache: 'no-store', redirect: 'error', signal});
}

function reviewPost<T>(path: string, body: unknown): Promise<T> {
	return fetchJSON('/api/face/detections/' + path, {
		method: 'POST', redirect: 'error', signal: AbortSignal.timeout(25000),
		headers: {'Content-Type':'application/json'}, body: JSON.stringify(body)
	});
}

export function applyRelated(id: string, token: string, items: {id:string; command:ReviewCommand}[]): Promise<ReviewReceipt[]> {
	return reviewPost(encodeURIComponent(id) + '/related/v1', {token, items});
}

type Scope = {scope: 'rejected' | 'all_unknowns'; camera: string | null};
export function previewCleanup(scope: Scope): Promise<Scope & {
	events:number; ignored:number; no_face:number; snapshots:number; token?:string
}> {
	return reviewPost('cleanup/v1', scope);
}

export function deletePreview(scope: Scope, token: string): Promise<Scope & {rows_deleted:number; files_unlinked:number}> {
	return reviewPost('cleanup/v1/apply', {...scope, token});
}

// --- Face recognition: explicit selections ---

// Items per request. The agent and the face service enforce the same limits.
export const BULK_LIMITS = { events: 200, reviews: 25, images: 100, people: 100, matching: 5000 } as const;

export interface DetectionKey {
	id: string;
	revision: number;
	linked: boolean;
	open: boolean;
	outcome: NonNullable<FaceDetection['outcome']>;
	review_state: FaceDetection['review_state'];
}

export interface DetectionFacets {
	total: number;
	open: number;
	linked: number;
	unlinked: number;
	cameras: Record<string, number>;
	outcomes: Record<string, number>;
	review_states: Record<string, number>;
	people: Record<string, number>;
}

// Every detection the history filters match, as keys for a selection.
export function matchingDetections(q: DetectionsQuery = {}): Promise<{
	total: number; truncated: boolean; items: DetectionKey[]
}> {
	return fetchJSON(`/api/face/detections/matching/v1${detectionQuery(q)}`, { cache: 'no-store', redirect: 'error' });
}

export function detectionFacets(q: DetectionsQuery = {}, signal?: AbortSignal): Promise<DetectionFacets> {
	return fetchJSON(`/api/face/detections/facets/v1${detectionQuery(q)}`, { cache: 'no-store', redirect: 'error', signal });
}

// The relay waits up to 30 s for a delete or an access change and up to
// 120 s where every item reads a photo. Give up just after it does.
function bulkPost<T>(path: string, body: unknown, slow = false): Promise<T> {
	return fetchJSON('/api/face/' + path, {
		method: 'POST', redirect: 'error', signal: AbortSignal.timeout(slow ? 125000 : 35000),
		headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
	});
}

export type RemovalStatus = 'deleted' | 'missing' | 'changed' | 'linked' | 'unconfirmed';

// Only detections without a profile, unchanged since `revision`, are deleted.
export function deleteDetections(items: { id: string; revision: number }[]): Promise<{
	results: { id: string; status: RemovalStatus }[]; deleted: number; files_unlinked: number
}> {
	return bulkPost('detections/bulk/v1/delete', { items });
}

export function previewReviews(ids: string[]): Promise<{
	results: { id: string; status: number; preview?: ReviewPreview }[]
}> {
	return bulkPost('detections/bulk/v1/preview', { ids }, true);
}

// Label, dismiss or undo. Each command is one independent single review.
export function submitReviews(items: { id: string; command: ReviewCommand }[]): Promise<{
	results: { id: string; status: number; receipt?: ReviewReceipt }[]
}> {
	return bulkPost('detections/bulk/v1/review', { items }, true);
}

export type WithdrawalStatus = 'deleted' | 'missing' | 'protected' | 'failed' | 'unconfirmed';

export function deleteFaceImages(personId: string, ids: string[]): Promise<{
	results: { id: string; status: WithdrawalStatus }[]; deleted: number; removed: number
}> {
	return bulkPost(`people/${encodeURIComponent(personId)}/images/bulk/v1/delete`, { ids }, true);
}

export function setAccessLevels(ids: string[], access_level: AccessLevel): Promise<{
	results: { id: string; status: 'updated' | 'missing' | 'unconfirmed' }[]; updated: number
}> {
	return bulkPost('people/bulk/v1/access', { ids, access_level });
}

// --- Dashboard cameras and locations ---

export interface DashboardCamera {
	camera_entity: string;
	sensor_entity: string | null;
	name: string;
	status: 'available' | 'off' | 'disabled' | 'unavailable' | 'missing' | 'unverified';
	preview_enabled: boolean;
	preview_changed: boolean;
	source_revision: string;
	zone: string | null;
	zone_label: string | null;
}

interface CameraOverview {
	cameras: DashboardCamera[];
	zones: string[];
	registry_available: boolean;
	states_available: boolean;
	settings_available: boolean;
}

const cameraRequest: RequestInit = {
	cache: 'no-store', credentials: 'omit', redirect: 'error',
	headers: { 'X-HavenCore-Dashboard': 'cameras' },
};

export function cameraOverview(signal: AbortSignal): Promise<CameraOverview> {
	return fetchJSON('/api/cameras/overview', { ...cameraRequest, signal });
}

export function setCameraPreview(entity: string, enabled: boolean, revision: string, signal: AbortSignal) {
	return fetchJSON<{camera_entity: string; preview_enabled: boolean}>(
		`/api/cameras/${encodeURIComponent(entity)}/preview`, {
			...cameraRequest, signal, method: 'PUT',
			headers: { ...cameraRequest.headers, 'Content-Type': 'application/json' },
			body: JSON.stringify({ enabled, source_revision: enabled ? revision : undefined }),
		});
}

export async function cameraStill(entity: string, signal: AbortSignal) {
	const response = await fetch(`/api/cameras/${encodeURIComponent(entity)}/snapshot`, {
		...cameraRequest, signal,
	});
	if (!response.ok || response.headers.get('Content-Type') !== 'image/jpeg') throw new Error();
	return response.blob();
}

export function setCameraZone(
	cameraEntity: string,
	body: { zone: string; zone_label?: string | null; notes?: string | null },
): Promise<{ camera_entity: string; zone: string; zone_label: string | null; notes: string | null }> {
	return fetchJSON(`/api/cameras/${encodeURIComponent(cameraEntity)}/zone`, {
		method: 'PUT',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(body),
	});
}

export function clearCameraZone(
	cameraEntity: string,
): Promise<{ camera_entity: string; deleted: boolean }> {
	return fetchJSON(`/api/cameras/${encodeURIComponent(cameraEntity)}/zone`, {
		method: 'DELETE',
	});
}
