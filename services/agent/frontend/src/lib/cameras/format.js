// Words and times for camera events. No framework, so tests can use it.

export const STATES = {
	recording: 'Recording',
	recorded: 'Analysing Clear',
	analysed: 'Clear analysed',
	empty: 'Nothing moving, video not kept',
	fluent_only: 'No Clear video',
	analysis_failed: 'Analysis failed'
};
export const stateWord = (state) => STATES[state] ?? state;

// "Is this a concern": the worker's verdict per event.
export const LEVELS = { concern: 'Concern', notable: 'Notable', none: 'No concern' };
/** concern, notable, none, or unknown when the verdict has no level. '' without a verdict. */
export const levelOf = (verdict) => (verdict ? verdict.level ?? 'unknown' : '');

export const KINDS = ['person', 'vehicle', 'animal', 'motion'];

export const FACE_RESULTS = {
	unknown_person: 'not an enrolled person',
	ambiguous_subject: 'faces disagree, no name given',
	single_weak_view: 'only one weak match, no name given',
	ambiguous_identity: 'two people equally likely',
	conflicting_views: 'faces match different people',
	not_detected: 'face lost on recheck',
	service_unavailable: 'face service unavailable'
};

export const SPECIES_BY = { detector: 'the detector', model: 'the chat model from one picture', 'detector+model': 'the detector and the chat model' };

/** How sure a join between two track pieces is, as a word. */
export const joinWord = (strength) => (strength >= 0.75 ? 'strong' : strength >= 0.6 ? 'fair' : 'weak');

// --- The home's clock -----------------------------------------------------
// An event id starts with the home's wall clock ("20261224-154259-front") and
// `started_at` is the same moment in UTC. Their difference is the home's
// offset at that moment, so every time of an event can be shown on the
// home's clock whatever the browser's time zone is.

const ID = /^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-(.+)$/;

/** "20261224-154259-backyard_left_cam" as a time of day on the home's clock. */
export const clockOf = (id) => `${id.slice(9, 11)}:${id.slice(11, 13)}:${id.slice(13, 15)}`;

/** The camera an event id names. */
export const cameraOf = (id) => ID.exec(id)?.[7] ?? '';

/**
 * Milliseconds the home's clock is ahead of UTC for this event, to the
 * quarter hour. Without a usable id it falls back to the browser's zone.
 * @param {{ id?: string, started_at?: string } | null | undefined} event
 */
export function homeOffset(event) {
	const match = ID.exec(event?.id ?? '');
	const started = Date.parse(event?.started_at ?? '');
	if (!match || Number.isNaN(started)) return -new Date().getTimezoneOffset() * 60000;
	const [year, month, day, hour, minute, second] = match.slice(1, 7).map(Number);
	const wall = Date.UTC(year, month - 1, day, hour, minute, second);
	return Math.round((wall - started) / 900000) * 900000;
}

const WHEN = new Intl.DateTimeFormat('en', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', second: '2-digit', timeZone: 'UTC' });

/**
 * A moment of an event on the home's clock: "Jan 12, 3:21:10 AM".
 * @param {string} iso  The moment, as the worker writes it.
 * @param {{ id?: string, started_at?: string }} event  The event it belongs to.
 */
export function when(iso, event) {
	const at = Date.parse(iso);
	return Number.isNaN(at) ? '' : WHEN.format(new Date(at + homeOffset(event)));
}

/** What opened an event, in words. */
export function opener(event) {
	const trigger = event.trigger;
	if (!trigger || trigger.source === 'fluent') return 'the Fluent detector';
	if (trigger.source === 'manual') return '“Record now”';
	const kinds = [...new Set(trigger.sensors.filter((s) => s.on <= event.pre_roll_ms && KINDS.includes(s.kind)).map((s) => s.kind))];
	return `the camera's ${kinds.filter((k) => k !== 'motion').join(' and ') || 'own'} sensor`;
}

/** A finished analysis with nothing moving, no face and no name. */
export const isEmpty = (e) => e.state === 'empty' || (e.state === 'analysed' && !e.tracks && !e.faces && !e.names?.length);
