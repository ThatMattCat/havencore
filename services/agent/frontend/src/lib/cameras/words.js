// The open event in the owner's words: when, how long, what opened it, who
// decided the verdict and what it rests on. No framework, so tests can use it.
// Times are on the home's clock (see format.js), in 24 hours as the verdict's
// own sentences write them.
import { KINDS, LEVELS, homeOffset } from './format.js';

const two = (n) => String(n).padStart(2, '0');
const DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** A moment of an event as the home's wall clock, held in a Date's UTC fields. */
function wall(iso, event) {
	const at = Date.parse(iso ?? '');
	return Number.isNaN(at) ? null : new Date(at + homeOffset(event));
}

/** "16:33", or "16:33:41" with seconds: a moment of an event on the home's clock. */
export function homeClock(iso, event, seconds = false) {
	const at = wall(iso, event);
	return at ? `${two(at.getUTCHours())}:${two(at.getUTCMinutes())}${seconds ? `:${two(at.getUTCSeconds())}` : ''}` : '';
}

/** "17:42" from an event's id, which carries the home's wall clock. */
export const idClock = (id) => `${id.slice(9, 11)}:${id.slice(11, 13)}`;

/**
 * The times of a visit's steps: "15:47", and with the seconds ("15:50:05",
 * "15:50:49") where two steps began in the same minute, so that they can be
 * told apart.
 * @param {string[]} ids
 */
export function stepClocks(ids) {
	const count = new Map();
	for (const id of ids) count.set(idClock(id), (count.get(idClock(id)) ?? 0) + 1);
	return ids.map((id) => (count.get(idClock(id)) > 1 ? `${idClock(id)}:${id.slice(13, 15)}` : idClock(id)));
}

/**
 * When an event started: "Today 03:21:10", "Yesterday 16:29:41",
 * "Mon 11 Jan 16:29:41", with the year when it is not this one.
 * @param {{ id?: string, started_at?: string }} event
 * @param {number} [now]  The present, in milliseconds. For tests.
 */
export function dayTime(event, now = Date.now()) {
	const at = wall(event.started_at, event);
	if (!at) return '';
	const today = new Date(now + homeOffset(event));
	const days = Math.round((Date.UTC(today.getUTCFullYear(), today.getUTCMonth(), today.getUTCDate()) - Date.UTC(at.getUTCFullYear(), at.getUTCMonth(), at.getUTCDate())) / 86400000);
	const day = days === 0 ? 'Today' : days === 1 ? 'Yesterday'
		: `${DAYS[at.getUTCDay()]} ${at.getUTCDate()} ${MONTHS[at.getUTCMonth()]}${at.getUTCFullYear() === today.getUTCFullYear() ? '' : ` ${at.getUTCFullYear()}`}`;
	return `${day} ${two(at.getUTCHours())}:${two(at.getUTCMinutes())}:${two(at.getUTCSeconds())}`;
}

/** "44 s", "1 min 21 s", "2 min": how long something lasted. */
export function lasts(ms) {
	const seconds = Math.max(0, Math.round((ms ?? 0) / 1000));
	if (seconds < 60) return `${seconds} s`;
	return `${Math.floor(seconds / 60)} min${seconds % 60 ? ` ${two(seconds % 60)} s` : ''}`;
}

/** The time between two linked events: "69 s later", "4 min later". */
export const laterWords = (ms) => {
	const seconds = Math.max(0, Math.round((ms ?? 0) / 1000));
	return `${seconds < 120 ? `${seconds} s` : `${Math.round(seconds / 60)} min`} later`;
};

/** What opened an event: "the person sensor", "the vehicle and person sensors", "Record now". */
export function openedBy(event) {
	const trigger = event.trigger;
	if (!trigger || trigger.source === 'fluent') return 'the live detector';
	if (trigger.source === 'manual') return '“Record 15 s”';
	const kinds = [...new Set((trigger.sensors ?? []).filter((s) => s.on <= event.pre_roll_ms && KINDS.includes(s.kind)).map((s) => s.kind))].filter((k) => k !== 'motion');
	if (!kinds.length) return 'the motion sensor';
	return `the ${kinds.join(' and ')} sensor${kinds.length > 1 ? 's' : ''}`;
}

/** An event's state as a pill, when it is not simply analysed. */
export const STATE_PILLS = {
	recording: { tone: 'live', word: 'Recording' },
	recorded: { tone: 'busy', word: 'Analysing' },
	analysis_failed: { tone: 'bad', word: 'Analysis failed' },
	fluent_only: { tone: 'warn', word: 'No recording' }
};

/** The event's headline: its verdict's sentence, or what is going on with it. */
export function headlineOf(event) {
	const verdict = event.verdict;
	if (event.state === 'recording') return 'Recording now.';
	if (event.state === 'recorded') return 'Being analysed.';
	if (verdict?.reason) return verdict.reason;
	if (verdict) return `No verdict: ${verdict.error ?? 'not judged'}.`;
	if (event.state === 'analysis_failed') return 'The video could not be analysed.';
	if (event.state === 'fluent_only') return 'No recording was kept for this event.';
	if (event.state === 'empty') return 'Nothing moved in this event.';
	return 'Not judged yet.';
}

const RANK = { none: 0, notable: 1, concern: 2 };

/**
 * Who decided the verdict, and what the pictures did to it:
 * "Judged by the chat model at 03:25 · the pictures lowered it from Concern".
 */
export function decidedWords(event) {
	const verdict = event.verdict;
	if (!verdict) return '';
	// Where the owner said the level, `level` is theirs and `model` the verdict's own.
	const level = modelLevel(verdict);
	if (!level) return verdict.by || !verdict.owner ? 'The chat model gave no verdict' : 'Never judged';
	const who = verdict.by?.startsWith('rule') ? 'Decided by a rule' : 'Judged by the chat model';
	const at = homeClock(verdict.at, event);
	let pictures = '';
	if (verdict.stands === 'picture' && verdict.text?.level) {
		pictures = verdict.text.level === level ? ' · the pictures agree'
			: ` · the pictures ${RANK[level] < RANK[verdict.text.level] ? 'lowered' : 'raised'} it from ${LEVELS[verdict.text.level] ?? verdict.text.level}`;
	} else if (verdict.picture?.error) pictures = ' · pictures not used';
	return `${who}${at ? ` at ${at}` : ''}${pictures}`;
}

/** The level the verdict itself gave: the model's or a rule's, whatever the owner said since. */
export const modelLevel = (verdict) => (verdict?.owner ? verdict.model ?? null : verdict?.level ?? null);

/**
 * The owner's level beside the verdict's own, in two short sentences:
 * ["You said: No concern.", "The model said: Notable."]. Empty when the
 * owner did not say what the level should have been.
 */
export function ownerWords(verdict) {
	if (!verdict?.owner) return [];
	const own = modelLevel(verdict);
	const theirs = !own ? 'There was no verdict.'
		: `${verdict.by?.startsWith('rule') ? 'A rule said' : 'The model said'}: ${LEVELS[own] ?? own}${own === verdict.level ? ' too' : ''}.`;
	return [`You said: ${LEVELS[verdict.level] ?? verdict.level}.`, theirs];
}

/** A rule's name as words: "rule:resident" is "resident". */
export const ruleName = (by) => (by?.startsWith('rule:') ? by.slice(5).replaceAll('_', ' ') : '');

/**
 * The facts a verdict rests on, as rows of a table: `[label, text]`.
 * `subjects` are the event's main subjects with `title`, `who` and `where`
 * already in words (see subjects.js).
 */
export function whyRows(event, { subjects = [], zoneNames = [], zonesRevision = 0, clipClock = (ms) => `${ms}` } = {}) {
	const verdict = event.verdict;
	if (!verdict) return [];
	const rows = [];
	const picture = verdict.picture;
	if (verdict.owner) rows.push(['Your answer', `${ownerWords(verdict).join(' ')} Yours is the one this event shows.`]);
	if (verdict.stands === 'picture' && picture?.seen) {
		rows.push(['In the pictures', picture.seen]);
		const shown = subjects.find((s) => s.id === picture.subject);
		rows.push(['Pictures checked', `One wide picture and one close-up${shown ? ` of ${shown.title.toLowerCase() === shown.title ? `the ${shown.title}` : shown.title}` : ''}${Number.isFinite(picture.t) ? ` at ${clipClock(picture.t)}` : ''}, looked at by the chat model.`]);
		if (verdict.text?.level) rows.push(['From the facts alone', `${LEVELS[verdict.text.level] ?? verdict.text.level}. ${verdict.text.reason ?? ''}`.trim()]);
	} else if (picture?.error) {
		rows.push(['Pictures', `Not used: ${picture.error}. The verdict is from the facts alone.`]);
	}
	rows.push(['Decided by', verdict.by?.startsWith('rule')
		? `A fixed rule${ruleName(verdict.by) ? ` (${ruleName(verdict.by)})` : ''}, without asking the chat model.`
		: modelLevel(verdict) ? 'The chat model, from the facts below and the household notes.'
		: verdict.by || !verdict.owner ? `The chat model was asked and gave no verdict: ${verdict.error ?? 'no answer'}.` : 'Nobody yet: this event was never judged.']);
	const told = verdict.corrections?.length ?? 0;
	if (told) rows.push(['Your corrections', `The chat model was told about ${told === 1 ? 'one correction' : `${told} corrections`} you made on similar events.`]);
	const dark = verdict.facts?.dark;
	rows.push(['When', `${homeClock(event.started_at, event, true)}${dark === true ? ', dark' : dark === false ? ', daylight' : ''}`]);
	rows.push(['Zones', zoneNames.length ? `${zoneNames.join(', ')} (revision ${zonesRevision})` : 'None drawn on this camera when it was tagged']);
	for (const subject of subjects) rows.push([subject.title, [subject.who, `${subject.seconds} s in view`].filter(Boolean).join(', ') + `. ${subject.where}`]);
	return rows;
}
