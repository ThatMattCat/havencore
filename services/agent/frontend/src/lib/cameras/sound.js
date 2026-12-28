// The sound test (Cameras → Audio Test) without a browser: what a camera
// hears in words, the tally per sound, the lines of a capture, the filters
// as the address and as the worker's query, and the list after a poll.
// `capture` is a capture.json of the camera worker, `state` its answer to
// GET /sound, `counts` the counts of GET /sound/captures.
import { sizeWords } from './bulk.js';
import { lengthWords, many } from './list.js';
import { clockOfIso, elapsed } from './live.js';

export const PAGE = 20; // captures read at a time
export const PAGE_MAX = 300; // the most the worker gives in one answer
export const NOTE_MAX = 500; // the worker's limit for a note
/** A jump lands this long before a detection, whose time is the middle of its window. */
export const LEAD_S = 2;

const SOUNDS = {
	knock: 'Knock', bark: 'Bark', impact: 'Impact', alarm: 'Alarm', horn: 'Horn', shout: 'Shout', scream: 'Scream', bang: 'Bang', skid: 'Skid', cry: 'Crying',
	glass_break: 'Breaking glass', loud_change: 'Loud change'
};
/** A class of the worker in words: "glass_break" is "Breaking glass". */
export function soundWord(name) {
	const text = String(name ?? '').replaceAll('_', ' ').trim();
	return SOUNDS[name] ?? (text ? text.charAt(0).toUpperCase() + text.slice(1) : 'Unknown');
}

/** The owner's marks, in the order the page lists them. */
export const MARKS = { unmarked: 'Unmarked', right: 'Right', wrong: 'Wrong' };
/** right, wrong or unmarked. */
export const markOf = (capture) => (capture?.mark === 'right' || capture?.mark === 'wrong' ? capture.mark : 'unmarked');

/** A score of 0 to 1 as "83%". Nothing for no score. */
export const percent = (score) => (typeof score === 'number' && Number.isFinite(score) ? `${Math.round(score * 100)}%` : '');

/** "−38.2 dBFS", "6.0 dB": one decimal and a real minus sign. Nothing for no value. */
export function decibels(value, unit = 'dB') {
	if (typeof value !== 'number' || !Number.isFinite(value)) return '';
	const digits = Math.abs(value).toFixed(1);
	return `${value < 0 && digits !== '0.0' ? '−' : ''}${digits} ${unit}`;
}

/** A camera's level now against its floor: "Level −38.2 dBFS, 2.8 dB over its floor of −41.0 dBFS". */
export function levelWords(level, floor) {
	if (!decibels(level)) return '';
	if (!decibels(floor)) return `Level ${decibels(level, 'dBFS')}, floor not measured yet`;
	const over = Math.round((level - floor) * 10) / 10;
	return `Level ${decibels(level, 'dBFS')}, ${decibels(Math.abs(over))} ${over < 0 ? 'under' : 'over'} its floor of ${decibels(floor, 'dBFS')}`;
}

// --- What each camera hears ---------------------------------------------

/**
 * One camera of GET /sound: its state as a pill, one sentence about it,
 * and its problems when it had any.
 * @returns {{ tone: '' | 'ok' | 'warn', text: string, about: string, problem: string }}
 */
export function listenerOf(row) {
	const until = clockOfIso(row?.paused_until).split(', ')[1] ?? '';
	const errors = row?.errors ?? 0;
	const last = row?.last_error;
	const problem = errors > 0
		? `${many(errors, 'problem')} since the worker started.${last?.error ? ` The last${clockOfIso(last.at) ? `, ${clockOfIso(last.at)}` : ''}: ${last.error}.` : ''}`
		: '';
	switch (row?.state) {
		case 'listening':
			return { tone: 'ok', text: 'Listening', about: levelWords(row.level_dbfs, row.floor_dbfs) || 'No level measured yet', problem };
		case 'no_audio':
			return { tone: 'warn', text: 'No sound track', about: 'This camera\'s stream carries no sound, so nothing is heard here.', problem };
		case 'paused':
			return {
				tone: 'warn', text: until ? `Paused until ${until}` : 'Paused', problem,
				about: `Sound stepped aside after this camera's stream failed with it on. It returns when the stream is next opened${until ? ` after ${until}` : ''}.`
			};
		case 'waiting':
			return { tone: '', text: 'Waiting for the stream', about: 'The stream has not sent any sound yet.', problem };
		case 'off':
			return { tone: '', text: 'Off', about: '', problem };
		default:
			return { tone: '', text: 'Unknown', about: '', problem };
	}
}

/** "12 captures stored, about 40 MB. The newest 300 are kept." */
export function usageWords(found) {
	const count = found?.count ?? 0;
	const kept = found?.keep ? ` The newest ${found.keep.toLocaleString('en')} are kept.` : '';
	return count ? `${many(count, 'capture')} stored, ${sizeWords(found.bytes ?? 0)}.${kept}` : `No captures stored.${kept}`;
}

/** When a sound is captured, from the worker's settings. */
export function rulesWords(settings) {
	if (!settings) return '';
	// A setting is a round number: "6 dB", not "6.0 dB".
	const round = (value) => decibels(value).replace('.0 ', ' ');
	const loud = round(settings.loud_db);
	return `A sound is captured at a score of ${percent(settings.min_score)} or more that rises ${round(settings.rise_db)} over the floor.`
		+ (loud ? ` A loud change needs ${loud} and no score.` : '')
		+ (settings.gap_s ? ` At most one clip per camera in ${lengthWords(settings.gap_s * 1000)}.` : '');
}

// --- The tally ----------------------------------------------------------

/**
 * How many captures each sound has and how they were marked. `share` is the
 * part marked right of those marked at all, nothing while none is marked.
 * @param {object | null} counts  `counts` of GET /sound/captures.
 * @param {string[]} [order]  The worker's classes, in its order.
 */
export function tallyOf(counts, order = []) {
	const classes = counts?.classes ?? {};
	const line = (id, name, found = {}) => {
		const right = found.right ?? 0, wrong = found.wrong ?? 0, unmarked = found.unmarked ?? 0;
		return { id, name, total: found.total ?? right + wrong + unmarked, right, wrong, unmarked, share: right + wrong ? percent(right / (right + wrong)) : '' };
	};
	return {
		rows: [...new Set([...order, ...Object.keys(classes)])].map((id) => line(id, soundWord(id), classes[id])),
		all: line('', 'All captures', counts?.marks)
	};
}

/**
 * The counts after one capture's mark changed to `to`, or after the capture
 * was deleted (`to` is ''). A capture counts once under each of its sounds.
 */
export function moved(counts, capture, to) {
	const from = markOf(capture);
	if (!counts || from === to) return counts;
	const shift = (found) => {
		const next = { right: 0, wrong: 0, unmarked: 0, ...found };
		next[from] = Math.max(0, next[from] - 1);
		if (to) next[to] += 1;
		return { ...next, total: next.right + next.wrong + next.unmarked };
	};
	const classes = { ...counts.classes };
	for (const name of capture.classes ?? []) classes[name] = shift(classes[name]);
	const cameras = { ...counts.cameras };
	if (!to && cameras[capture.camera] > 0 && !(cameras[capture.camera] -= 1)) delete cameras[capture.camera];
	return { ...counts, marks: shift(counts.marks), classes, cameras };
}

// --- The filters --------------------------------------------------------

const NAMES = ['camera', 'class', 'mark'];
const PLAIN = /^[a-z0-9_]{1,48}$/;

/** The filters of an address: `?camera=porch&class=bark&mark=unmarked`. Anything else is no filter. */
export function filtersOf(params) {
	const read = (name) => (PLAIN.test(params.get(name) ?? '') ? params.get(name) : '');
	return { camera: read('camera'), class: read('class'), mark: read('mark') in MARKS ? read('mark') : '' };
}

/** The filters as the address has them and as the worker reads them, with a page's size and start. */
export function queryOf(filters, { limit = 0, before = '' } = {}) {
	const params = new URLSearchParams();
	for (const name of NAMES) if (filters?.[name]) params.set(name, filters[name]);
	if (limit) params.set('limit', String(limit));
	if (before) params.set('before', before);
	return params.toString();
}

// --- The list after a poll ----------------------------------------------

/**
 * The rows in hand and the worker's newest page for the same filters, as one
 * list, newest first. A row that did not change keeps its object, so only
 * what changed is drawn again. A row the answer would have held and does not
 * is gone, except one in `keep`: a capture marked here no longer passes a
 * filter on the mark and stays where it is all the same. Rows older than the
 * answer reaches are left alone, and then the cursor in hand (`next`) stands.
 * @param {object[]} held
 * @param {{ captures?: object[], next?: string | null }} page
 * @param {{ keep?: Set<string>, next?: string | null }} [more]
 * @returns {{ rows: object[], next: string | null }}
 */
export function merged(held, page, { keep = new Set(), next = null } = {}) {
	const fresh = new Map((page.captures ?? []).map((row) => [row.id, row]));
	const last = page.captures?.at(-1)?.id ?? '';
	const reached = (id) => page.next == null || (last !== '' && id >= last);
	const rows = [];
	let older = false;
	for (const row of held) {
		const now = fresh.get(row.id);
		fresh.delete(row.id);
		if (now) rows.push(JSON.stringify(now) === JSON.stringify(row) ? row : now);
		else if (keep.has(row.id)) rows.push(row);
		else if (!reached(row.id)) {
			rows.push(row);
			older = true;
		}
	}
	rows.push(...fresh.values());
	rows.sort((a, b) => (a.id < b.id ? 1 : a.id > b.id ? -1 : 0));
	return { rows, next: older ? next : page.next ?? null };
}

// --- One capture --------------------------------------------------------

/** When it was heard, on the home's clock: "Jan 12, 03:15:02". The digits are the worker's own. */
export function whenOf(capture) {
	const day = clockOfIso(capture?.at);
	const seconds = /T\d\d:\d\d:(\d\d)/.exec(capture?.at ?? '')?.[1];
	return day && seconds ? `${day}:${seconds}` : day;
}

// A loud change is a level and no guess: its score is only its rise, so no percent is shown.
const hitWords = (name, score) => (name === 'loud_change' || !percent(score) ? soundWord(name) : `${soundWord(name)} ${percent(score)}`);

/** The sounds that made the capture, each with its best score: "Bark 83%". */
export function heardOf(capture) {
	const best = new Map();
	for (const found of capture?.detections ?? []) if (!(best.get(found.class) >= found.score)) best.set(found.class, found.score);
	return (capture?.classes ?? []).map((name) => ({ name, text: hitWords(name, best.get(name)) }));
}

const INTERFERENCE = { wind: 'wind', rain: 'rain', echo: 'echo', clipping: 'clipping' };

/** "Level −31.2 dBFS, rise 14.3 dB over its floor of −45.5 dBFS", with what is known. */
function riseWords(found) {
	const level = decibels(found.level_dbfs, 'dBFS'), rise = decibels(found.rise_db), floor = decibels(found.floor_dbfs, 'dBFS');
	return [level && `Level ${level}`, rise && `rise ${rise}${floor ? ` over its floor of ${floor}` : ''}`].filter(Boolean).join(', ');
}

/**
 * A capture's detections as the page lists them: where in the clip, where a
 * jump lands, what was heard, how loud, what interfered and the model's
 * five best guesses.
 * @returns {{ key: number, at: string, seek: number, heard: string, level: string, interference: string, guesses: string[] }[]}
 */
export function detectionsOf(capture) {
	return (capture?.detections ?? []).map((found, key) => ({
		key,
		at: elapsed(found.offset_ms ?? 0),
		seek: Math.max(0, (found.offset_ms ?? 0) / 1000 - LEAD_S),
		heard: hitWords(found.class, found.score),
		level: riseWords(found),
		interference: found.interference ? INTERFERENCE[found.interference] ?? String(found.interference) : '',
		guesses: (found.top ?? []).slice(0, 5).map((guess) => `${guess.name} ${percent(guess.score)}`.trim())
	}));
}

/** "20 s clip", and why it ended early when it did. */
export function clipWords(capture) {
	const clip = capture?.clip ?? {};
	return `${lengthWords(clip.duration_ms)} clip${clip.cut ? `, cut short: ${clip.cut}` : ''}`;
}

/** "the 03:15:02 Front porch capture of Jan 12", for a question and a toast. */
export function nameOf(capture) {
	const [day, time] = whenOf(capture).split(', ');
	return `the ${time ?? ''} ${capture?.camera_name || capture?.camera || ''} capture${day ? ` of ${day}` : ''}`.replace(/\s+/g, ' ');
}

/** What deleting every capture removes, for the question before it. */
export function clearFacts(counts, usage) {
	const marks = counts?.marks ?? {};
	const n = (value) => (value ?? 0).toLocaleString('en');
	return [
		{ label: 'Clips and pictures', value: sizeWords(usage?.bytes ?? 0) },
		{ label: 'Marked right', value: n(marks.right), warn: marks.right > 0 },
		{ label: 'Marked wrong', value: n(marks.wrong), warn: marks.wrong > 0 },
		{ label: 'Unmarked', value: n(marks.unmarked) }
	];
}
