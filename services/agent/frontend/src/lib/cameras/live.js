// What Live and Settings say about a watched camera and about storage,
// without a browser: the state in one pill, the sensors, the shape of the
// grid, how full the share is. `cam` is a camera of the worker's /health.
import { KINDS } from './format.js';
import { shapeWords } from './player.js';

/** A duration as m:ss. */
export function elapsed(ms) {
	const seconds = Math.max(0, Math.floor(ms / 1000));
	return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}

/**
 * A camera's state in one pill: not answering, recording (with how long,
 * when the event's start is known) or watching.
 * @param {object} cam
 * @param {{ since?: number | null, now?: number, answering?: boolean }} [more]
 *   `since`: when the open event started. `answering`: false when the worker itself is silent.
 * @returns {{ tone: 'ok' | 'live' | 'bad', text: string }}
 */
export function cameraState(cam, { since = null, now = Date.now(), answering = true } = {}) {
	if (!answering || !cam?.healthy) return { tone: 'bad', text: 'Not answering' };
	if (!cam.event) return { tone: 'ok', text: 'Watching' };
	// A start in the future or hours back is a clock that disagrees, not a duration.
	const lasted = since == null ? -1 : now - since;
	return { tone: 'live', text: lasted >= 0 && lasted < 3600000 ? `Recording · ${elapsed(lasted)}` : 'Recording' };
}

/**
 * The camera's own sensors, in the order person, vehicle, animal, motion.
 * @returns {{ kind: string, entity: string, on: boolean, away: boolean, text: string }[]}
 */
export function sensorsOf(cam) {
	return KINDS.filter((kind) => cam?.sensors?.[kind]).map((kind) => {
		const { entity, state } = cam.sensors[kind];
		const on = state === 'on', away = !on && state !== 'off';
		return { kind, entity, on, away, text: on ? `${kind} on` : away ? `${kind} unavailable` : kind };
	});
}

/** "person, vehicle, animal and motion sensors", or "no sensors". */
export function sensorWords(cam) {
	const kinds = KINDS.filter((kind) => cam?.sensors?.[kind]);
	if (!kinds.length) return 'no sensors';
	return `${kinds.length > 1 ? `${kinds.slice(0, -1).join(', ')} and ${kinds.at(-1)}` : kinds[0]} ${kinds.length > 1 ? 'sensors' : 'sensor'}`;
}

/** "1 of 2 line and area rules on", or nothing for a camera without rules. */
export function ruleWords(cam) {
	const rules = cam?.rules ?? [];
	if (!rules.length) return '';
	const on = rules.filter((rule) => rule.state === 'on').length;
	return `${on} of ${rules.length} line and area ${rules.length === 1 ? 'rule' : 'rules'} on`;
}

/**
 * Why the live detector, not the camera's sensors, opens this camera's
 * events. Nothing while the sensors do.
 * @param {object} cam @param {object | null} [ha]  The worker's `home_assistant`.
 */
export function detectorWords(cam, ha = null) {
	if (cam?.trigger !== 'fluent') return '';
	if (ha && !ha.connected) {
		const minutes = Math.max(1, Math.round((ha.fallback_after_s ?? 300) / 60));
		return `The live detector opens events here, because Home Assistant has been unreachable for over ${minutes} ${minutes === 1 ? 'minute' : 'minutes'}.`;
	}
	return 'The live detector opens events here, because this camera has no person, vehicle or animal sensor.';
}

/** Width over height of a camera's picture, from the stream sizes it reports. */
export function pictureRatio(cam) {
	const [w, h] = cam?.sub?.size ?? cam?.main?.size ?? [];
	return w > 0 && h > 0 ? w / h : 16 / 9;
}

/** "Panoramic 32:9" for a very wide picture, otherwise the plain shape. */
export function shapeOf(cam) {
	const ratio = pictureRatio(cam);
	return ratio >= 2.2 ? `Panoramic ${shapeWords(ratio)}` : Math.abs(ratio - 16 / 9) < 0.03 ? '16:9' : Math.abs(ratio - 4 / 3) < 0.03 ? '4:3' : shapeWords(ratio);
}

/**
 * Which cameras take a whole row of Live's two columns: a very wide picture
 * (32:9), and the last of an odd run of the others, which would otherwise
 * sit beside nothing.
 * @param {object[]} cams @returns {Set<string>}
 */
export function wholeRows(cams) {
	const whole = new Set();
	let run = [];
	const close = () => {
		if (run.length % 2) whole.add(run.at(-1));
		run = [];
	};
	for (const cam of cams) {
		if (pictureRatio(cam) >= 3) {
			close();
			whole.add(cam.id);
		} else run.push(cam.id);
	}
	close();
	return whole;
}

/** How old a picture is, once that is worth saying: "12 s", "3 min". */
export function ageWords(ms) {
	const seconds = Math.round(ms / 1000);
	return seconds < 90 ? `${seconds} s` : `${Math.round(seconds / 60)} min`;
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
/**
 * A moment the worker wrote with the home's own offset, on the home's
 * clock: "Dec 25, 07:46". The digits are the string's, so the browser's
 * time zone does not matter.
 */
export function clockOfIso(iso) {
	const found = /^\d{4}-(\d\d)-(\d\d)T(\d\d):(\d\d)/.exec(iso ?? '');
	return found && MONTHS[found[1] - 1] ? `${MONTHS[found[1] - 1]} ${Number(found[2])}, ${found[3]}:${found[4]}` : '';
}

const number = (value) => Number(value ?? 0).toLocaleString('en', { maximumFractionDigits: 1 });
const events = (count) => `${Number(count ?? 0).toLocaleString('en')} ${count === 1 ? 'event' : 'events'}`;
/** "61 GB of 1,800 GB", or "61 GB" where there is no limit. */
export const fill = (used, max) => `${number(used)} GB${max ? ` of ${number(max)} GB` : ''}`;

/**
 * Storage in the page's words, from the worker's `archive`.
 * @returns {{ pill: { tone: string, text: string } | null, share: { text: string, used: number, max: number } | null,
 *   local: { text: string, used: number, max: number }, moving: string, away: string }}
 */
export function storageOf(archive) {
	const local = { used: archive?.local_gb ?? 0, max: archive?.local_max_gb ?? 0 };
	if (!archive?.enabled) {
		return { pill: null, share: null, moving: '', away: '', local: { ...local, text: `${fill(local.used, local.max)} · the oldest events are deleted first when it fills` } };
	}
	const waiting = archive.waiting ?? 0;
	const there = archive.available;
	return {
		pill: there ? { tone: 'ok', text: 'Share connected' } : { tone: 'warn', text: 'Share unavailable' },
		share: {
			used: archive.share_gb ?? 0, max: archive.share_max_gb ?? 0,
			text: `${events(archive.share_events)} · ${fill(archive.share_gb, archive.share_max_gb)} · the oldest are deleted first when it fills`
		},
		local: {
			...local,
			text: `${events(waiting)} waiting · ${fill(local.used, local.max)}. ${there ? (waiting ? 'They move to the share one at a time.' : 'Used while the share is away.') : 'They move to the share when it returns.'}`
		},
		moving: there && archive.archiving ? 'An event is being moved to the share now.' : '',
		away: there ? '' : archive.mounted ? 'The share is mounted but cannot be used.' : 'The share is not mounted.'
	};
}
