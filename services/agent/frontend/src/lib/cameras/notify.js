// Words and small sums for camera notifications. No DOM, no requests: the
// settings section and the mark on an event both read from here, so a
// decision is said the same way in both places.

export const LEVELS = ['concern', 'notable'];
export const LEVEL_WORDS = { concern: 'Concern', notable: 'Notable', none: 'No concern' };
export const CHANNELS = ['phone', 'speaker'];
export const CHANNEL_WORDS = { phone: 'phone', speaker: 'speaker' };

// Why an event did not notify, as the end of "Not notified: …".
export const REASONS = {
	no_verdict: 'it has no verdict',
	channel_off: 'the channel is turned off',
	camera_off: 'this camera is turned off for notifications',
	below_level: 'its level is not one that notifies',
	owner_lowered: 'you corrected it to a level that does not notify',
	visit_told: 'this visit was already told',
	quiet_hours: 'quiet hours',
	no_device: 'nobody is set to be told',
	rate_limit: 'the hourly limit was reached',
	missed: 'it was judged while the notifier was off-line',
	late: 'its verdict came too late to be news'
};
// How far a decision got before it stopped. The reason that got furthest is the one worth saying.
const REACH = ['channel_off', 'camera_off', 'below_level', 'no_verdict', 'owner_lowered', 'visit_told', 'quiet_hours', 'no_device', 'rate_limit', 'late', 'missed'];

const list = (words) => (words.length < 2 ? words.join('') : `${words.slice(0, -1).join(', ')} and ${words.at(-1)}`);

/** Every half hour of a day, for a quiet-hours choice. A stored time that is none of them is added. */
export function clockChoices(...stored) {
	const found = [];
	for (let minute = 0; minute < 1440; minute += 30) found.push(`${String(Math.floor(minute / 60)).padStart(2, '0')}:${String(minute % 60).padStart(2, '0')}`);
	return [...new Set([...found, ...stored.filter(Boolean)])].sort();
}

/** "22:00 to 07:00", "all day", or "none". */
export function quietWords(quiet) {
	if (!quiet?.on) return 'none';
	return quiet.start === quiet.end ? 'all day' : `${quiet.start} to ${quiet.end}`;
}

/** One sentence on what a channel does, for the line under its heading. */
export function channelWords(channel) {
	if (!channel.enabled) return 'Off.';
	if (!channel.levels.length) return 'On, with no level chosen: nothing is sent.';
	const told = list(LEVELS.filter((level) => channel.levels.includes(level)).map((level) => LEVEL_WORDS[level].toLowerCase()));
	return `Tells ${told}. At most ${channel.max_per_hour} an hour.`;
}

/**
 * What one stored decision says about a channel.
 * @returns {{ sent: boolean, text: string }}
 */
export function channelMark(name, found, mode) {
	const word = CHANNEL_WORDS[name];
	if (!found.send) return { sent: false, text: REASONS[found.reason] ?? found.reason };
	const parts = [word];
	if (found.reason === 'escalation') parts.push(`again, because it rose from ${(LEVEL_WORDS[found.previous_level] ?? '').toLowerCase() || 'a lower level'}`);
	if (found.more) parts.push(`with ${found.more} more event${found.more === 1 ? '' : 's'} since the one before`);
	let text = parts.join(' ');
	if (found.note === 'no_device') text += name === 'phone' ? ' (no phone has Camera notifications turned on yet)' : ' (no speaker is chosen yet)';
	if (mode === 'live' && Array.isArray(found.delivery)) {
		const failed = found.delivery.filter((row) => row.played === false || row.sent === false);
		if (failed.length) text += ` (${failed.map((row) => `${row.target}: ${row.error ?? 'failed'}`).join('; ')})`;
	}
	return { sent: true, text };
}

/**
 * The one line for an event: "Would have notified: phone" or "Not notified: quiet hours".
 * `channels` is `{ phone, speaker }` of one decision, `mode` its mode.
 * @returns {{ sent: boolean, text: string } | null}
 */
export function markOf(channels, mode) {
	const found = CHANNELS.filter((name) => channels?.[name]).map((name) => [name, channels[name]]);
	if (!found.length) return null;
	const sent = found.filter(([, row]) => row.send).map(([name, row]) => channelMark(name, row, mode).text);
	if (sent.length) {
		const lead = mode === 'live' ? 'Notified' : mode === 'test' ? 'Test sent' : 'Would have notified';
		return { sent: true, text: `${lead}: ${list(sent)}` };
	}
	const reason = found.map(([, row]) => row.reason).sort((a, b) => REACH.indexOf(b) - REACH.indexOf(a))[0];
	return { sent: false, text: `Not notified: ${REASONS[reason] ?? reason}` };
}

/**
 * The stored per-day counts as one row per day: what went out on each
 * channel and what was held back, with the reasons that a setting decides.
 * @param {{ day: string, channel: string, send: boolean, reason: string, n: number }[]} days
 */
export function dayRows(days) {
	const found = new Map();
	for (const row of days ?? []) {
		const day = found.get(row.day) ?? { day: row.day, phone: 0, speaker: 0, held: {}, quiet: 0 };
		found.set(row.day, day);
		if (row.reason === 'test') continue;
		if (row.send) day[row.channel] += row.n;
		else if (['below_level', 'channel_off', 'camera_off'].includes(row.reason)) {
			if (row.channel === 'phone') day.quiet += row.n;
		} else day.held[row.reason] = (day.held[row.reason] ?? 0) + row.n;
	}
	return [...found.values()].sort((a, b) => (a.day < b.day ? 1 : -1));
}

/** "2 quiet hours, 1 already told", or "" when nothing was held back. */
export function heldWords(held) {
	const short = {
		no_verdict: 'no verdict', owner_lowered: 'corrected lower', visit_told: 'visit already told', quiet_hours: 'quiet hours',
		no_device: 'nobody to tell', rate_limit: 'hourly limit', missed: 'missed while off-line', late: 'verdict too late'
	};
	return Object.entries(held ?? {}).filter(([, n]) => n > 0).map(([reason, n]) => `${n} ${short[reason] ?? reason}`).join(', ');
}

/** A day as "Sat 26 Dec", from "2026-12-26". No time zone is involved. */
export function dayWords(day) {
	const [year, month, date] = String(day).split('-').map(Number);
	if (!year || !month || !date) return String(day);
	return new Date(Date.UTC(year, month - 1, date)).toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' });
}

/** A decision's moment on the home's clock: "26 Dec 14:05". */
export function whenWords(iso, zone) {
	const at = new Date(iso);
	if (Number.isNaN(at.getTime())) return '';
	try {
		const parts = Object.fromEntries(new Intl.DateTimeFormat('en-GB', { timeZone: zone || 'UTC', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', hourCycle: 'h23' }).formatToParts(at).map((part) => [part.type, part.value]));
		return `${parts.day} ${parts.month} ${parts.hour}:${parts.minute}`;
	} catch {
		return '';
	}
}

/** What a replay found, as short sentences without any event's words. */
export function replayWords(replay) {
	if (!replay) return [];
	const lines = [`${replay.events} stored event${replay.events === 1 ? '' : 's'} of the last ${replay.days} day${replay.days === 1 ? '' : 's'}, in ${replay.visits} visit${replay.visits === 1 ? '' : 's'}.`];
	for (const name of CHANNELS) {
		const found = replay.channels?.[name];
		if (!found) continue;
		const held = heldWords(Object.fromEntries(Object.entries(found.not_sent ?? {}).filter(([reason]) => !['below_level', 'channel_off', 'camera_off'].includes(reason))));
		const off = found.not_sent?.channel_off ? ' The channel is off.' : '';
		lines.push(`${name === 'phone' ? 'Phone' : 'Speaker'}: ${found.would_send} would have been sent, for ${found.visits_told} visit${found.visits_told === 1 ? '' : 's'}.${held ? ` Held back: ${held}.` : ''}${off}`);
	}
	return lines;
}

/** Whether two settings objects say the same, whatever the order of their keys. */
export function same(a, b) {
	const flat = (value) => JSON.stringify(value, (_, inner) => (inner && typeof inner === 'object' && !Array.isArray(inner)
		? Object.fromEntries(Object.entries(inner).sort(([x], [y]) => (x < y ? -1 : 1))) : inner));
	return flat(a) === flat(b);
}
