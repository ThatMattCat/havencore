// The Events list: what a row says, which rows are quiet, how rows are
// grouped by day and folded into runs, and what the filter chips match.
// It works on the worker's list rows (GET /events/page). The worker filters
// and counts (haven_camera/index.py); `listed` here is the same arithmetic
// for a set of rows in hand. No framework, so tests can use it.
import { counts as chipCounts, passes, write } from '../ui/chips.js';
import { homeOffset, levelOf } from './format.js';

/** Rows asked for at a time. A page runs on to the end of its last day. */
export const PAGE = 50;
/** The most the worker gives in one page. */
export const PAGE_MAX = 500;

const PENDING = new Set(['recording', 'recorded']);
/** Still being recorded or analysed. */
export const isPending = (e) => PENDING.has(e.state);

/** How many people, vehicles and animals the event has. */
export function kindsOf(e) {
	const found = e.kinds ?? e.clear_labels ?? e.labels ?? {};
	return { person: found.person ?? 0, vehicle: found.vehicle ?? 0, animal: found.animal ?? 0 };
}

/**
 * The verdict a chip filters on: concern, notable, none, or unknown when a
 * finished event has no verdict. '' while it is recorded or analysed.
 */
export const levelFor = (e) => (isPending(e) ? '' : levelOf(e.verdict) || 'unknown');

/**
 * Who the event's person is, as far as a list row can tell: recognised,
 * unknown (a saved face that matched nobody), noface, or '' without a
 * person. A row says `carried` only when the worker sends `who`.
 */
export function whoOf(e) {
	if (typeof e.who === 'string') return e.who;
	if (e.names?.length) return 'recognised';
	if (!kindsOf(e).person || isPending(e)) return '';
	return e.faces > 0 ? 'unknown' : 'noface';
}

/**
 * Every kind of person in the event: the worker's `whos` (an event with a
 * recognised and an unknown person has both), else the one a row can tell.
 */
export const whosOf = (e) => (Array.isArray(e.whos) ? e.whos : [whoOf(e)].filter(Boolean));

/** Concern, notable, no verdict, or an unknown face. */
export function isWorth(e) {
	const level = levelFor(e);
	return level === 'concern' || level === 'notable' || level === 'unknown' || whosOf(e).includes('unknown');
}

// Every crossing of a line, of whatever kind, is on the property.
const ON_THE_PROPERTY = ['at_door', 'on_property', 'on_driveway', 'in_other', 'crossed_onto', 'crossed_off', 'went_in', 'came_out', 'came_into_view', 'went_out_of_view'];

/**
 * "No concern" with nothing moving, or only vehicles that stayed off the
 * property, and nothing the owner said about it. These shrink to one line
 * and fold into runs.
 */
export function isQuiet(e) {
	if (levelFor(e) !== 'none' || e.feedback || e.corrected) return false;
	const kinds = kindsOf(e);
	if (kinds.person || kinds.animal || e.names?.length) return false;
	return !(e.zones?.tags ?? []).some((tag) => ON_THE_PROPERTY.includes(tag));
}

/** The owner corrected something on this event: the level, who a person is, or what an animal is. */
export const isCorrected = (e) => !!e.corrected;

/**
 * Things that moved and are no person, vehicle or animal: what the owner
 * said is not an animal (the worker's label `object`). They are under no
 * kind and in no kind's count.
 */
export function othersOf(e) {
	const found = e.clear_labels ?? e.labels ?? {};
	return Object.entries(found).reduce((sum, [label, count]) => sum + (['person', 'vehicle', 'animal'].includes(label) ? 0 : Number(count) || 0), 0);
}

const LEVEL_SAID = { none: 'No concern', notable: 'Notable', concern: 'Concern' };

/**
 * A row's level when it is the owner's: what they said, and what the
 * verdict itself gave. Null where the level is the verdict's own.
 * @returns {{ level: string, model: string | null, words: string } | null}
 */
export function ownerLevel(e) {
	const verdict = e.verdict;
	if (!verdict?.owner || !verdict.level) return null;
	const by = verdict.by?.startsWith('rule') ? 'A rule' : 'The chat model';
	const theirs = !verdict.model ? 'There was no verdict.'
		: `${by} said ${LEVEL_SAID[verdict.model] ?? verdict.model}${verdict.model === verdict.level ? ' too' : ''}.`;
	return { level: verdict.level, model: verdict.model ?? null, words: `Your answer: ${LEVEL_SAID[verdict.level] ?? verdict.level}. ${theirs}` };
}

/**
 * What the owner said about an event, for the end of a row: "you said
 * right", "you said wrong", "you corrected who it was". '' without any.
 */
export function saidOf(e) {
	const what = e.corrected?.what ?? [];
	const answer = what.includes('should') ? '' : e.feedback ? (e.feedback.right === false ? 'you said wrong' : e.feedback.right ? 'you said right' : 'you said noted') : '';
	const fixed = [what.includes('identity') ? 'who it was' : '', what.includes('species') ? 'what it was' : ''].filter(Boolean).join(' and ');
	return [answer, fixed ? `you corrected ${fixed}` : ''].filter(Boolean).join(' · ');
}

/** Hours of the home's clock that count as night, when a row does not say. */
export const NIGHT_HOURS = { until: 6, from: 21 };
/** The hour of the home's clock at which the event began, from its id. */
export const hourOf = (id) => Number(id.slice(9, 11));
/** Dark when the worker says so; otherwise by the home's clock. */
export function isNight(e) {
	if (typeof e.night === 'boolean') return e.night;
	const hour = hourOf(e.id);
	return hour < NIGHT_HOURS.until || hour >= NIGHT_HOURS.from;
}

/** "03:21", on the home's clock. */
export const timeOf = (id) => `${id.slice(9, 11)}:${id.slice(11, 13)}`;

/** "44 s", "1 min 16 s". */
export function lengthWords(ms) {
	const seconds = Math.round((ms ?? 0) / 1000);
	return seconds < 60 ? `${seconds} s` : `${Math.floor(seconds / 60)} min${seconds % 60 ? ` ${seconds % 60} s` : ''}`;
}

const many = (n, one, more = one + 's') => `${n.toLocaleString('en')} ${n === 1 ? one : more}`;
export { many };

export const PLACE_WORDS = {
	at_door: 'at the door',
	on_property: 'on the property',
	on_driveway: 'on the driveway',
	crossed_onto: 'came onto the property',
	crossed_off: 'left the property',
	// A doorway line and a passage line (the worker's zones.CROSSED).
	went_in: 'went into the house',
	came_out: 'came out of the house',
	came_into_view: 'came into view from elsewhere on the property',
	went_out_of_view: 'went out of view to elsewhere on the property',
	on_street: 'on the street',
	in_other: 'in a marked area'
};
/** The most telling place of an event (the worker lists the tags in that order), or ''. */
export const placeOf = (e) => PLACE_WORDS[e.zones?.tags?.[0]] ?? '';

/** A quiet row's one line: "2 vehicles on the street", "nothing moved". */
export function quietWords(e) {
	const { vehicle } = kindsOf(e);
	if (!vehicle) return 'nothing moved';
	return `${many(vehicle, 'vehicle')} ${(e.zones?.tags ?? []).includes('on_street') ? 'on the street' : 'passing'}`;
}

/** The sentence of a full row: the verdict's, or what the event is doing. */
export function sentenceOf(e) {
	if (e.state === 'recording') return 'Recording now.';
	if (e.state === 'recorded') return 'Being analysed. This takes about a minute.';
	if (e.verdict?.reason) return e.verdict.reason;
	if (e.state === 'analysis_failed') return 'The analysis failed, so there is no verdict.';
	if (e.verdict) return 'The chat model gave no verdict.';
	return e.state === 'empty' ? 'Nothing moved.' : 'Not judged yet.';
}

// --- Days ---------------------------------------------------------------

const DAY = new Intl.DateTimeFormat('en', { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
const WEEKDAY = new Intl.DateTimeFormat('en', { weekday: 'long', timeZone: 'UTC' });
const utc = (day) => Date.UTC(+day.slice(0, 4), +day.slice(4, 6) - 1, +day.slice(6, 8));
const stamp = (ms) => new Date(ms).toISOString().slice(0, 10).replaceAll('-', '');

/** Today's date on the home's clock ("20270112"), from the newest event's offset. */
export const homeDay = (events, now = Date.now()) => stamp(now + homeOffset(events[0]));

/** A day's heading and date: { title: 'Yesterday', date: 'Mon 11 Jan' }. */
export function dayWords(day, today) {
	const at = utc(day);
	const back = Math.round((utc(today) - at) / 86400000);
	const parts = Object.fromEntries(DAY.formatToParts(at).map((part) => [part.type, part.value]));
	return {
		title: back === 0 ? 'Today' : back === 1 ? 'Yesterday' : WEEKDAY.format(at),
		date: `${parts.weekday} ${parts.day} ${parts.month}${day.slice(0, 4) === today.slice(0, 4) ? '' : ` ${parts.year}`}`
	};
}

/** Quiet events in a row that fold into one line. */
export const RUN_LENGTH = 3;

/**
 * The list as days, each with its rows and folded runs, newest first.
 * A run is three or more quiet events in a row within a day. `unfolded`
 * holds the keys of the runs that were opened.
 * @param {readonly any[]} shown  From listed(), newest first.
 * @param {{ fold?: boolean, unfolded?: ReadonlySet<string> }} [options]
 */
export function days(shown, { fold = true, unfolded = new Set() } = {}) {
	const out = [];
	for (const e of shown) {
		const day = e.id.slice(0, 8);
		let group = out.at(-1);
		if (group?.day !== day) out.push((group = { day, events: [], items: [], worth: 0 }));
		group.events.push(e);
		if (isWorth(e)) group.worth += 1;
	}
	for (const group of out) {
		let run = [];
		const flush = () => {
			if (fold && run.length >= RUN_LENGTH) {
				// Named by its oldest event, so that a new event does not close it.
				const key = run.at(-1).id;
				const moving = run.filter((e) => kindsOf(e).vehicle > 0).length;
				group.items.push({
					type: 'run', key, events: run, moving, still: run.length - moving,
					from: timeOf(run.at(-1).id), to: timeOf(run[0].id),
					unfolded: unfolded.has(key)
				});
			} else for (const event of run) group.items.push({ type: 'event', event, quiet: true });
			run = [];
		};
		for (const event of group.events) {
			if (isQuiet(event)) run.push(event);
			else {
				flush();
				group.items.push({ type: 'event', event, quiet: false });
			}
		}
		flush();
	}
	return out;
}

/** The folded run that hides this event, if one does. */
export const runHiding = (groups, id) =>
	groups.flatMap((group) => group.items).find((item) => item.type === 'run' && !item.unfolded && item.events.some((e) => e.id === id));

/** "2 with vehicles passing, 1 with nothing moving". */
export function runWords(run) {
	return [run.moving ? `${run.moving.toLocaleString('en')} with vehicles passing` : '', run.still ? `${run.still.toLocaleString('en')} with nothing moving` : '']
		.filter(Boolean).join(', ');
}

/**
 * Where the keyboard stops, top to bottom: every row in sight and every
 * folded run. An unfolded run is a stop, and so are its rows.
 */
export function stops(groups) {
	const out = [];
	for (const group of groups) {
		for (const item of group.items) {
			if (item.type === 'event') out.push({ type: 'event', id: item.event.id });
			else {
				out.push({ type: 'run', id: item.key });
				if (item.unfolded) for (const e of item.events) out.push({ type: 'event', id: e.id });
			}
		}
	}
	return out;
}

/**
 * A day's strip: one lane per camera, midnight to midnight, a tick per
 * event. `at` is the share of the day that has passed, 0 to 1.
 * @param {readonly any[]} events  One day's events.
 * @param {readonly { id: string, name: string }[]} cameras  The watched cameras, in order.
 */
export function strip(events, cameras) {
	const lanes = new Map(cameras.map((cam) => [cam.id, { id: cam.id, name: cam.name, ticks: [] }]));
	for (const e of events) {
		if (!lanes.has(e.camera)) lanes.set(e.camera, { id: e.camera, name: e.camera, ticks: [] });
		const level = levelFor(e);
		lanes.get(e.camera).ticks.push({
			id: e.id,
			at: (hourOf(e.id) * 3600 + Number(e.id.slice(11, 13)) * 60 + Number(e.id.slice(13, 15))) / 86400,
			tone: level === 'concern' || level === 'notable' ? level : kindsOf(e).person ? 'person' : ''
		});
	}
	return [...lanes.values()];
}

// --- Filters ------------------------------------------------------------

/** The chip groups. Their ids are the address parameters. */
export const GROUPS = [
	{ id: 'level', label: 'Verdict', options: [
		{ value: 'concern', label: 'Concern' }, { value: 'notable', label: 'Notable' },
		{ value: 'none', label: 'No concern' }, { value: 'unknown', label: 'No verdict' }
	] },
	{ id: 'has', label: 'Contains', options: [
		{ value: 'person', label: 'Person' }, { value: 'vehicle', label: 'Vehicle' }, { value: 'animal', label: 'Animal' }
	] },
	{ id: 'who', label: 'Who', menu: true, open: true, options: [
		{ value: 'recognised', label: 'Anyone recognised' }, { value: 'carried', label: 'Name carried over' },
		{ value: 'unknown', label: 'Unknown face' }, { value: 'noface', label: 'No usable face' }
	] },
	{ id: 'tag', label: 'Where', menu: true, options: [
		{ value: 'at_door', label: 'At the door' }, { value: 'on_property', label: 'On the property' },
		{ value: 'on_driveway', label: 'On the driveway' }, { value: 'crossed_onto', label: 'Came onto the property' },
		{ value: 'crossed_off', label: 'Left the property' },
		{ value: 'came_out', label: 'Came out of the house' }, { value: 'went_in', label: 'Went into the house' },
		{ value: 'came_into_view', label: 'Came into view from elsewhere' }, { value: 'went_out_of_view', label: 'Went out of view to elsewhere' },
		{ value: 'on_street', label: 'On the street' }
	] },
	{ id: 'cam', label: 'Camera', menu: true, open: true, options: [] }
];

const NAMED = 'is:';
/** The Who option for one person by name. */
export const personOption = (name) => NAMED + encodeURIComponent(name);
const personOf = (option) => {
	try {
		return decodeURIComponent(option.slice(NAMED.length));
	} catch {
		return '';
	}
};

/**
 * The groups with the options that grow: the people named in the listed
 * events and the cameras. "Name carried over" is offered once a row says so.
 * @param {readonly any[]} events @param {readonly { id: string, name: string }[]} cameras
 * @param {Record<string, readonly string[]>} [chosen]  Choices from the address stay listed.
 */
export function groupsFor(events, cameras, chosen = {}) {
	return groupsOf({
		people: [...new Set(events.flatMap((e) => [...(e.names ?? []), ...(e.carried ?? [])]))],
		cameras: events.map((e) => e.camera),
		carried: events.some((e) => whosOf(e).includes('carried'))
	}, cameras, chosen);
}

/**
 * The same from what the worker counted over every stored event: the people
 * named anywhere, the cameras that have events, and whether a name was
 * carried over.
 * @param {{ people?: readonly string[], cameras?: readonly string[], carried?: boolean }} known
 */
export function groupsOf(known, cameras, chosen = {}) {
	const names = [...new Set(known.people ?? [])].sort((a, b) => a.localeCompare(b));
	const carried = !!known.carried;
	const cams = new Map(cameras.map((cam) => [cam.id, cam.name]));
	for (const id of known.cameras ?? []) if (!cams.has(id)) cams.set(id, id);
	for (const id of chosen.cam ?? []) if (!cams.has(id)) cams.set(id, id);
	return GROUPS.map((group) => {
		if (group.id === 'cam') return { ...group, options: [...cams].map(([value, label]) => ({ value, label })) };
		if (group.id !== 'who') return group;
		const fixed = group.options.filter((option) => option.value !== 'carried' || carried || chosen.who?.includes('carried'));
		const people = [...new Set([...names.map(personOption), ...(chosen.who ?? []).filter((value) => value.startsWith(NAMED))])]
			.map((value) => ({ value, label: personOf(value), person: true }));
		return { ...group, options: [fixed[0], ...people, ...fixed.slice(1)] };
	});
}

/** Does this event fall under this option of this group? The chips' test. */
export function test(e, group, option) {
	switch (group) {
		case 'level': return levelFor(e) === option;
		case 'has': return kindsOf(e)[option] > 0;
		case 'who': return option.startsWith(NAMED) ? [...(e.names ?? []), ...(e.carried ?? [])].includes(personOf(option))
			: option === 'recognised' ? (e.names?.length ?? 0) > 0 || whosOf(e).includes(option) : whosOf(e).includes(option);
		case 'tag': return (e.zones?.tags ?? []).includes(option);
		case 'cam': return e.camera === option;
		default: return true;
	}
}

/** Every word of the search is in the names, the camera, the sentence, the kinds or the places. */
export function found(e, q, nameOf = (id) => id) {
	const words = q.toLowerCase().split(/\s+/).filter(Boolean);
	if (!words.length) return true;
	const kinds = kindsOf(e);
	const text = [
		nameOf(e.camera), e.camera, ...(e.names ?? []), e.verdict?.reason ?? '', sentenceOf(e),
		...Object.keys(kinds).filter((kind) => kinds[kind]),
		...(e.carried ?? []), ...(e.zones?.tags ?? []).map((tag) => PLACE_WORDS[tag] ?? ''),
		whosOf(e).includes('unknown') ? 'unknown' : '', isQuiet(e) ? quietWords(e) : ''
	].join(' ').toLowerCase();
	return words.every((word) => text.includes(word));
}

/**
 * The rows the list shows for these filters, and the count beside each
 * chip. "Or" within a group, "and" between groups; a count is what the
 * chip would show with the others as they are. The open event stays in the
 * list when the filters would hide it.
 * @param {readonly any[]} events  Newest first.
 * "Corrected by you" is a choice of its own, like "Worth a look": its count
 * is what it would show with every other filter as it is.
 * @param {{ chosen: Record<string, readonly string[]>, look: boolean, corrected?: boolean, q: string }} filters
 * @param {{ open?: string, groups?: readonly any[], nameOf?: (id: string) => string }} [options]
 */
export function listed(events, filters, { open = '', groups = GROUPS, nameOf } = {}) {
	const searched = filters.q ? events.filter((e) => found(e, filters.q, nameOf)) : events;
	const pool = filters.corrected ? searched.filter(isCorrected) : searched;
	const chipped = pool.filter((e) => passes(e, filters.chosen, test));
	const matching = filters.look ? chipped.filter(isWorth) : chipped;
	const ids = new Set(matching.map((e) => e.id));
	const wide = filters.corrected ? matching : searched.filter((e) => isCorrected(e) && passes(e, filters.chosen, test) && (!filters.look || isWorth(e)));
	return {
		matching,
		shown: open && !ids.has(open) ? events.filter((e) => ids.has(e.id) || e.id === open) : matching,
		worth: filters.look ? matching.length : matching.filter(isWorth).length,
		look: chipped.filter(isWorth).length,
		corrected: wide.length,
		counts: chipCounts(filters.look ? pool.filter(isWorth) : pool, groups, filters.chosen, test)
	};
}

/**
 * The filters as the worker reads them: the same names as the address, so
 * `events/page?` + this is the list the page shows. '' without any.
 * @param {{ chosen: Record<string, readonly string[]>, look: boolean, corrected?: boolean, q: string }} filters
 */
export function queryOf(filters) {
	const params = write(GROUPS, filters.chosen);
	if (filters.look) params.set('look', '1');
	if (filters.corrected) params.set('corrected', '1');
	if (filters.q.trim()) params.set('q', filters.q.trim());
	return params.toString();
}

/** The filters of a query made by queryOf, for something that answers like the worker. */
export function filtersOf(params) {
	const chosen = {};
	for (const group of GROUPS) {
		const values = (params.get(group.id) ?? '').split(',').filter(Boolean);
		if (values.length) chosen[group.id] = values;
	}
	return { chosen, look: params.get('look') === '1', corrected: ['1', 'true'].includes(params.get('corrected') ?? ''), q: params.get('q') ?? '' };
}

/**
 * What the worker's `events/counts` says, worked out for a set of rows.
 * @param {readonly any[]} events @param {{ chosen: Record<string, readonly string[]>, look: boolean, q: string }} filters
 */
export function countsOf(events, filters, nameOf) {
	const people = [...new Set(events.flatMap((e) => [...(e.names ?? []), ...(e.carried ?? [])]))].sort();
	const cameras = [...new Set(events.map((e) => e.camera))].sort();
	const groups = groupsOf({ people, cameras, carried: true }, [], filters.chosen);
	const tags = [...new Set(events.flatMap((e) => e.zones?.tags ?? []))];
	const found = listed(events, filters, {
		nameOf, groups: groups.map((group) => (group.id === 'tag' ? { ...group, options: tags.map((value) => ({ value })) } : group))
	});
	const byDay = new Map();
	for (const e of found.matching) {
		const day = byDay.get(e.id.slice(0, 8)) ?? { day: e.id.slice(0, 8), events: 0, worth: 0 };
		day.events += 1;
		if (isWorth(e)) day.worth += 1;
		byDay.set(day.day, day);
	}
	return {
		total: events.length, matched: found.matching.length, worth: found.worth, look: found.look, corrected: found.corrected,
		bytes: found.matching.reduce((sum, e) => sum + (e.bytes ?? 0), 0),
		groups: found.counts, days: [...byDay.values()], people, cameras
	};
}

/** Is any filter set? Folding is a way of showing, not a filter. */
export const filtered = (filters) => filters.look || !!filters.corrected || !!filters.q || Object.values(filters.chosen).some((values) => values.length > 0);
