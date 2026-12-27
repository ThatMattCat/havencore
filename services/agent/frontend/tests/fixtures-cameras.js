// Invented camera worker data, shaped like the answers of /api/camera-events.
// Two cameras ("Front porch", "Back yard"), two residents and nobody real:
// no names, faces, frames, entity ids or addresses of any household.
//
// The home's clock is eight hours behind UTC here, so a browser in any zone
// must still show the times of the event ids.
const HOME_BEHIND_H = 8;

import { readFileSync } from 'node:fs';

// What a shape can be, and the sentence a verdict is told about each kind:
// the worker's own (`verdict.wording()`), which its test pins to this file.
export const wording = JSON.parse(readFileSync(new URL('../../../camera/tests/wording.json', import.meta.url), 'utf8'));
const vocabulary = {kinds: ['property', 'street', 'driveway', 'door', 'other', 'ignore'], line_kinds: ['boundary', 'doorway', 'passage'], words: wording};

/** "20270112-032110-porch" plus some milliseconds, as the worker's UTC text. */
export function at(id, plus = 0) {
	const [day, clock] = id.split('-');
	const utc = Date.UTC(+day.slice(0, 4), +day.slice(4, 6) - 1, +day.slice(6, 8),
		+clock.slice(0, 2) + HOME_BEHIND_H, +clock.slice(2, 4), +clock.slice(4, 6));
	return new Date(utc + plus).toISOString().replace('Z', '+00:00');
}

const mix = (a, b, k) => a.map((v, i) => Math.round((v + (b[i] - v) * k) * 10000) / 10000);

/** One analysed track: a box moving from `from` to `to`, sampled twice a second. */
function track(id, label, start, end, from, to, extra = {}) {
	const points = [];
	for (let t = start; t <= end; t += 500) points.push({t, box: mix(from, to, (t - start) / Math.max(1, end - start)), score: 0.9});
	return {id, label, points, ...extra};
}

const place = (summary, tags) => ({stays: [], crossings: [], tags, summary});
const sensor = (camera, kind, on, off) => ({entity: `binary_sensor.${camera}_${kind}`, kind, on, off});

const porchShapes = {
	areas: [
		{id: 'a1street', name: 'Street', kind: 'street', points: [[0, 0.05], [1, 0.05], [1, 0.27], [0, 0.27]]},
		{id: 'a2lawn00', name: 'Front lawn', kind: 'property', points: [[0.09, 0.34], [0.59, 0.34], [0.59, 0.72], [0.09, 0.72]]},
		{id: 'a3drive0', name: 'Driveway', kind: 'driveway', points: [[0.63, 0.3], [0.9, 0.3], [0.93, 1], [0.6, 1]]},
		{id: 'a4porch0', name: 'Porch', kind: 'door', points: [[0.02, 0.78], [0.17, 0.78], [0.18, 1], [0.01, 1]]}
	],
	// Drawn before lines had kinds: the worker reads it back as a boundary.
	lines: [{id: 'l1proper', name: 'Property line', inside: 'right', points: [[0, 0.3], [1, 0.3]], kind: 'boundary'}]
};

export const zones = {
	porch: {camera: 'porch', revision: 3, updated_at: at('20270109-101500-porch'), ...porchShapes, ...vocabulary, events: 7},
	yard: {camera: 'yard', revision: 0, updated_at: null, areas: [], lines: [], ...vocabulary, events: 5}
};

const tagged = (revision = 3) => ({revision, updated_at: zones.porch.updated_at, ...porchShapes});
const analysis = (tracks, subjects, extra = {}) => ({
	source: 'clear', size: [3840, 1080], sample_ms: 200, frames: 220, samples: 110, detector_calls: 96,
	detector: {model: 'detector-s', device: 'gpu', calls: 96, seconds: 3.1}, tracks, subjects, seconds: 6.4, ...extra
});

function event(id, state, duration_ms, extra = {}) {
	const camera = id.split('-')[2];
	const video = extra.has_video === false ? {} : {
		video: {file: 'video.mp4', offset_ms: 0, size: [3840, 1080], bytes: 24_000_000},
		clear: {from: at(id), to: at(id, duration_ms), segments: [{file: '0.mp4'}], dropped: 0, gaps: []}
	};
	return {
		id, camera, version: '0.35.26', started_at: at(id), state, pre_roll_ms: 5000, duration_ms,
		labels: {}, trigger: {source: 'sensors', sensors: [sensor(camera, 'person', 5000, duration_ms - 15000)]},
		closed: 'quiet', has_video: true, stored: 'share', ...video, ...extra
	};
}

// --- The events ---------------------------------------------------------

const NIGHT = '20270112-032110-porch'; // notable: an unknown face at the door, pictures lowered it
const ARRIVAL = '20270111-162900-porch'; // none: a recognised resident in three joined pieces, vehicles
const YARD_FIRST = '20270111-174230-yard'; // none: recognised, continues in the next
const YARD_NEXT = '20270111-174400-yard'; // none: name carried over, a dog, no zones on this camera
const STREET = '20270111-121200-porch'; // none: vehicles on the street only, tagged with older zones
const EMPTY = '20270111-101500-porch'; // nothing moved, video not kept
const RECORDING = '20270112-060300-porch';
const ANALYSING = '20270112-055600-yard';
const NO_VERDICT = '20270110-194000-porch';
const AWAY = '20270110-231200-yard'; // on the share, which a test may take away
const CONCERN = '20270110-231400-yard'; // concern, answered "right" with a note

export const ids = {NIGHT, ARRIVAL, YARD_FIRST, YARD_NEXT, STREET, EMPTY, RECORDING, ANALYSING, NO_VERDICT, AWAY, CONCERN};

const face = (file, t, extra = {}) => ({file, t, box: [0.4, 0.3, 0.42, 0.4], score: 0.81, width: 96, sharpness: 0.7, frontal: 0.9, ...extra});

const details = [
	event(RECORDING, 'recording', 37000, {has_video: false, closed: null, labels: {person: 1}}),
	event(ANALYSING, 'recorded', 41000, {has_video: false, labels: {animal: 1},
		clear: {from: at(ANALYSING), to: at(ANALYSING, 41000), segments: [{file: '0.mp4'}], dropped: 0, gaps: []}}),
	event(NIGHT, 'analysed', 44000, {
		labels: {person: 1}, clear_labels: {person: 1, vehicle: 1},
		fluent: {size: [640, 180], samples: [
			{t: 1000, boxes: [{track: 'f1', label: 'person', type: 'person', score: 0.7, box: [0.3, 0.2, 0.34, 0.5], confirmed: false}]},
			{t: 1500, boxes: [{track: 'f1', label: 'person', type: 'person', score: 0.7, box: [0.29, 0.22, 0.33, 0.52], confirmed: false}]}
		]},
		analysis: analysis(
			[
				track('p1', 'person', 500, 3500, [0.3, 0.2, 0.34, 0.5], [0.08, 0.5, 0.14, 0.95], {
					face_frames: 40, face_usable: 6, face_result: 'unknown_person', nearest_confidence: 0.31,
					faces: [face('p1-a', 2000)]
				}),
				track('c1', 'vehicle', 0, 4000, [0.7, 0.45, 0.86, 0.8], [0.7, 0.45, 0.86, 0.8], {static: true, type: 'car'})
			],
			[
				{id: 's1', label: 'person', type: 'person', tracks: ['p1'], start: 500, end: 3500,
					zones: place('crossed onto the property over the Property line at 0:01, at the door (Porch) from 0:02 to 0:03', ['at_door', 'crossed_onto']),
					face_frames: 40, face_usable: 6, face_result: 'unknown_person', nearest_confidence: 0.31, faces: ['p1-a']},
				{id: 's2', label: 'vehicle', type: 'car', tracks: ['c1'], static: true, start: 0, end: 4000,
					zones: place('on the driveway the whole time', ['on_driveway'])}
			],
			{zones: tagged()}
		),
		verdict: {
			level: 'notable', reason: 'A delivery was left at the door at 03:21 in the dark by a person who was not recognised.',
			by: 'model', at: at(NIGHT, 240000), basis: 'facts', notes_revision: 2, stands: 'picture',
			text: {level: 'concern', reason: 'An unknown person was at the door in the dark.', ms: 900},
			picture: {subject: 's1', t: 2000, from: 'clear', cut_ms: 120, level: 'notable', reason: 'A parcel is left and the person walks away.',
				seen: 'A person in a courier jacket puts a parcel down at the door and leaves.', shows: 'delivery', ms: 2100},
			facts: {camera: 'Front porch', time: '03:21', dark: true, zones: true, zones_revision: 3, moving: 1, unexplained: ['s1'],
				recent: [], recent_names: false, visits: [], subject: 's1', subjects: []},
			ms: 3000
		}
	}),
	event(ARRIVAL, 'analysed', 50000, {
		labels: {person: 1, vehicle: 3}, clear_labels: {person: 1, vehicle: 3},
		analysis: analysis(
			[
				track('v1', 'vehicle', 0, 1500, [0, 0.08, 0.12, 0.24], [0.9, 0.08, 1, 0.24], {type: 'car'}),
				track('v2', 'vehicle', 500, 3000, [0.62, 0.1, 0.78, 0.3], [0.68, 0.5, 0.88, 0.9], {type: 'car'}),
				track('p1', 'person', 1000, 1500, [0.7, 0.4, 0.74, 0.8], [0.6, 0.4, 0.64, 0.8]),
				track('p2', 'person', 2000, 2500, [0.56, 0.42, 0.6, 0.82], [0.4, 0.45, 0.44, 0.85]),
				track('p3', 'person', 3000, 4000, [0.3, 0.5, 0.35, 0.9], [0.1, 0.55, 0.15, 0.97], {
					name: 'Resident A', confidence: 0.991, face_frames: 80, face_usable: 22, face_result: 'identified',
					faces: [face('p3-a', 3200, {match: 0.99}), face('p3-b', 3600, {match: 0.97, reason: 'best_sharpness'})]
				})
			],
			[
				{id: 's1', label: 'vehicle', type: 'car', tracks: ['v1'], start: 0, end: 1500, zones: place('on the street the whole time', ['on_street'])},
				{id: 's2', label: 'vehicle', type: 'car', tracks: ['v2'], start: 500, end: 3000,
					zones: place('on the street until 0:01, on the driveway from 0:01', ['on_driveway', 'crossed_onto'])},
				{id: 's3', label: 'person', type: 'person', tracks: ['p1', 'p2', 'p3'], start: 1000, end: 4000,
					name: 'Resident A', confidence: 0.991, face_frames: 80, face_usable: 22, face_result: 'identified', faces: ['p3-a', 'p3-b'],
					zones: place('on the driveway until 0:02, at the door (Porch) from 0:03', ['at_door', 'on_driveway']),
					joins: [
						{from: 'p1', to: 'p2', kind: 'gap', gap_ms: 500, strength: 0.93, distance: 0.4,
							why: 'The camera sent nothing for 0.5 s; the person reappears 0.4 body lengths away'},
						{from: 'p2', to: 'p3', kind: 'gap', gap_ms: 500, strength: 0.66, distance: 1.1,
							why: 'Hidden or missed for 0.5 s; the person reappears 1.1 body lengths away, clothing colours alike 0.82'}
					]}
			],
			{zones: tagged()}
		),
		verdict: {level: 'none', reason: 'Resident A came home by car.', by: 'rule:resident', at: at(ARRIVAL, 60000), basis: 'facts', notes_revision: 2}
	}),
	event(YARD_FIRST, 'analysed', 30000, {
		labels: {person: 1}, clear_labels: {person: 1},
		analysis: analysis(
			[track('p1', 'person', 0, 3000, [0.2, 0.3, 0.26, 0.8], [0.7, 0.3, 0.76, 0.8], {
				name: 'Resident A', confidence: 0.96, face_frames: 30, face_usable: 9, face_result: 'identified', faces: [face('p1-a', 1500, {match: 0.96})]})],
			[{id: 's1', label: 'person', type: 'person', tracks: ['p1'], start: 0, end: 3000, name: 'Resident A', confidence: 0.96,
				face_frames: 30, face_usable: 9, face_result: 'identified', faces: ['p1-a'],
				continues_in: {event: YARD_NEXT, subject: 's1', gap_ms: 60000, strength: 0.91, distance: 0.3, why: 'Same place and clothing 60 s later', who: 'person'}}]
		),
		verdict: {level: 'none', reason: 'Resident A was in the back yard.', by: 'rule:resident', at: at(YARD_FIRST, 45000), basis: 'facts', notes_revision: 2}
	}),
	event(YARD_NEXT, 'analysed', 36000, {
		labels: {person: 1, animal: 1}, clear_labels: {person: 1, animal: 1},
		analysis: analysis(
			[
				track('p1', 'person', 0, 3500, [0.7, 0.3, 0.76, 0.8], [0.3, 0.3, 0.36, 0.8], {face_frames: 12, face_usable: 0, faces: []}),
				track('d1', 'animal', 500, 1500, [0.5, 0.6, 0.56, 0.75], [0.6, 0.6, 0.66, 0.75], {type: 'bear'}),
				track('d2', 'animal', 2500, 3500, [0.66, 0.6, 0.72, 0.75], [0.4, 0.62, 0.46, 0.77], {type: 'dog'})
			],
			[
				{id: 's1', label: 'person', type: 'person', tracks: ['p1'], start: 0, end: 3500, face_frames: 12, face_usable: 0, faces: [],
					carried: {name: 'Resident A', event: YARD_FIRST, subject: 's1', direction: 'from', hops: 1, strength: 0.91, at: 0},
					continues_from: {event: YARD_FIRST, subject: 's1', gap_ms: 60000, strength: 0.91, distance: 0.3, why: 'Same place and clothing 60 s earlier', who: 'person', name: 'Resident A'}},
				{id: 's2', label: 'animal', type: 'dog', tracks: ['d1', 'd2'], start: 500, end: 3500,
					species: {name: 'dog', sure: 'high', source: 'detector+model', votes: {dog: 0.8, bear: 0.2}, samples: 6, detector: 'bear', share: 0.8},
					joins: [{from: 'd1', to: 'd2', kind: 'gap', gap_ms: 1000, strength: 0.58, distance: 0.6, why: 'Hidden or missed for 1.0 s; the animal reappears 0.6 body lengths away'}]}
			]
		),
		verdict: {level: 'none', reason: 'Probably Resident A with the dog in the back yard.', by: 'model', at: at(YARD_NEXT, 50000), basis: 'facts', notes_revision: 2}
	}),
	event(STREET, 'analysed', 21000, {
		labels: {vehicle: 2}, clear_labels: {vehicle: 2},
		trigger: {source: 'sensors', sensors: [sensor('porch', 'vehicle', 5000, 9000)]},
		analysis: analysis(
			[
				track('v1', 'vehicle', 0, 2000, [0, 0.08, 0.12, 0.24], [0.9, 0.08, 1, 0.24], {type: 'car'}),
				track('v2', 'vehicle', 1000, 3000, [0.9, 0.1, 1, 0.26], [0, 0.1, 0.1, 0.26], {type: 'truck'})
			],
			[
				{id: 's1', label: 'vehicle', type: 'car', tracks: ['v1'], start: 0, end: 2000, zones: place('on the street the whole time', ['on_street'])},
				{id: 's2', label: 'vehicle', type: 'truck', tracks: ['v2'], start: 1000, end: 3000, zones: place('on the street the whole time', ['on_street'])}
			],
			{zones: tagged(2)}
		),
		verdict: {level: 'none', reason: 'Only vehicles passing on the street.', by: 'rule:street', at: at(STREET, 30000), basis: 'facts', notes_revision: 2}
	}),
	event(EMPTY, 'empty', 19000, {
		has_video: false, freed_bytes: 61 * 2 ** 20, labels: {}, clear_labels: {},
		trigger: {source: 'sensors', sensors: [sensor('porch', 'motion', 5000, 6000)]},
		analysis: analysis([], [], {zones: tagged()}),
		verdict: {level: 'none', reason: 'Nothing moved in this event.', by: 'rule:empty', at: at(EMPTY, 25000), basis: 'facts', notes_revision: 2}
	}),
	event(CONCERN, 'analysed', 70000, {
		labels: {person: 1}, clear_labels: {person: 1},
		analysis: analysis(
			[track('p1', 'person', 0, 3500, [0.8, 0.3, 0.86, 0.8], [0.5, 0.3, 0.56, 0.8], {face_frames: 20, face_usable: 0, faces: []})],
			[{id: 's1', label: 'person', type: 'person', tracks: ['p1'], start: 0, end: 3500, face_frames: 20, face_usable: 0, faces: []}]
		),
		verdict: {level: 'concern', reason: 'A person who was not recognised walked through the back yard at 23:14 in the dark.',
			by: 'model', at: at(CONCERN, 90000), basis: 'facts', notes_revision: 2},
		feedback: {right: true, note: 'A neighbour fetching a ball.', at: at(CONCERN, 3600000)}
	}),
	event(AWAY, 'analysed', 69000, {
		labels: {person: 1}, clear_labels: {person: 1},
		analysis: analysis(
			[track('p1', 'person', 0, 3000, [0.1, 0.3, 0.16, 0.8], [0.5, 0.3, 0.56, 0.8], {face_frames: 9, face_usable: 0, faces: []})],
			[{id: 's1', label: 'person', type: 'person', tracks: ['p1'], start: 0, end: 3000, face_frames: 9, face_usable: 0, faces: []}]
		),
		verdict: {level: 'notable', reason: 'A person who was not recognised was in the back yard at 23:12 in the dark.',
			by: 'model', at: at(AWAY, 90000), basis: 'facts', notes_revision: 2}
	}),
	event(NO_VERDICT, 'analysed', 28000, {
		labels: {person: 1}, clear_labels: {person: 1},
		analysis: analysis(
			[track('p1', 'person', 0, 2500, [0.5, 0.1, 0.53, 0.26], [0.2, 0.1, 0.23, 0.26], {face_frames: 0})],
			[{id: 's1', label: 'person', type: 'person', tracks: ['p1'], start: 0, end: 2500, face_frames: 0, faces: [],
				zones: place('on the street the whole time', ['on_street'])}],
			{zones: tagged()}
		),
		verdict: {level: null, error: 'the chat model did not answer', by: 'model', at: at(NO_VERDICT, 60000)},
		thumbs: null // stored before the small pictures were made
	})
];

/** The list row the worker makes of an event: counts instead of the report. */
export function row(detail) {
	const {fluent, clear, analysis: report, verdict, thumbs, ...rest} = detail;
	const names = [...new Set((report?.subjects ?? []).map((s) => s.name).filter(Boolean))];
	const brief = verdict && {
		at: verdict.at, by: verdict.by, level: verdict.level, reason: verdict.reason,
		...(verdict.error ? {error: verdict.error} : {}),
		...(verdict.stands === 'picture' ? {pictures: true, seen: verdict.picture.seen} : {})
	};
	// The small pictures: a crop around the first moving subject, or the whole view.
	const shown = report?.subjects.find((s) => !s.static);
	const small = thumbs === null || !report ? null : {
		v: detail.id.replace(/\D/g, '').padEnd(16, '0').slice(0, 16), wide: [480, 135],
		...(shown ? {shows: 'subject', subject: shown.id, label: shown.label, why: 'verdict', box: [0.38, 0.18, 0.62, 0.86], wide_box: [0.4, 0.3, 0.46, 0.7]} : {shows: 'wide'})
	};
	const linked = {};
	for (const subject of report?.subjects ?? []) {
		if (subject.continues_from?.event) linked.previous ??= subject.continues_from.event;
		if (subject.continues_in?.event) linked.next ??= subject.continues_in.event;
	}
	return {
		...rest, ...(brief ? {verdict: brief} : {}), names, ...(small ? {thumbs: small} : {}),
		...(Object.keys(linked).length ? {linked} : {}),
		...(report ? {
			tracks: report.subjects.filter((s) => !s.static).length,
			faces: report.tracks.reduce((sum, t) => sum + (t.faces?.length ?? 0), 0),
			...(report.zones ? {zones: {ignored: 0, revision: report.zones.revision,
				tags: [...new Set(report.subjects.flatMap((s) => s.zones?.tags ?? []))]}} : {})
		} : {}),
		bytes: detail.has_video ? 24_000_000 : 180_000, available: true
	};
}

const cameraHealth = (id, name, extra = {}) => ({
	id, name, model: 'Panoramic', healthy: true, picture: true, trigger: 'sensors', event: null,
	sensors: Object.fromEntries(['motion', 'person', 'vehicle', 'animal'].map((kind) => [kind, {entity: `binary_sensor.${id}_${kind}`, state: 'off'}])),
	rules: [], counts: {pictures: 1200, events: 4, restarts: 0}, errors: [],
	sub: {size: [640, 180], epoch: 1, counts: {opens: 1, received: 9000}},
	main: {size: [3840, 1080], epoch: 1, counts: {opens: 1, received: 90000, parameters: 1, retimed: 0},
		ring: {seconds: 58.2, mib: 61.3, packets: 1700, counts: {missing_key: 0, jitter: 0, expired: 0}}},
	...extra
});

export const health = {
	version: '0.35.26', uptime_s: 86400, healthy: true,
	home_assistant: {configured: true, connected: true, down_s: 0, fallback_after_s: 300, fallback: false, sensors: 13, changes: 420, connects: 1, last_error: null},
	cameras: [
		cameraHealth('porch', 'Front porch', {
			event: RECORDING,
			rules: [{entity: 'binary_sensor.porch_line_1', state: 'off'}, {entity: 'binary_sensor.porch_area_1', state: 'on'}],
			sensors: {
				motion: {entity: 'binary_sensor.porch_motion', state: 'on'}, person: {entity: 'binary_sensor.porch_person', state: 'on'},
				vehicle: {entity: 'binary_sensor.porch_vehicle', state: 'off'}, animal: {entity: 'binary_sensor.porch_animal', state: 'off'}
			}
		}),
		cameraHealth('yard', 'Back yard')
	],
	event: RECORDING, analysing: ANALYSING, queued: 0, counts: {verdict_judged: 9, verdict_unchanged: 3}, quiet_ms: 15000,
	retag: {running: false},
	verdict: {enabled: true, pictures: true, model: 'local-assistant', queued: 0, unanswered: 0,
		job: {running: false, camera: null, force: true, notes_revision: 2, started_at: at(NIGHT, 300000), total: 9, done: 9, seconds: 4.2, ruled: 5, judged: 4, finished_at: at(NIGHT, 304200)}},
	archive: {enabled: true, mounted: true, available: true, archiving: null, waiting: 0, last_archived_at: null, last_event: null, last_error: null,
		local_gb: 0.1, local_max_gb: 20, share_gb: 0.9, share_max_gb: 400, share_events: 9, share_free_gb: 399}
};

export const notes = {
	revision: 2, updated_at: at('20270109-090000-porch'), max: 2000, enabled: true, camera_ids: ['porch', 'yard'],
	global: 'Nobody is expected in the back yard at night except the residents.',
	cameras: {porch: '', yard: 'A resident takes the dog out here several times a day.'}
};

const offer = (device, name, added, extra = {}) => ({
	device, name, model: 'Panoramic', usable: true, reason: null, added, extra: [],
	sensors: Object.fromEntries(['motion', 'person', 'vehicle', 'animal'].map((kind) => [kind, `binary_sensor.${device}_${kind}`])), ...extra
});
export const available = [
	offer('dev-porch', 'Front porch', 'porch'), offer('dev-yard', 'Back yard', 'yard'), offer('dev-side', 'Side gate', null),
	offer('dev-shed', 'Shed', null, {usable: false, reason: 'no person, vehicle or animal sensor', sensors: {}})
];

export const events = details.toSorted((a, b) => (a.id < b.id ? 1 : -1));

/**
 * A long, mostly quiet history for the list: `count` invented events going
 * back from `from` (the evening of 12 January), a few minutes apart. About one in
 * six has a person or an animal in it; the rest are vehicles on the street and events
 * in which nothing moved. The same call always gives the same events.
 */
export function crowd(count, from = Date.UTC(2027, 0, 12, 22, 40, 0)) {
	const out = [];
	let seed = 7;
	const next = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
	let clock = from;
	for (let i = 0; i < count; i += 1) {
		clock -= Math.round((4 + next() * 22) * 60000);
		const stamp = new Date(clock).toISOString();
		const camera = next() < 0.8 ? 'porch' : 'yard';
		const id = `${stamp.slice(0, 10).replaceAll('-', '')}-${stamp.slice(11, 19).replaceAll(':', '')}-${camera}`;
		const roll = i % 9 === 4 || i % 11 === 6 ? next() : 1;
		const person = (extra = {}) => ({id: 's1', label: 'person', type: 'person', tracks: ['p1'], start: 0, end: 3000, face_frames: 20, face_usable: 0, faces: [], ...extra});
		const faces = (n) => [track('p1', 'person', 0, 3000, [0.3, 0.3, 0.36, 0.8], [0.6, 0.3, 0.66, 0.8], {faces: Array.from({length: n}, (_, k) => face('p1-' + k, 1000))})];
		const where = (tags) => camera === 'porch' ? {zones: place('', tags)} : {};
		const report = camera === 'porch' ? {zones: tagged()} : {};
		if (roll < 0.12) out.push(event(id, 'analysed', 52000, {labels: {person: 1}, clear_labels: {person: 1},
			analysis: analysis(faces(0), [person(where(['on_property']))], report),
			verdict: {level: 'concern', reason: 'A person who was not recognised stayed on the property for most of a minute.', by: 'model', at: at(id, 90000)}}));
		else if (roll < 0.3) out.push(event(id, 'analysed', 44000, {labels: {person: 1}, clear_labels: {person: 1},
			analysis: analysis(faces(1), [person({...where(['at_door', 'crossed_onto']), face_usable: 4, face_result: 'unknown_person', faces: ['p1-0']})], report),
			verdict: {level: 'notable', reason: 'A person who was not recognised came to the door and left again.', by: 'model', at: at(id, 90000)}}));
		else if (roll < 0.7) out.push(event(id, 'analysed', 38000, {labels: {person: 1, vehicle: 1}, clear_labels: {person: 1, vehicle: 1},
			analysis: analysis(faces(1), [person({...where(['at_door', 'on_driveway']), name: i % 2 ? 'Resident A' : 'Resident B', face_result: 'identified', faces: ['p1-0']}),
				{id: 's2', label: 'vehicle', type: 'car', tracks: [], start: 0, end: 2000, ...where(['on_driveway'])}], report),
			verdict: {level: 'none', reason: `${i % 2 ? 'Resident A' : 'Resident B'} came home by car.`, by: 'rule:resident', at: at(id, 60000)}}));
		else if (roll < 1) out.push(event(id, 'analysed', 27000, {labels: {animal: 1}, clear_labels: {animal: 1},
			analysis: analysis([], [{id: 's1', label: 'animal', type: 'cat', tracks: [], start: 0, end: 2000, ...where(['on_property'])}], report),
			verdict: {level: 'none', reason: 'A cat crossed the lawn.', by: 'model', at: at(id, 60000)}}));
		else if (i % 3) out.push(event(id, 'analysed', 21000, {labels: {vehicle: 1 + (i % 2)}, clear_labels: {vehicle: 1 + (i % 2)},
			analysis: analysis([], Array.from({length: 1 + (i % 2)}, (_, k) => ({id: 's' + k, label: 'vehicle', type: 'car', tracks: [], start: 0, end: 2000, ...where(['on_street'])})), report),
			verdict: {level: 'none', reason: 'Only vehicles passing on the street.', by: 'rule:street', at: at(id, 30000)}}));
		else out.push(event(id, 'empty', 19000, {has_video: false, labels: {}, clear_labels: {}, analysis: analysis([], [], report),
			verdict: {level: 'none', reason: 'Nothing moved in this event.', by: 'rule:empty', at: at(id, 25000)}}));
	}
	return out;
}

// --- The sound test -----------------------------------------------------
// What the worker's GET /sound and GET /sound/captures answer. Invented
// sounds on the two invented cameras: no recording of any household.

/** A moment of a capture on the home's clock, as the worker writes it: "2027-01-12T05:59:30.000-08:00". */
const heardAt = (id, plus = 0) => new Date(Date.parse(at(id, plus)) - HOME_BEHIND_H * 3600000).toISOString().replace('Z', '-08:00');

const listener = (id, name, extra = {}) => ({
	id, name, state: 'listening', audio: true, codec: 'aac', rate: 16000, channels: 1, video: 'h264',
	windows: 41200, detections: 9, captures: 3, merged: 2, skipped: 1, saving: 0, errors: 0, last_error: null,
	level_dbfs: -38.2, floor_dbfs: -41, last_detection: null, open_capture: null, sessions: 1, dropped: 0, jumps: 0, holes: 0,
	pauses: 0, paused_until: null, buffer_s: 44.8, buffer_mib: 3.1, ...extra
});

export const sound = {
	enabled: true, model: {loaded: true, path: '/models/yamnet.onnx', error: null},
	classes: ['knock', 'bark', 'impact', 'alarm', 'horn', 'shout', 'scream', 'glass_break', 'loud_change'],
	settings: {min_score: 0.5, rise_db: 6, loud_db: 18, cooldown_s: 5, gap_s: 30, before_s: 10, after_s: 10, keep: 300},
	cameras: [listener('porch', 'Front porch'), listener('yard', 'Back yard', {level_dbfs: -44.6, floor_dbfs: -43.1})]
};

/** One detection: the middle of its window is `offset_ms` into the clip. */
function detection(id, offset_ms, name, score, top, extra = {}) {
	return {
		offset_ms, at: heardAt(id, offset_ms - 10400), class: name, score, level_dbfs: -31.2, floor_dbfs: -45.5, rise_db: 14.3, interference: null,
		scores: {knock: 0.01, bark: 0.01, impact: 0.02, alarm: 0, horn: 0, shout: 0.01, scream: 0, glass_break: 0, loud_change: 0.24, [name]: score},
		top: top.map(([guess, sure]) => ({name: guess, score: sure})), ...extra
	};
}

/** One capture.json. The clip starts at the key frame before the ten seconds that lead up to the first detection. */
function capture(id, detections, extra = {}) {
	const camera = id.split('-')[2];
	const {clip, ...rest} = extra;
	return {
		id, camera, camera_name: camera === 'porch' ? 'Front porch' : 'Back yard', at: heardAt(id),
		classes: [...new Set(detections.map((found) => found.class))],
		clip: {from: heardAt(id, -10400), to: heardAt(id, 10000), duration_ms: 20400, video: 'h264', size: camera === 'porch' ? [640, 180] : [640, 240],
			audio: 'aac', audio_rate: 16000, cut: null, bytes: 1_840_000, audio_track: 'copied', ...clip},
		window_ms: 975, detections, thumb: true, mark: null, note: null, ...rest
	};
}

const BARK = '20270112-055930-yard'; // two barks, not marked yet
const KNOCK = '20270112-031502-porch'; // right, with a note
const GLASS = '20270111-221040-yard'; // wrong: a wind chime, in wind
const LOUD = '20270111-190312-porch'; // a loud change that clipped, three seconds into a short clip without a picture
const SHOUT = '20270111-174455-yard'; // a bark and a shout in one capture, right
const HORN = '20270111-120107-porch'; // wrong, cut short and saved without its sound
export const heard = {BARK, KNOCK, GLASS, LOUD, SHOUT, HORN};

const dog = [['Dog', 0.83], ['Bark', 0.79], ['Animal', 0.74], ['Domestic animals, pets', 0.7], ['Bow-wow', 0.41]];
export const captures = [
	capture(BARK, [detection(BARK, 10400, 'bark', 0.83, dog), detection(BARK, 15700, 'bark', 0.71, dog, {level_dbfs: -33.9, rise_db: 11.6})]),
	capture(KNOCK, [detection(KNOCK, 10400, 'knock', 0.62, [['Knock', 0.62], ['Door', 0.4], ['Tap', 0.21], ['Wood', 0.12], ['Inside, small room', 0.05]], {level_dbfs: -36, floor_dbfs: -48.2, rise_db: 9.8})],
		{mark: 'right', note: 'The courier at the door.'}),
	capture(GLASS, [detection(GLASS, 10400, 'glass_break', 0.55, [['Chime', 0.61], ['Wind chime', 0.58], ['Glass', 0.57], ['Shatter', 0.55], ['Tinkle', 0.3]], {interference: 'wind', level_dbfs: -29.4, floor_dbfs: -37, rise_db: 7.2})],
		{mark: 'wrong', note: 'A wind chime.'}),
	capture(LOUD, [detection(LOUD, 3000, 'loud_change', 0.37, [['Vehicle', 0.3], ['Engine', 0.22], ['Rumble', 0.2], ['Speech', 0.08], ['Outside, urban or manmade', 0.06]], {interference: 'clipping', level_dbfs: -8.1, floor_dbfs: -40.3, rise_db: 22.4})],
		{thumb: false, clip: {from: heardAt(LOUD, -3000), duration_ms: 13000}}),
	capture(SHOUT, [detection(SHOUT, 10400, 'bark', 0.9, dog), detection(SHOUT, 12300, 'shout', 0.66, [['Shout', 0.66], ['Speech', 0.6], ['Yell', 0.52], ['Dog', 0.4], ['Children shouting', 0.11]], {level_dbfs: -27.5, rise_db: 18})],
		{mark: 'right'}),
	capture(HORN, [detection(HORN, 10400, 'horn', 0.71, [['Vehicle horn, car horn, honking', 0.71], ['Vehicle', 0.66], ['Car', 0.5], ['Toot', 0.31], ['Truck', 0.12]])],
		{mark: 'wrong', clip: {to: heardAt(HORN, 4000), duration_ms: 14400, cut: 'the stream restarted', audio_track: null}})
];

/** `count` more invented captures, older than those above: a bark on the back yard every three minutes. */
export function heardCrowd(count, from = Date.UTC(2027, 0, 11, 9, 0, 0)) {
	return Array.from({length: count}, (_, i) => {
		const stamp = new Date(from - i * 180000).toISOString();
		const id = `${stamp.slice(0, 10).replaceAll('-', '')}-${stamp.slice(11, 19).replaceAll(':', '')}-yard`;
		return capture(id, [detection(id, 10400, 'bark', 0.6 + (i % 4) / 10, dog)]);
	});
}

/** The worker's page of captures (its `Store.page`): newest first, with the counts over all of them. */
export function heardPage(rows, params = new URLSearchParams()) {
	const said = (row) => (row.mark === 'right' || row.mark === 'wrong' ? row.mark : 'unmarked');
	const tally = (list) => ({...list.reduce((found, row) => ({...found, [said(row)]: found[said(row)] + 1}), {right: 0, wrong: 0, unmarked: 0}), total: list.length});
	const all = rows.toSorted((a, b) => (a.id < b.id ? 1 : -1));
	const [camera, name, mark, before] = ['camera', 'class', 'mark', 'before'].map((key) => params.get(key) ?? '');
	const wanted = all.filter((row) => (!camera || row.camera === camera) && (!name || row.classes.includes(name)) && (!mark || said(row) === mark));
	const after = wanted.filter((row) => !before || row.id < before);
	const limit = Math.max(1, Math.min(Number(params.get('limit') ?? 50), 300));
	const shown = after.slice(0, limit);
	const cameras = {};
	for (const row of all) cameras[row.camera] = (cameras[row.camera] ?? 0) + 1;
	return {
		captures: shown, next: after.length > limit ? shown.at(-1).id : null, matching: wanted.length, total: all.length,
		counts: {marks: tally(all), classes: Object.fromEntries(sound.classes.map((key) => [key, tally(all.filter((row) => row.classes.includes(key)))])), cameras}
	};
}

/** What the worker says is stored. A mark changes the bytes, as it changes a capture.json. */
export const heardUsage = (rows, keep = sound.settings.keep) => ({
	count: rows.length, bytes: rows.reduce((sum, row) => sum + row.clip.bytes + JSON.stringify(row).length, 0), keep
});

/** Path-keyed answers for the plain fixture harness in dashboard.test.js. */
export const cameraFixtures = {
	'/camera-events/health': health,
	'/camera-events/events': events.map(row),
	'/camera-events/events/page': {events: events.map(row), next: null, total: events.length, token: 'fixture-1'},
	'/camera-events/events/changes': {token: 'fixture-1', total: events.length},
	'/camera-events/notes': notes,
	'/camera-events/retag': {running: false},
	'/camera-events/cameras/available': available,
	'/camera-events/cameras/porch/zones': zones.porch,
	'/camera-events/cameras/yard/zones': zones.yard,
	'/camera-events/sound': {...sound, captures: heardUsage(captures)},
	'/camera-events/sound/captures': heardPage(captures),
	...Object.fromEntries(events.map((detail) => ['/camera-events/events/' + detail.id, detail]))
};
