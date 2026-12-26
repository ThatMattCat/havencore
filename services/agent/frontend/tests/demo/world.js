// The invented household behind the README pictures: three cameras, two
// residents ("Robin" and "Mara"), a dog, a ginger cat and two days of
// events. Nothing is real: no names, faces, frames, entity ids or addresses
// of any household. Every event is acted out by figures that move along
// paths written here, and its tracks, boxes, small pictures and clip are
// all worked out from those paths, so they agree with each other.
//
// The data has the shape of the camera worker's answers, like
// tests/fixtures-cameras.js, and is served by the same in-memory worker
// (tests/cameras-harness.js).
import { CAMERAS as VIEWS, boxAt } from './scenes.js';
import { wording } from '../fixtures-cameras.js';

// The demo home's clock is seven hours behind UTC. It is 19:42 on Friday
// 18 September 2026: dusk, as in the dashboard's other pictures.
const HOME_BEHIND_H = 7;
export const NOW = Date.UTC(2026, 8, 19, 2, 42, 30);
export const TIMEZONE = 'America/Los_Angeles';
const TODAY = '20260918', YESTERDAY = '20260917';

/** "20260918-185240-porch" plus some milliseconds, as the worker's UTC text. */
export function at(id, plus = 0) {
	const [day, clock] = id.split('-');
	const utc = Date.UTC(+day.slice(0, 4), +day.slice(4, 6) - 1, +day.slice(6, 8), +clock.slice(0, 2) + HOME_BEHIND_H, +clock.slice(2, 4), +clock.slice(4, 6));
	return new Date(utc + plus).toISOString().replace('Z', '+00:00');
}

/** The same moment as the home's wall clock with its offset: "2026-09-18T18:56:40-07:00". */
const home = (id, plus = 0) => new Date(Date.parse(at(id, plus)) - HOME_BEHIND_H * 3600000).toISOString().slice(0, 19) + `-0${HOME_BEHIND_H}:00`;

/** Daylight, dusk or a grey night picture, by the home's clock. */
export function lightOf(id) {
	const hour = +id.slice(9, 11) + +id.slice(11, 13) / 60;
	return hour < 6 || hour >= 20.25 ? 'night' : hour < 7 || hour >= 18.5 ? 'dusk' : 'day';
}

export const CAMERAS = {
	porch: { name: 'Front porch', main: [7680, 2160], sub: [1536, 432], video: [3840, 1080], clip: [2560, 720] },
	garden: { name: 'Garden', main: [4608, 1728], sub: [896, 336], video: [3840, 1440], clip: [1920, 720] },
	gate: { name: 'Side gate', main: [4608, 1728], sub: [896, 336], video: [3840, 1440], clip: [1920, 720] }
};

// --- Areas and lines, drawn over the views of scenes.js --------------------

const KINDS = ['property', 'street', 'driveway', 'door', 'other', 'ignore'];
const SHAPES = {
	porch: {
		areas: [
			{ id: 'a1street', name: 'Street', kind: 'street', points: [[0, 0.255], [1, 0.255], [1, 0.405], [0, 0.405]] },
			{ id: 'a2lawn00', name: 'Front garden', kind: 'property', points: [[0, 0.42], [0.632, 0.42], [0.596, 1], [0.2, 1], [0.15, 0.765], [0, 0.765]] },
			{ id: 'a3drive0', name: 'Driveway', kind: 'driveway', points: [[0.644, 0.42], [0.898, 0.42], [0.968, 1], [0.608, 1]] },
			{ id: 'a4porch0', name: 'Porch', kind: 'door', points: [[0, 0.78], [0.146, 0.78], [0.19, 1], [0, 1]] }
		],
		lines: [
			{ id: 'l1proper', name: 'Property line', kind: 'boundary', inside: 'right', points: [[0, 0.412], [1, 0.412]] },
			// Across the porch, a step out from the door: the house is below it in the picture.
			{ id: 'l3door00', name: 'Front door', kind: 'doorway', inside: 'right', points: [[0.012, 0.865], [0.16, 0.865]] }
		]
	},
	garden: {
		areas: [
			{ id: 'b1garden', name: 'Garden', kind: 'property', points: [[0.14, 0.345], [1, 0.345], [1, 0.83], [0.74, 1], [0.1, 1]] },
			{ id: 'b2path00', name: 'Garden path', kind: 'other', points: [[0.3, 1], [0.44, 0.76], [0.52, 0.57], [0.615, 0.35], [0.665, 0.35], [0.6, 0.575], [0.56, 0.78], [0.465, 1]] },
			{ id: 'b3steps0', name: 'Back steps', kind: 'door', points: [[0.76, 0.87], [1, 0.84], [1, 1], [0.73, 1]] },
			{ id: 'b4trees0', name: 'Shore trees', kind: 'ignore', points: [[0.14, 0.03], [1, 0.03], [1, 0.33], [0.14, 0.33]] }
		],
		lines: []
	},
	gate: {
		areas: [
			{ id: 'c1lane00', name: 'Lane', kind: 'street', points: [[0, 0.245], [0.86, 0.245], [0.86, 0.3], [0, 0.3]] },
			{ id: 'c2path00', name: 'Side path', kind: 'property', points: [[0.44, 0.46], [0.565, 0.46], [0.733, 1], [0.267, 1]] },
			{ id: 'c3gate00', name: 'Gate', kind: 'door', points: [[0.432, 0.3], [0.568, 0.3], [0.568, 0.455], [0.432, 0.455]] }
		],
		lines: [{ id: 'l2fence0', name: 'Fence', kind: 'boundary', inside: 'right', points: [[0, 0.452], [0.86, 0.452]] }]
	}
};
const REVISIONS = { porch: 4, garden: 2, gate: 1 };
const DRAWN = { porch: '20260912-101500-porch', garden: '20260913-173000-garden', gate: '20260913-174500-gate' };

// --- Figures that move ------------------------------------------------------

const LABEL = { person: 'person', cat: 'animal', dog: 'animal', car: 'vehicle', van: 'vehicle', parked: 'vehicle' };

/**
 * A figure and where it is when: `keys` are [ms, x, y] of its feet, in parts
 * of the picture. `gaps` are stretches in which the analysis lost it; it is
 * still drawn then, and its track is in pieces that were joined. A `parcel`
 * is only drawn.
 */
const actor = (shape, look, keys, extra = {}) => ({ shape, look, keys, ...extra });

function spot(a, t) {
	const { keys } = a;
	if (t < keys[0][0] || t > keys.at(-1)[0]) return null;
	let walked = 0, facing = a.facing ?? 1;
	for (let i = 1; i < keys.length; i += 1) {
		const [t0, x0, y0] = keys[i - 1], [t1, x1, y1] = keys[i];
		const length = Math.hypot((x1 - x0) * 3, y1 - y0);
		if (Math.abs(x1 - x0) > 0.004) facing = x1 > x0 ? 1 : -1;
		if (t <= t1) {
			const k = (t - t0) / Math.max(1, t1 - t0);
			return { x: x0 + (x1 - x0) * k, y: y0 + (y1 - y0) * k, facing, phase: (walked + length * k) * 46, moving: length > 0.004 };
		}
		walked += length;
	}
	return null;
}

function figure(camera, a, t) {
	const at = spot(a, t);
	if (!at) return null;
	const kind = a.shape === 'parcel' ? 'object' : LABEL[a.shape];
	return {
		kind, box: boxAt(camera, a.shape, at.x, at.y, a.scale), look: a.look, facing: at.facing, phase: at.moving ? at.phase : 0,
		carry: a.carry !== undefined && t < a.carry, view: a.shape === 'parked' ? 'rear' : 'side', lights: !!a.lights
	};
}

/** What the picture of an event shows at `t` ms of its clip: the figures for scenes.draw. */
export const figuresAt = (event, t) => (casts.get(event.id) ?? []).map((a) => figure(event.camera, a, t)).filter(Boolean);

const casts = new Map(); // event id -> its actors
const stills = new Map(); // event id -> {t, crop}: the moment and the part of the picture its small picture shows
/** The moment of an event's pictures, and the crop of its small one. */
export const stillOf = (id) => stills.get(id);

const q = (n) => Math.round(n * 10000) / 10000;
const clock = (ms) => `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}`;

// --- An event from its cast --------------------------------------------------

const TYPE = { person: 'person', cat: 'cat', dog: 'dog', car: 'car', van: 'truck', parked: 'car' };

/**
 * One analysed event. `cast` is its actors; an actor's `subject` holds what
 * the analysis says of it beyond its path (a name, faces, where it was).
 */
function event(id, duration_ms, cast, { verdict, sensors, stored = 'share', key, ...extra } = {}) {
	const camera = id.split('-')[2];
	const cam = CAMERAS[camera];
	casts.set(id, cast);
	const tracks = [], subjects = [];
	const counts = { person: 0, vehicle: 0, animal: 0 };
	const numbers = { person: 0, vehicle: 0, animal: 0 };
	for (const a of cast) {
		const label = LABEL[a.shape];
		if (!label) continue;
		const still = a.keys.every((k) => k[1] === a.keys[0][1] && k[2] === a.keys[0][2]);
		const from = a.keys[0][0], to = a.keys.at(-1)[0];
		const cuts = [from, ...(a.gaps ?? []).flat(), to];
		const pieces = [];
		for (let i = 0; i < cuts.length; i += 2) {
			const points = [];
			for (let t = Math.ceil(cuts[i] / 250) * 250; t <= cuts[i + 1]; t += still ? 1000 : 250) points.push({ t, box: figure(camera, a, t).box, score: 0.9 });
			numbers[label] += 1;
			pieces.push({ id: `${label[0]}${numbers[label]}`, label, points, ...(label === 'person' ? {} : { type: TYPE[a.shape] }), ...(still ? { static: true } : {}) });
		}
		const said = a.subject ?? {};
		// Saved face pictures: the head of the figure at that moment.
		const faces = (said.faces ?? []).map((face, i) => {
			const [x0, y0, x1, y1] = figure(camera, a, face.t).box;
			const piece = pieces.findLast((p) => p.points[0].t <= face.t) ?? pieces[0];
			const head = (y1 - y0) * 0.2, half = (x1 - x0) * 0.3;
			const found = { file: `${piece.id}-${'abc'[i]}`, t: face.t, box: [q((x0 + x1) / 2 - half), q(y0), q((x0 + x1) / 2 + half), q(y0 + head)], score: 0.84, width: Math.round(half * 2 * cam.main[0]), sharpness: 0.7, frontal: 0.9, ...face };
			(piece.faces ??= []).push(found);
			return found.file;
		});
		const joins = pieces.slice(1).map((piece, i) => {
			const gap = piece.points[0].t - pieces[i].points.at(-1).t;
			const why = (a.why ?? [])[i] ?? `Hidden or missed for ${(gap / 1000).toFixed(1)} s; the ${label} reappears where it was heading, clothing colours alike 0.86`;
			return { from: pieces[i].id, to: piece.id, kind: 'gap', gap_ms: gap, strength: (a.strengths ?? [0.88, 0.71])[i] ?? 0.8, distance: 0.6, why };
		});
		if (!still) counts[label] += 1;
		const { faces: _, ...rest } = said;
		for (const piece of pieces) if (label === 'person' && rest.name && piece === pieces.at(-1)) Object.assign(piece, { name: rest.name, confidence: rest.confidence });
		subjects.push({
			id: `s${subjects.length + 1}`, label, type: TYPE[a.shape], tracks: pieces.map((p) => p.id), start: from, end: to,
			...(still ? { static: true } : {}), ...(label === 'person' ? { face_frames: 0, faces } : {}), ...rest, ...(joins.length ? { joins } : {})
		});
		tracks.push(...pieces);
	}
	const labels = Object.fromEntries(Object.entries(counts).filter(([, n]) => n));
	const shapes = SHAPES[camera];
	const first = subjects.find((s) => !s.static);
	const kinds = sensors ?? (first ? [first.label] : ['motion']);
	const moving = subjects.filter((s) => !s.static);
	// The small picture: the subject the verdict rests on, else a person before an animal before a vehicle.
	const shown = subjects.find((s) => s.id === verdict?.facts?.subject) ?? ['person', 'animal', 'vehicle'].map((label) => moving.find((s) => s.label === label)).find(Boolean);
	const v = id.replace(/\D/g, '').padEnd(16, '0').slice(0, 16);
	const wide = [480, Math.round((480 * cam.video[1]) / cam.video[0])];
	let thumbs = { v, wide, shows: 'wide' };
	stills.set(id, { t: key ?? Math.round(duration_ms / 2000) * 1000, crop: null });
	if (shown) {
		const t = key ?? Math.round((shown.start + shown.end) / 2000) * 1000;
		const box = figure(camera, cast.filter((a) => LABEL[a.shape])[subjects.indexOf(shown)], t).box;
		const crop = around(camera, box, shown.label);
		stills.set(id, { t, crop });
		thumbs = {
			v, wide, shows: 'subject', subject: shown.id, label: shown.label, why: verdict?.facts?.subject ? 'verdict' : 'first',
			box: [q((box[0] - crop[0]) / (crop[2] - crop[0])), q((box[1] - crop[1]) / (crop[3] - crop[1])), q((box[2] - crop[0]) / (crop[2] - crop[0])), q((box[3] - crop[1]) / (crop[3] - crop[1]))],
			wide_box: box
		};
	}
	const nothing = !moving.length;
	const { state = nothing && extra.has_video === false ? 'empty' : 'analysed', ...more } = extra;
	return {
		id, camera, version: '0.35.26', started_at: at(id), state, pre_roll_ms: 6000, duration_ms,
		labels, clear_labels: labels,
		trigger: { source: 'sensors', sensors: kinds.map((kind) => ({ entity: `binary_sensor.${camera}_${kind}`, kind, on: 6000, off: Math.max(7000, duration_ms - 15000) })) },
		closed: 'quiet', has_video: true, stored,
		video: { file: 'video.mp4', offset_ms: 0, size: cam.video, bytes: Math.round(duration_ms * 1150) },
		clear: { from: at(id), to: at(id, duration_ms), segments: [{ file: '0.mp4' }], dropped: 0, gaps: [] },
		analysis: {
			source: 'clear', size: cam.video, sample_ms: 200, frames: Math.round(duration_ms / 40), samples: Math.round(duration_ms / 200), detector_calls: Math.round(duration_ms / 220),
			detector: { model: 'detector-l', device: 'gpu', calls: Math.round(duration_ms / 220), seconds: q(duration_ms / 9000) }, tracks, subjects, seconds: q(duration_ms / 700),
			zones: { revision: REVISIONS[camera], updated_at: at(DRAWN[camera]), ...shapes }
		},
		...(verdict ? { verdict: { at: at(id, duration_ms + 70000), basis: 'facts', notes_revision: 3, ...verdict } } : {}),
		thumbs, night: lightOf(id) === 'night', ...more
	};
}

/** The 16:9 part of a camera's picture around a box, for a small picture. */
function around(camera, box, label) {
	const [W, H] = VIEWS[camera].size;
	const bw = (box[2] - box[0]) * W, bh = (box[3] - box[1]) * H;
	let ch = Math.max(label === 'person' ? bh / 0.7 : bh / 0.5, (bw / (label === 'person' ? 0.3 : 0.5)) * (9 / 16));
	ch = Math.min(Math.max(ch, H * 0.3), H);
	const cw = (ch * 16) / 9;
	const cx = ((box[0] + box[2]) / 2) * W, cy = ((box[1] + box[3]) / 2) * H - ch * 0.03;
	const x0 = Math.min(Math.max(cx - cw / 2, 0), W - cw), y0 = Math.min(Math.max(cy - ch / 2, 0), H - ch);
	return [q(x0 / W), q(y0 / H), q((x0 + cw) / W), q((y0 + ch) / H)];
}

const where = (summary, tags) => ({ zones: { stays: [], crossings: [], tags, summary } });
const facts = (camera, id, extra = {}) => ({
	camera: CAMERAS[camera].name, time: `${id.slice(9, 11)}:${id.slice(11, 13)}`, dark: lightOf(id) === 'night', zones: true, zones_revision: REVISIONS[camera],
	moving: 1, unexplained: [], recent: [], recent_names: false, visits: [], subjects: [], ...extra
});

// --- The paths people take -----------------------------------------------------

// Front porch: along the pavement, down the path, up the steps to the door.
const PAVEMENT = 0.4, NEAR_LANE = 0.368, FAR_LANE = 0.312;
const PATH = [[0.344, 0.415], [0.33, 0.52], [0.31, 0.62], [0.285, 0.74], [0.255, 0.835], [0.2, 0.872], [0.135, 0.89]];
const along = (points, from, to) => points.map(([x, y], i) => [Math.round(from + ((to - from) * i) / (points.length - 1)), x, y]);
const passing = (look, from, to, direction = 1, extra = {}) =>
	actor('car', look, direction > 0 ? [[from, -0.04, NEAR_LANE], [to, 1.04, NEAR_LANE]] : [[from, 1.04, FAR_LANE], [to, -0.04, FAR_LANE]], { subject: where('on the street the whole time', ['on_street']), ...extra });
const parked = () => actor('parked', 'blue', [[0, 0.776, 0.73], [600000, 0.776, 0.73]], { subject: where('on the driveway the whole time', ['on_driveway']) });
const kept = (cast, ms) => cast.map((a) => (a.shape === 'parked' || a.shape === 'parcel' ? { ...a, keys: a.keys.map((k) => [Math.min(k[0], ms), k[1], k[2]]) } : a));

const id = (day, time, camera) => `${day}-${time}-${camera}`;
const DELIVERY = id(TODAY, '185240', 'porch');
const HOME = id(TODAY, '175803', 'porch');
const CAT = id(TODAY, '193612', 'garden');
const VISIT_1 = id(TODAY, '190510', 'garden');
const VISIT_2 = id(TODAY, '190620', 'garden');
const VISIT_3 = id(TODAY, '190802', 'garden');
const NEIGHBOUR = id(TODAY, '130715', 'porch');
const NIGHT = id(TODAY, '032110', 'garden');
const BINS = id(TODAY, '152650', 'gate');
const RECORDING = id(TODAY, '194205', 'gate');

export const ids = { DELIVERY, HOME, CAT, VISIT_1, VISIT_2, VISIT_3, NEIGHBOUR, NIGHT, BINS, RECORDING };

const robin = { name: 'Robin', confidence: 0.962, face_frames: 64, face_usable: 18, face_result: 'identified' };
const mara = { name: 'Mara', confidence: 0.934, face_frames: 80, face_usable: 22, face_result: 'identified' };
const noFace = { face_frames: 22, face_usable: 0 };

function crafted() {
	const out = [];
	const add = (name, ms, cast, rest) => out.push(event(name, ms, kept(cast, ms), rest));

	// A parcel is left at the door at dusk.
	add(DELIVERY, 52000, [
		actor('van', 'van', [[1000, -0.07, NEAR_LANE], [6000, 0.385, NEAR_LANE], [40000, 0.385, NEAR_LANE], [47000, 1.08, NEAR_LANE]], { lights: true, subject: where('on the street the whole time', ['on_street']) }),
		actor('person', 'courier', [[8000, 0.378, 0.405], ...along(PATH, 9500, 21500), [24500, 0.135, 0.89], ...along(PATH.toReversed(), 25500, 36500).slice(1), [37500, 0.378, 0.405]], {
			carry: 22500,
			subject: {
				face_frames: 96, face_usable: 7, face_result: 'unknown_person', nearest_confidence: 0.27,
				faces: [{ t: 18500 }, { t: 20500, reason: 'best_sharpness' }],
				...where('on the street until 0:09, crossed onto the property at 0:09, at the door 0:21 to 0:26, left the property at 0:36, on the street from 0:36', ['at_door', 'on_property', 'crossed_onto', 'crossed_off'])
			}
		}),
		actor('parcel', '', [[22500, 0.1, 0.925], [600000, 0.1, 0.925]]),
		parked()
	], {
		key: 20000, sensors: ['vehicle', 'person'],
		verdict: {
			level: 'notable', by: 'model', stands: 'picture',
			reason: 'A person who was not recognised left a parcel at the door at 18:53 and went back to a truck on the street.',
			text: { level: 'notable', reason: 'A person who was not recognised came to the door at 18:53 and left again.', ms: 2400 },
			picture: {
				subject: 's2', t: 22000, from: 'clear', cut_ms: 1400, level: 'notable', reason: 'A parcel is left at the door and the person walks away.',
				seen: 'A person in an orange jacket and a cap puts a parcel down by the door and walks back to a white delivery truck.', shows: 'delivery', ms: 7900
			},
			facts: facts('porch', DELIVERY, { moving: 2, unexplained: ['s2'], subject: 's2' }), ms: 11700
		}
	});

	// Mara comes home on foot with the dog, behind the tree for a moment.
	const homeward = [[3000, 0.74, PAVEMENT], [17000, 0.35, PAVEMENT], ...along(PATH, 17500, 29500).slice(1), [33000, 0.135, 0.89]];
	add(HOME, 50000, [
		actor('person', 'mara', homeward, {
			gaps: [[8500, 13250], [22000, 22750]],
			why: ['Hidden for 4.8 s behind the tree; the person reappears 1.4 body lengths further along the pavement, clothing colours alike 0.88', 'The camera sent nothing for 0.8 s; the person reappears 0.3 body lengths away'],
			strengths: [0.81, 0.93],
			subject: { ...mara, faces: [{ t: 26000, match: 0.94 }, { t: 28000, match: 0.91, reason: 'best_sharpness' }], ...where('on the street until 0:17, crossed onto the property at 0:17, at the door from 0:29', ['at_door', 'on_property', 'crossed_onto']) }
		}),
		actor('dog', 'dog', homeward.map(([t, x, y]) => [t + 600, x + 0.012, Math.min(0.93, y + 0.03)]), {
			gaps: [[9000, 13750]],
			subject: { species: { name: 'dog', sure: 'high', source: 'detector', votes: { dog: 0.92, cat: 0.08 }, samples: 9, detector: 'dog', share: 0.92 }, ...where('on the street until 0:18, crossed onto the property at 0:18, at the door from 0:30', ['at_door', 'on_property', 'crossed_onto']) }
		}),
		passing('grey', 20000, 26000, -1),
		parked()
	], { key: 27000, verdict: { level: 'none', reason: 'Mara came home on foot with the dog.', by: 'rule:resident', facts: facts('porch', HOME, { subject: 's1' }) } });

	// The cat on the garden path at dusk.
	add(CAT, 34000, [
		actor('cat', 'cat', [[4000, 0.648, 0.37], [9000, 0.6, 0.5], [13000, 0.56, 0.62], [15500, 0.56, 0.62], [21000, 0.5, 0.78], [25000, 0.43, 0.9], [27000, 0.37, 0.985]], {
			subject: { species: { name: 'cat', sure: 'high', source: 'detector', votes: { cat: 0.95, dog: 0.05 }, samples: 12, detector: 'cat', share: 0.95 }, zones: { stays: [], crossings: [], tags: ['on_property'], summary: 'in “Garden path” the whole time' } }
		})
	], { key: 14000, stored: 'local', verdict: { level: 'none', reason: 'A cat walked down the garden path.', by: 'model', facts: facts('garden', CAT, { subject: 's1' }) } });

	// Robin in the garden with the dog: three events in a row, linked into one visit.
	const link = (to, gap_ms, strength, way) => ({ event: to, subject: 's1', gap_ms, strength, distance: 0.4, why: `Same place and clothing ${Math.round(gap_ms / 1000)} s ${way}`, who: 'person' });
	add(VISIT_1, 40000, [
		actor('person', 'robin', [[3000, 0.88, 0.93], [9000, 0.7, 0.8], [16000, 0.55, 0.66], [22000, 0.5, 0.6], [25000, 0.5, 0.6]], {
			subject: { ...robin, faces: [{ t: 6000, match: 0.96 }, { t: 10000, match: 0.93 }], continues_in: link(VISIT_2, 30000, 0.91, 'later'), ...where('at the door until 0:06, on the property from 0:06', ['at_door', 'on_property']) }
		})
	], { key: 12000, stored: 'local', verdict: { level: 'none', reason: 'Robin came out into the garden.', by: 'rule:resident', facts: facts('garden', VISIT_1, { subject: 's1' }) } });
	add(VISIT_2, 44000, [
		actor('person', 'robin', [[0, 0.5, 0.6], [5000, 0.5, 0.6], [14000, 0.36, 0.7], [20000, 0.3, 0.8], [26000, 0.3, 0.8], [34000, 0.46, 0.72], [38000, 0.5, 0.66]], {
			subject: {
				...noFace, carried: { name: 'Robin', event: VISIT_1, subject: 's1', direction: 'from', hops: 1, strength: 0.91, at: 0 },
				continues_from: { ...link(VISIT_1, 30000, 0.91, 'earlier'), name: 'Robin' }, continues_in: link(VISIT_3, 58000, 0.86, 'later'),
				...where('on the property the whole time', ['on_property'])
			}
		}),
		actor('dog', 'dog', [[6000, 0.72, 0.84], [11000, 0.62, 0.74], [15000, 0.5, 0.72], [19000, 0.4, 0.84], [24000, 0.36, 0.86], [30000, 0.44, 0.8], [36000, 0.56, 0.72]], {
			gaps: [[15500, 16750]], strengths: [0.66],
			why: ['Hidden or missed for 1.3 s; the animal reappears 0.7 body lengths away'],
			subject: { species: { name: 'dog', sure: 'high', source: 'detector+model', votes: { dog: 0.78, bear: 0.22 }, samples: 8, detector: 'bear', share: 0.78 }, ...where('on the property the whole time', ['on_property']) }
		})
	], { key: 21000, stored: 'local', verdict: { level: 'none', reason: 'Probably Robin with the dog in the garden.', by: 'model', facts: facts('garden', VISIT_2, { moving: 2, subject: 's1' }) } });
	add(VISIT_3, 36000, [
		actor('person', 'robin', [[0, 0.5, 0.66], [4000, 0.5, 0.66], [12000, 0.68, 0.8], [18000, 0.86, 0.92], [20000, 0.93, 0.95]], {
			subject: {
				...noFace, carried: { name: 'Robin', event: VISIT_1, subject: 's1', direction: 'from', hops: 2, strength: 0.86, at: 0 },
				continues_from: { ...link(VISIT_2, 58000, 0.86, 'earlier'), name: 'Robin' }, ...where('on the property until 0:17, at the door from 0:17', ['at_door', 'on_property'])
			}
		}),
		actor('dog', 'dog', [[1000, 0.56, 0.72], [9000, 0.7, 0.84], [15000, 0.88, 0.94]], { subject: { species: { name: 'dog', sure: 'high', source: 'detector', votes: { dog: 1 }, samples: 6, detector: 'dog', share: 1 }, ...where('on the property until 0:14, at the door from 0:14', ['at_door', 'on_property']) } })
	], { key: 10000, stored: 'local', verdict: { level: 'none', reason: 'Probably Robin went back indoors with the dog.', by: 'model', facts: facts('garden', VISIT_3, { moving: 2, subject: 's1' }) } });

	// A neighbour at the door at midday: the owner said what it should have been.
	add(NEIGHBOUR, 47000, [
		actor('person', 'neighbour', [[4000, 0.56, PAVEMENT], [10000, 0.35, PAVEMENT], ...along(PATH, 10500, 21000).slice(1), [26000, 0.135, 0.89], ...along(PATH.toReversed(), 27000, 36000).slice(1)], {
			subject: { face_frames: 70, face_usable: 5, face_result: 'unknown_person', nearest_confidence: 0.33, faces: [{ t: 19000 }], ...where('on the street until 0:10, crossed onto the property at 0:10, at the door 0:21 to 0:27, left the property at 0:36', ['at_door', 'on_property', 'crossed_onto', 'crossed_off']) }
		}),
		parked()
	], {
		key: 18000,
		verdict: { level: 'notable', reason: 'A person who was not recognised came to the door at 13:07 and left again.', by: 'model', facts: facts('porch', NEIGHBOUR, { unexplained: ['s1'], subject: 's1' }) },
		feedback: { right: false, should: 'none', level: 'notable', note: 'The neighbour, bringing the ladder back.', at: at(NEIGHBOUR, 5400000) }
	});

	// Somebody walks through the garden at night.
	add(NIGHT, 58000, [
		actor('person', 'hooded', [[5000, 0.99, 0.6], [14000, 0.78, 0.62], [24000, 0.56, 0.7], [34000, 0.36, 0.72], [42000, 0.18, 0.86]], {
			subject: { ...noFace, face_frames: 41, ...where('on the property the whole time', ['on_property']) }
		})
	], {
		key: 26000,
		verdict: {
			level: 'concern', by: 'model', stands: 'picture', reason: 'A person who was not recognised walked through the garden at 03:21 in the dark.',
			text: { level: 'concern', reason: 'An unidentified person was on the property in the dark.', ms: 2600 },
			picture: { subject: 's1', t: 26000, from: 'clear', cut_ms: 1800, level: 'concern', reason: 'A person crosses the garden.', seen: 'A person in a dark hooded jacket walks across the lawn towards the house.', shows: 'person', ms: 8800 },
			facts: facts('garden', NIGHT, { unexplained: ['s1'], subject: 's1' })
		},
		feedback: { right: true, note: '', at: at(NIGHT, 14400000) }
	});

	// Mara takes the bins out through the side gate.
	add(BINS, 39000, [
		actor('person', 'mara', [[4000, 0.56, 0.96], [12000, 0.52, 0.66], [17000, 0.5, 0.47], [20000, 0.5, 0.34], [23000, 0.4, 0.3]], {
			subject: { ...mara, confidence: 0.902, faces: [{ t: 7000, match: 0.9 }], ...where('on the property until 0:17, at the door 0:17 to 0:20, left the property at 0:19, on the street from 0:20', ['at_door', 'on_property', 'crossed_off']) }
		})
	], { key: 10000, verdict: { level: 'none', reason: 'Mara went out through the side gate.', by: 'rule:resident', facts: facts('gate', BINS, { subject: 's1' }) } });

	return out;
}

// --- The rest of two days, and the week before ----------------------------------

const street = (name, looks) => event(name, 21000 + looks.length * 3000, kept([...looks.map((look, i) => passing(look, 3000 + i * 4000, 9000 + i * 4000, i % 2 ? -1 : 1)), parked()], 30000), {
	sensors: ['vehicle'], verdict: { level: 'none', reason: 'Only vehicles passing on the street.', by: 'rule:street' }
});
const empty = (name) => event(name, 19000, name.endsWith('porch') ? kept([parked()], 19000) : [], {
	has_video: false, freed_bytes: 58 * 2 ** 20, sensors: ['motion'], verdict: { level: 'none', reason: 'Nothing moved in this event.', by: 'rule:empty' }
});
const leaves = (name, who, look) => event(name, 38000, kept([
	actor('person', look, [[3000, 0.135, 0.89], ...along(PATH.toReversed(), 4000, 15000).slice(1), [24000, 0.66, PAVEMENT]], {
		subject: { ...(who === 'Robin' ? robin : mara), faces: [{ t: 5000, match: 0.95 }], ...where('at the door until 0:04, left the property at 0:15, on the street from 0:15', ['at_door', 'on_property', 'crossed_off']) }
	}), parked()
], 38000), { key: 9000, verdict: { level: 'none', reason: `${who} left on foot.`, by: 'rule:resident' } });
const comes = (name, who, look) => event(name, 41000, kept([
	actor('person', look, [[3000, 0.1, PAVEMENT], [11000, 0.34, PAVEMENT], ...along(PATH, 11500, 23000).slice(1), [26000, 0.135, 0.89]], {
		subject: { ...(who === 'Robin' ? robin : mara), faces: [{ t: 19000, match: 0.95 }], ...where('on the street until 0:11, crossed onto the property at 0:11, at the door from 0:23', ['at_door', 'on_property', 'crossed_onto']) }
	}), parked()
], 41000), { key: 18000, verdict: { level: 'none', reason: `${who} came home on foot.`, by: 'rule:resident' } });
const cat = (name, flip) => event(name, 27000, [
	actor('cat', 'cat', flip ? [[4000, 0.92, 0.62], [12000, 0.62, 0.7], [18000, 0.3, 0.66]] : [[4000, 0.2, 0.7], [11000, 0.52, 0.62], [17000, 0.9, 0.7]], {
		subject: { species: { name: 'cat', sure: 'high', source: 'detector', votes: { cat: 1 }, samples: 8, detector: 'cat', share: 1 }, ...where('on the property the whole time', ['on_property']) }
	})
], { key: 11000, verdict: { level: 'none', reason: 'A cat crossed the garden.', by: 'model' } });
const caller = (name, look, reason) => event(name, 45000, kept([
	actor('person', look, [[4000, 0.6, PAVEMENT], [10500, 0.35, PAVEMENT], ...along(PATH, 11000, 21000).slice(1), [25000, 0.135, 0.89], ...along(PATH.toReversed(), 26000, 35000).slice(1)], {
		subject: { face_frames: 60, face_usable: 4, face_result: 'unknown_person', nearest_confidence: 0.3, faces: [{ t: 19000 }], ...where('crossed onto the property at 0:10, at the door 0:21 to 0:26, left the property at 0:35', ['at_door', 'on_property', 'crossed_onto', 'crossed_off']) }
	}), parked()
], 45000), { key: 18000, verdict: { level: 'notable', reason, by: 'model' } });
const lane = (name, who, look) => event(name, 33000, [
	actor('person', look, [[4000, 0.5, 0.33], [8000, 0.5, 0.47], [16000, 0.54, 0.94]], {
		subject: { ...(who === 'Robin' ? robin : mara), faces: [{ t: 12000, match: 0.93 }], ...where('at the door until 0:08, on the property from 0:08', ['at_door', 'on_property', 'crossed_onto']) }
	})
], { key: 12000, verdict: { level: 'none', reason: `${who} came in through the side gate.`, by: 'rule:resident' } });

function rest() {
	const out = [
		street(id(TODAY, '173144', 'porch'), ['red']), street(id(TODAY, '171209', 'porch'), ['grey', 'white']), empty(id(TODAY, '164021', 'porch')),
		street(id(TODAY, '114016', 'porch'), ['green']), leaves(id(TODAY, '091430', 'porch'), 'Robin', 'robin'), empty(id(TODAY, '083102', 'garden')),
		cat(id(TODAY, '070548', 'garden'), false),
		// Yesterday.
		street(id(YESTERDAY, '221502', 'porch'), ['white']), street(id(YESTERDAY, '213340', 'porch'), ['red', 'grey']), street(id(YESTERDAY, '210119', 'porch'), ['black']),
		lane(id(YESTERDAY, '192230', 'gate'), 'Mara', 'mara'), comes(id(YESTERDAY, '180645', 'porch'), 'Robin', 'robin'),
		caller(id(YESTERDAY, '161958', 'porch'), 'visitor', 'A person who was not recognised came to the door at 16:20 and left again.'),
		street(id(YESTERDAY, '143011', 'porch'), ['blue']), empty(id(YESTERDAY, '131207', 'gate')), cat(id(YESTERDAY, '112933', 'garden'), true),
		leaves(id(YESTERDAY, '084410', 'porch'), 'Mara', 'mara'), street(id(YESTERDAY, '073526', 'porch'), ['grey'])
	];
	// The week before: mostly traffic and nothing, a resident now and then.
	let seed = 11;
	const next = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
	for (let day = 16; day >= 12; day -= 1) {
		let minute = 22 * 60 + 50;
		for (let i = 0; minute > 5 * 60; i += 1) {
			minute -= Math.round(18 + next() * 55);
			const time = `${String(Math.floor(minute / 60)).padStart(2, '0')}${String(minute % 60).padStart(2, '0')}${String(Math.floor(next() * 60)).padStart(2, '0')}`;
			const roll = next();
			const name = (camera) => id(`202609${day}`, time, camera);
			if (roll < 0.5) out.push(street(name('porch'), [['red', 'grey', 'white', 'green', 'black'][i % 5], ...(i % 3 ? [] : ['blue'])]));
			else if (roll < 0.66) out.push(empty(name(i % 2 ? 'porch' : 'garden')));
			else if (roll < 0.76) out.push(cat(name('garden'), i % 2 === 0));
			else if (roll < 0.86) out.push((minute < 12 * 60 ? leaves : comes)(name('porch'), i % 2 ? 'Robin' : 'Mara', i % 2 ? 'robin' : 'mara'));
			else if (roll < 0.93) out.push(lane(name('gate'), i % 2 ? 'Mara' : 'Robin', i % 2 ? 'mara' : 'robin'));
			else if (roll < 0.97) out.push(caller(name('porch'), i % 2 ? 'visitor' : 'neighbour', `A person who was not recognised came to the door at ${time.slice(0, 2)}:${time.slice(2, 4)} and left again.`));
			else out.push(street(name('porch'), ['white']));
		}
	}
	return out;
}

/** Every stored event, newest first. */
export const events = [...crafted(), ...rest()].toSorted((a, b) => (a.id < b.id ? 1 : -1));

/** The event that is being recorded while the Live view is looked at. */
export const recording = () => {
	casts.set(RECORDING, LIVE.gate);
	return { ...event(RECORDING, 25000, LIVE.gate, {}), state: 'recording', has_video: false, closed: null, analysis: undefined, video: undefined, verdict: undefined, thumbs: null, labels: { person: 1 } };
};

// What the cameras see right now, for the Live view and the Zones editor.
const LIVE = {
	porch: [parked()],
	garden: [actor('cat', 'cat', [[0, 0.56, 0.62], [600000, 0.56, 0.62]])],
	gate: [actor('person', 'robin', [[0, 0.5, 0.33], [9000, 0.5, 0.47], [25000, 0.55, 0.9]])]
};
/** The figures in a camera's newest picture; `busy` is with somebody at the side gate. */
export const liveFigures = (camera, busy = false) => (camera === 'gate' && !busy ? [] : LIVE[camera].map((a) => figure(camera, a, 14000)).filter(Boolean));

// Which place names a row, most telling first, as the worker orders them.
const TAG_ORDER = ['at_door', 'on_property', 'on_driveway', 'crossed_onto', 'crossed_off', 'on_street'];

/** The list row the worker makes of an event: counts and the small pictures instead of the report. */
export function row(detail) {
	const { fluent, clear, analysis: report, verdict, thumbs, ...kept } = detail;
	const names = [...new Set((report?.subjects ?? []).map((s) => s.name).filter(Boolean))];
	const brief = verdict && {
		at: verdict.at, by: verdict.by, level: verdict.level, reason: verdict.reason,
		...(verdict.error ? { error: verdict.error } : {}), ...(verdict.stands === 'picture' ? { pictures: true, seen: verdict.picture.seen } : {})
	};
	const linked = {};
	for (const subject of report?.subjects ?? []) {
		if (subject.continues_from?.event) linked.previous ??= subject.continues_from.event;
		if (subject.continues_in?.event) linked.next ??= subject.continues_in.event;
	}
	return {
		...kept, ...(brief ? { verdict: brief } : {}), names, ...(thumbs ? { thumbs } : {}), ...(Object.keys(linked).length ? { linked } : {}),
		...(report ? {
			tracks: report.subjects.filter((s) => !s.static).length, faces: report.tracks.reduce((sum, t) => sum + (t.faces?.length ?? 0), 0),
			zones: { ignored: 0, revision: report.zones.revision, tags: TAG_ORDER.filter((tag) => report.subjects.some((s) => !s.static && s.zones?.tags.includes(tag))) }
		} : {}),
		bytes: detail.has_video ? detail.video?.bytes ?? 24_000_000 : 180_000, available: true
	};
}

// --- The worker's state ----------------------------------------------------------

export const zones = Object.fromEntries(Object.keys(CAMERAS).map((camera) => [camera, {
	camera, revision: REVISIONS[camera], updated_at: at(DRAWN[camera]), ...SHAPES[camera], kinds: KINDS, line_kinds: ['boundary', 'doorway', 'passage'], words: wording,
	events: events.filter((e) => e.camera === camera).length
}]));

const sensorsOf = (camera, on = []) => Object.fromEntries(['motion', 'person', 'vehicle', 'animal'].map((kind) => [kind, { entity: `binary_sensor.${camera}_${kind}`, state: on.includes(kind) ? 'on' : 'off' }]));
const cameraHealth = (camera, extra = {}) => {
	const cam = CAMERAS[camera];
	return {
		id: camera, name: cam.name, model: 'Panoramic', healthy: true, picture: true, trigger: 'sensors', event: null, sensors: sensorsOf(camera),
		rules: [], counts: { pictures: 41200, events: events.filter((e) => e.camera === camera).length, restarts: 0 }, errors: [],
		sub: { size: cam.sub, epoch: 1, counts: { opens: 1, received: 301000 } },
		main: { size: cam.main, epoch: 1, counts: { opens: 1, received: 3010000, parameters: 1, retimed: 0 }, ring: { seconds: 59.4, mib: 212.6, packets: 1790, counts: { missing_key: 0, jitter: 0, expired: 0 } } },
		...extra
	};
};

/** The worker's /health. `busy` is the Live view's moment: the side gate is recording. */
export const health = (busy = false) => ({
	version: '0.35.26', uptime_s: 412000, healthy: true,
	home_assistant: { configured: true, connected: true, down_s: 0, fallback_after_s: 300, fallback: false, sensors: 12, changes: 2840, connects: 1, last_error: null },
	cameras: [
		cameraHealth('porch', { rules: [{ entity: 'binary_sensor.porch_line_1', state: 'off' }] }),
		cameraHealth('garden', { sensors: sensorsOf('garden', ['motion', 'animal']) }),
		cameraHealth('gate', busy ? { event: RECORDING, sensors: sensorsOf('gate', ['motion', 'person']) } : {})
	],
	event: busy ? RECORDING : null, analysing: null, queued: 0, counts: { verdict_judged: 31, verdict_unchanged: 12 }, quiet_ms: 15000,
	retag: { running: false },
	verdict: {
		enabled: true, pictures: true, model: 'local-assistant', queued: 0, unanswered: 0,
		job: { running: false, camera: null, force: true, notes_revision: 3, started_at: at(DELIVERY, -86400000), total: events.length, done: events.length, seconds: 96.4, ruled: 0, judged: events.length, finished_at: at(DELIVERY, -86300000) }
	},
	archive: { enabled: true, mounted: true, available: true, archiving: null, waiting: 0, last_archived_at: home(DELIVERY, 240000), last_event: DELIVERY, last_error: null,
		local_gb: 1.8, local_max_gb: 50, share_gb: 412.6, share_max_gb: 1800, share_events: events.length - 4, share_free_gb: 3310 }
});

export const notes = {
	revision: 3, updated_at: at('20260914-203000-porch'), max: 2000, enabled: true, camera_ids: Object.keys(CAMERAS),
	global: 'Two adults live here, Robin and Mara, with a dog. Parcels are left at the front door most weekdays. Nobody is expected in the garden at night.',
	cameras: { porch: 'The blue car on the driveway is ours.', garden: 'A ginger cat from next door comes through most evenings. That is fine.', gate: 'The bins go out through the side gate on Thursday evenings.' }
};

const offer = (device, name, added, extra = {}) => ({
	device, name, model: 'Panoramic', usable: true, reason: null, added, extra: [],
	sensors: Object.fromEntries(['motion', 'person', 'vehicle', 'animal'].map((kind) => [kind, `binary_sensor.${device.replace('dev-', '')}_${kind}`])), ...extra
});
export const available = [
	offer('dev-porch', 'Front porch', 'porch'), offer('dev-garden', 'Garden', 'garden'), offer('dev-gate', 'Side gate', 'gate'), offer('dev-garage', 'Garage', null),
	offer('dev-hall', 'Hallway', null, { model: 'Indoor', usable: false, reason: 'no person, vehicle or animal sensor', sensors: {} })
];

export const people = [{ id: 'person-robin', name: 'Robin' }, { id: 'person-mara', name: 'Mara' }];

// `now` is when the harness says an event was deleted. It writes that time eight
// hours behind UTC and this home is seven behind, so it gets an hour more.
/** What tests/cameras-harness.js takes to serve this household: `cameraService(page, service())`. */
export function service({ busy = false } = {}) {
	const all = structuredClone(busy ? [recording(), ...events] : events);
	return { events: all, health: structuredClone(health(busy)), zones: structuredClone(zones), notes: structuredClone(notes), available: structuredClone(available), people: structuredClone(people), now: NOW + 3600000, row };
}
