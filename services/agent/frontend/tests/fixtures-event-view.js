// More invented events for the event view's tests, added to those of
// fixtures-cameras.js: a visit of three linked events on the back yard
// camera, and an event from a camera with a taller picture (8:3) that has a
// still car, a subject in an ignore area and an animal whose species is not
// settled. Nobody real: no names, faces, frames or addresses of any household.
import { at, events as base, health as baseHealth, ids as baseIds, zones as baseZones } from './fixtures-cameras.js';

const YARD_LAST = '20270111-174530-yard'; // the third event of the visit that starts at 17:42
const TALL = '20270111-150500-side'; // an 8:3 picture
const WRONG = '20270110-221000-yard'; // a concern the owner answered "wrong"

export const ids = { ...baseIds, YARD_LAST, TALL, WRONG };

const mix = (a, b, k) => a.map((v, i) => Math.round((v + (b[i] - v) * k) * 10000) / 10000);
function track(id, label, start, end, from, to, extra = {}) {
	const points = [];
	for (let t = start; t <= end; t += 500) points.push({ t, box: mix(from, to, (t - start) / Math.max(1, end - start)), score: 0.9 });
	return { id, label, points, ...extra };
}

function event(id, duration_ms, size, extra = {}) {
	const camera = id.split('-')[2];
	return {
		id, camera, version: '0.35.26', started_at: at(id), state: 'analysed', pre_roll_ms: 5000, duration_ms,
		labels: {}, trigger: { source: 'sensors', sensors: [{ entity: `binary_sensor.${camera}_person`, kind: 'person', on: 5000, off: duration_ms - 15000 }] },
		closed: 'quiet', has_video: true, stored: 'local',
		video: { file: 'video.mp4', offset_ms: 0, size, bytes: 18_000_000 },
		clear: { from: at(id), to: at(id, duration_ms), segments: [{ file: '0.mp4' }], dropped: 0, gaps: [] },
		...extra
	};
}
const analysis = (size, tracks, subjects, extra = {}) => ({
	source: 'clear', size, sample_ms: 200, frames: 180, samples: 90, detector_calls: 80,
	detector: { model: 'detector-s', device: 'gpu', calls: 80, seconds: 2.6 }, tracks, subjects, seconds: 5.2, ...extra
});

const sideShapes = {
	areas: [
		{ id: 'b1path00', name: 'Side path', kind: 'property', points: [[0.2, 0.4], [0.8, 0.4], [0.8, 1], [0.2, 1]] },
		{ id: 'b2hedge0', name: 'Hedge', kind: 'ignore', points: [[0.84, 0.1], [1, 0.1], [1, 0.5], [0.84, 0.5]] }
	],
	lines: []
};
export const sideZones = { camera: 'side', revision: 1, updated_at: at('20270108-090000-side'), ...sideShapes, kinds: ['property', 'street', 'driveway', 'door', 'other', 'ignore'], events: 1 };

// The second event of the visit now also continues in a third.
const linked = structuredClone(base);
const next = linked.find((e) => e.id === baseIds.YARD_NEXT);
next.analysis.subjects[0].continues_in = { event: YARD_LAST, subject: 's1', gap_ms: 54000, strength: 0.84, distance: 0.5, why: 'Same place and clothing 54 s later', who: 'person' };

const added = [
	event(YARD_LAST, 30000, [3840, 1080], {
		labels: { person: 1 }, clear_labels: { person: 1 },
		analysis: analysis([3840, 1080],
			[track('p1', 'person', 0, 3000, [0.3, 0.3, 0.36, 0.8], [0.1, 0.3, 0.16, 0.8], { face_frames: 6, face_usable: 0, faces: [] })],
			[{ id: 's1', label: 'person', type: 'person', tracks: ['p1'], start: 0, end: 3000, face_frames: 6, face_usable: 0, faces: [],
				carried: { name: 'Resident A', event: baseIds.YARD_FIRST, subject: 's1', direction: 'from', hops: 2, strength: 0.84, at: 0 },
				continues_from: { event: baseIds.YARD_NEXT, subject: 's1', gap_ms: 54000, strength: 0.84, distance: 0.5, why: 'Same place and clothing 54 s earlier', who: 'person', name: 'Resident A' } }]
		),
		verdict: { level: 'none', reason: 'Probably Resident A went back indoors from the back yard.', by: 'model', at: at(YARD_LAST, 50000), basis: 'facts', notes_revision: 2 }
	}),
	event(TALL, 42000, [3840, 1440], {
		labels: { person: 1, animal: 1 }, clear_labels: { person: 1, animal: 1, vehicle: 1 },
		analysis: analysis([3840, 1440],
			[
				track('p1', 'person', 500, 3500, [0.24, 0.5, 0.29, 0.92], [0.7, 0.44, 0.75, 0.86], { face_frames: 0 }),
				track('a1', 'animal', 1000, 3000, [0.4, 0.8, 0.46, 0.9], [0.52, 0.7, 0.58, 0.8], { type: 'cat' }),
				track('c1', 'vehicle', 0, 4000, [0.05, 0.2, 0.2, 0.42], [0.05, 0.2, 0.2, 0.42], { static: true, type: 'car' }),
				track('h1', 'animal', 0, 2000, [0.88, 0.2, 0.93, 0.32], [0.9, 0.24, 0.95, 0.36], { type: 'bird' })
			],
			[
				{ id: 's1', label: 'person', type: 'person', tracks: ['p1'], start: 500, end: 3500, face_frames: 0, faces: [],
					zones: { stays: [], crossings: [], tags: ['on_property'], summary: 'on the side path from 0:00 to 0:03' } },
				{ id: 's2', label: 'animal', type: 'cat', tracks: ['a1'], start: 1000, end: 3000,
					species: { name: 'cat', sure: 'low', source: 'model', votes: { cat: 0.5, dog: 0.5 }, samples: 4, detector: 'dog', share: 0.5 },
					zones: { stays: [], crossings: [], tags: ['on_property'], summary: 'on the side path the whole time' } },
				{ id: 's3', label: 'vehicle', type: 'car', tracks: ['c1'], static: true, start: 0, end: 4000 },
				{ id: 's4', label: 'animal', type: 'bird', tracks: ['h1'], start: 0, end: 2000, ignored: true,
					zones: { stays: [], crossings: [], tags: [], summary: 'in the Hedge the whole time' } }
			],
			{ zones: { revision: 1, updated_at: sideZones.updated_at, ...sideShapes } }
		),
		verdict: { level: 'notable', reason: 'A person who could not be recognised walked along the side path at 15:05.', by: 'model', at: at(TALL, 70000), basis: 'facts', notes_revision: 2,
			facts: { camera: 'Side gate', time: '15:05', dark: false, zones: true, zones_revision: 1, moving: 2, unexplained: ['s1'], subject: 's1' },
			picture: { subject: 's1', error: 'the picture could not be read' } }
	}),
	event(WRONG, 33000, [3840, 1080], {
		labels: { animal: 1 }, clear_labels: { animal: 1 }, stored: 'share',
		analysis: analysis([3840, 1080],
			[track('a1', 'animal', 0, 3000, [0.2, 0.6, 0.27, 0.72], [0.6, 0.6, 0.67, 0.72], { type: 'cat' })],
			[{ id: 's1', label: 'animal', type: 'cat', tracks: ['a1'], start: 0, end: 3000,
				species: { name: null, sure: 'low', source: 'model', votes: {}, samples: 3, detector: 'cat', model: { answer: 'none' } } }]
		),
		verdict: { level: 'concern', reason: 'Something moved through the back yard at 22:10 in the dark.', by: 'model', at: at(WRONG, 60000), basis: 'facts', notes_revision: 2,
			facts: { camera: 'Back yard', time: '22:10', dark: true, zones: false, moving: 1, subject: 's1' } },
		feedback: { right: false, note: 'Only the cat from next door.', at: at(WRONG, 3600000) }
	})
];

export const events = [...linked, ...added].toSorted((a, b) => (a.id < b.id ? 1 : -1));

// The third camera, with its taller picture.
export const health = structuredClone(baseHealth);
health.cameras.push({ ...structuredClone(health.cameras[1]), id: 'side', name: 'Side gate', main: { ...health.cameras[1].main, size: [3840, 1440] }, sub: { ...health.cameras[1].sub, size: [640, 240] } });

/** What cameraService() takes to serve these: `cameraService(page, service())`. */
export const service = () => ({ events: structuredClone(events), health: structuredClone(health), zones: structuredClone({ ...baseZones, side: sideZones }) });
