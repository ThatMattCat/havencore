// The demo household's face events and profiles, for the People pages, in
// the shape of the face service's answers (see tests/people-harness.js).
// Every "face" is a figure of scenes.js: a drawn head, nobody's photograph.
import { ignored, named, profile, uuid } from '../people-harness.js';
import { boxAt } from './scenes.js';
import { NOW } from './world.js';

export const people = [
	profile(0, 'Robin', 'resident', 6), profile(1, 'Mara', 'resident', 5), profile(2, 'Jo', 'guest', 2)
];
const [robin, mara, jo] = people;

// Where a figure stands for its snapshot: [camera, look, x, y].
const POSES = {
	robin: ['porch', 'robin', 0.26, 0.84], mara: ['porch', 'mara', 0.28, 0.8], jo: ['gate', 'neighbour', 0.5, 0.8],
	courier: ['porch', 'courier', 0.25, 0.84], visitor: ['porch', 'visitor', 0.29, 0.76], hooded: ['garden', 'hooded', 0.5, 0.72],
	garden: ['garden', 'robin', 0.42, 0.78], gate: ['gate', 'mara', 0.52, 0.84], stranger: ['gate', 'visitor', 0.5, 0.74]
};

// One face event: minutes ago, who the picture shows, and what the service made of it.
const SEEN = [
	[12, 'gate', named(mara, { confidence: 0.91 })], [37, 'garden', named(robin, { confidence: 0.96 })],
	[50, 'courier', {}], [51, 'courier', { quality_score: 0.58 }], [104, 'mara', named(mara, { confidence: 0.93 })],
	[136, 'stranger', { review_state: 'pending' }], [255, 'jo', named(jo, { confidence: 0.74, review_state: 'confirmed' })],
	[396, 'visitor', {}], [397, 'visitor', { quality_score: 0.62 }], [628, 'robin', named(robin, { confidence: 0.95 })],
	[980, 'hooded', { outcome: 'no_face', quality_reason: 'not_detected', quality_score: 0, review_eligible: false }],
	[1180, 'gate', named(mara, { confidence: 0.9 })], [1535, 'robin', named(robin, { confidence: 0.97 })],
	[1642, 'visitor', ignored(1)], [1890, 'stranger', { outcome: 'uncertain', quality_score: 0.41 }], [2110, 'mara', named(mara, { confidence: 0.88 })],
	[2400, 'courier', ignored(2)], [2660, 'garden', named(robin, { confidence: 0.94 })], [2990, 'jo', named(jo, { confidence: 0.71 })],
	[3300, 'visitor', {}], [3605, 'mara', named(mara, { confidence: 0.92 })], [4100, 'courier', ignored(3)]
];

const shown = new Map(); // event id -> the pose its snapshot shows

/** The face events, newest first, for faceService(). */
export const faces = SEEN.map(([minutes, pose, extra], i) => {
	const id = uuid(i + 1);
	shown.set(id, { pose, minutes });
	return {
		id, revision: 0, camera: `camera.${POSES[pose][0]}`, captured_at: new Date(NOW - minutes * 60000).toISOString(), person_id: null, person_name: null,
		confidence: null, quality_score: 0.7 + ((i * 7) % 20) / 100, outcome: 'unknown', quality_reason: 'passed_quality_floor',
		review_state: 'auto', snapshot_available: true, review_eligible: true, embedding_contributed: false, age: null, sex: null, ...extra
	};
});

function scene(pose, light, tight) {
	const [camera, look, x, y] = POSES[pose];
	const box = boxAt(camera, 'person', x, y);
	const [W, H] = camera === 'porch' ? [3200, 900] : [2400, 900];
	// A square around the head and shoulders, or a wider one around the upper body.
	const side = (box[3] - box[1]) * H * (tight ? 0.42 : 0.95);
	const cx = ((box[0] + box[2]) / 2) * W, top = box[1] * H - side * (tight ? 0.16 : 0.12);
	const x0 = Math.min(Math.max(cx - side / 2, 0), W - side), y0 = Math.min(Math.max(top, 0), H - side);
	return { camera, light, actors: [{ kind: 'person', box, look, facing: 1, phase: 0 }], crop: [x0 / W, y0 / H, (x0 + side) / W, (y0 + side) / H], width: tight ? 240 : 360 };
}

/** What a face event's snapshot shows: a camera, a light and a figure for studio.picture. */
export function faceScene(id) {
	const found = shown.get(id);
	if (!found) return null;
	const hour = new Date(NOW - found.minutes * 60000 - 7 * 3600000).getUTCHours();
	return scene(found.pose, hour < 6 || hour >= 21 ? 'night' : hour >= 18 || hour < 7 ? 'dusk' : 'day', false);
}

/** A profile's reference photo: that resident's figure, close. */
export function photoScene(id) {
	const owner = people.find((person) => person.images.some((image) => image.id === id));
	if (!owner) return null;
	const n = owner.images.findIndex((image) => image.id === id);
	const pose = owner === robin ? ['robin', 'garden'][n % 2] : owner === mara ? ['mara', 'gate'][n % 2] : 'jo';
	return scene(pose, n % 3 === 2 ? 'dusk' : 'day', true);
}
