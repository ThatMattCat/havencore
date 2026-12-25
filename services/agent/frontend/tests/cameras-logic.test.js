// The Cameras pages' plain modules: times on the home's clock, subjects and
// the box between two analysed samples. Invented data only. The list and the
// address are in cameras-list-logic.test.js.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ApiError, whyNot } from '../src/lib/cameras/api.js';
import { cameraOf, clockOf, homeOffset, isEmpty, joinWord, levelOf, opener, when } from '../src/lib/cameras/format.js';
import { boxAt } from '../src/lib/cameras/overlay.js';
import { faceNote, gapStart, seconds, shownSubjects, speciesNote, startOf, subjectsOf, titleOf } from '../src/lib/cameras/subjects.js';
import { cameraFixtures, ids } from './fixtures-cameras.js';

const detail = id => cameraFixtures['/camera-events/events/' + id];

test('an event\'s times are on the home\'s clock, whatever the browser\'s zone', () => {
	const night = {id: '20270112-032110-porch', started_at: '2027-01-12T11:21:10+00:00'};
	assert.equal(homeOffset(night), -8 * 3600000);
	assert.equal(when(night.started_at, night), 'Jan 12, 3:21:10 AM');
	assert.equal(when('2027-01-12T11:26:14.200+00:00', night), 'Jan 12, 3:26:14 AM');
	// Summer time and a half-hour zone come out of the same two fields.
	assert.equal(when('2027-07-04T19:00:05+00:00', {id: '20270704-120005-yard', started_at: '2027-07-04T19:00:05+00:00'}), 'Jul 4, 12:00:05 PM');
	assert.equal(homeOffset({id: '20270112-165110-porch', started_at: '2027-01-12T11:21:10+00:00'}), 5.5 * 3600000);
	// The id's clock is whole seconds and the start is not: the offset is still exact.
	assert.equal(homeOffset({id: '20270112-032110-porch', started_at: '2027-01-12T11:21:10.940+00:00'}), -8 * 3600000);
	assert.equal(when('not a time', night), '');
	assert.equal(clockOf('20270111-174400-yard'), '17:44:00');
	assert.equal(cameraOf('20270111-174400-back_yard_left'), 'back_yard_left');
	assert.equal(cameraOf('nonsense'), '');
});

test('words for verdicts, joins, openers and empty events', () => {
	assert.equal(levelOf(null), '');
	assert.equal(levelOf({error: 'no answer'}), 'unknown');
	assert.equal(levelOf({level: 'notable'}), 'notable');
	assert.deepEqual([0.9, 0.7, 0.4].map(joinWord), ['strong', 'fair', 'weak']);
	assert.equal(opener({trigger: {source: 'manual'}}), '“Record now”');
	assert.equal(opener({pre_roll_ms: 5000, trigger: {source: 'sensors', sensors: [{kind: 'person', on: 5000}, {kind: 'motion', on: 4000}, {kind: 'vehicle', on: 9000}]}}), "the camera's person sensor");
	assert.equal(opener({pre_roll_ms: 5000, trigger: {source: 'sensors', sensors: [{kind: 'motion', on: 4000}]}}), "the camera's own sensor");
	assert.ok(isEmpty({state: 'empty'}));
	assert.ok(isEmpty({state: 'analysed', tracks: 0, faces: 0, names: []}));
	assert.ok(!isEmpty({state: 'analysed', tracks: 2}));
	assert.ok(!isEmpty({state: 'recording'}));
});

test('subjects gather their track pieces and faces', () => {
	const subjects = subjectsOf(detail(ids.ARRIVAL).analysis);
	const person = subjects.find(s => s.name === 'Resident A');
	assert.equal(person.rows.length, 3);
	assert.deepEqual(person.faces.map(f => f.file), ['p3-a', 'p3-b']);
	assert.ok(person.faces[0].score, 'the face keeps its scores');
	assert.equal(titleOf(person), 'Resident A');
	assert.ok(seconds(person) > 0);
	assert.equal(startOf(person), person.rows[0].points[0].t);
	assert.equal(gapStart(person, person.joins[0]), person.rows[0].points.at(-1).t - 2000);
	assert.match(faceNote(person), /best 2 of 22 usable faces from 80 frames$/);
	const dog = subjectsOf(detail(ids.YARD_NEXT).analysis).find(s => s.label === 'animal');
	assert.equal(titleOf(dog), 'dog');
	assert.equal(speciesNote(dog), ' · species high confidence, by the detector and the chat model (the detector said bear)');
	// Still objects and those in an ignore area are shown only on request.
	const mixed = [{id: 'a'}, {id: 'b', static: true}, {id: 'c', ignored: true}];
	assert.deepEqual(shownSubjects(mixed).map(s => s.id), ['a']);
	assert.deepEqual(shownSubjects(mixed, {still: true, ignored: true}).map(s => s.id), ['a', 'b', 'c']);
	// A report from before tracks were grouped: one subject per track.
	const old = subjectsOf({tracks: [{id: 't1', label: 'person', points: [], face: true}]});
	assert.deepEqual(old[0].faces, [{file: 't1'}]);
	assert.equal(seconds(old[0]), 0);
	assert.equal(startOf(old[0]), undefined);
	assert.equal(gapStart(old[0], {from: 't1'}), undefined);
	assert.deepEqual(subjectsOf(null), []);
});

test('a box is drawn between two close samples and not across a gap', () => {
	const points = [{t: 0, box: [0, 0, 0.2, 0.2]}, {t: 500, box: [0.2, 0, 0.4, 0.2]}, {t: 5000, box: [0.8, 0, 1, 0.2]}];
	assert.deepEqual(boxAt(points, 250).map(v => Math.round(v * 100) / 100), [0.1, 0, 0.3, 0.2]);
	assert.deepEqual(boxAt(points, 800), [0.2, 0, 0.4, 0.2]);
	assert.equal(boxAt(points, 2500), null);
	assert.equal(boxAt(points, -10), null);
	assert.deepEqual(boxAt(points, 5200), [0.8, 0, 1, 0.2]);
	assert.equal(boxAt([], 0), null);
	// One track's samples can be up to 1.5 s apart (a subject standing still): the box stays on.
	const slow = [{t: 0, box: [0, 0, 0.2, 0.2]}, {t: 1400, box: [0.14, 0, 0.34, 0.2]}, {t: 3000, box: [0.5, 0, 0.7, 0.2]}];
	assert.deepEqual(boxAt(slow, 700).map(v => Math.round(v * 100) / 100), [0.07, 0, 0.27, 0.2]);
	assert.equal(boxAt(slow, 2400), null, 'further apart than the worker lets one track be');
});

test('a refused event says why in words', () => {
	assert.match(whyNot(new ApiError('gone', 404)), /no longer exists/);
	assert.match(whyNot(new ApiError('away', 503)), /stored on the share, which is unavailable/);
	assert.match(whyNot(new ApiError('x', 0)), /could not be read/);
});
