// Live and Settings without a browser: a camera's state in a pill, its
// sensors, the shape of the grid, and storage in words. Invented data only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
	ageWords, cameraState, clockOfIso, detectorWords, elapsed, fill, pictureRatio, ruleWords, sensorWords, sensorsOf, shapeOf,
	storageOf, wholeRows
} from '../src/lib/cameras/live.js';
import { health } from './fixtures-cameras.js';

const [porch, yard] = health.cameras;
const cam = (id, size, extra = {}) => ({...structuredClone(yard), id, name: id, sub: {size}, ...extra});

test('a camera is not answering, recording or watching, and a recording says how long', () => {
	assert.deepEqual(cameraState(yard), {tone: 'ok', text: 'Watching'});
	assert.deepEqual(cameraState({...yard, healthy: false}), {tone: 'bad', text: 'Not answering'});
	assert.deepEqual(cameraState(yard, {answering: false}), {tone: 'bad', text: 'Not answering'}, 'the worker itself is silent');
	assert.deepEqual(cameraState(porch), {tone: 'live', text: 'Recording'}, 'the start is not known');
	assert.deepEqual(cameraState(porch, {since: 1000, now: 38400}), {tone: 'live', text: 'Recording · 0:37'});
	assert.equal(cameraState(porch, {since: 0, now: 754000}).text, 'Recording · 12:34');
	// A start in the future, or hours back, is two clocks that disagree.
	assert.equal(cameraState(porch, {since: 5000, now: 1000}).text, 'Recording');
	assert.equal(cameraState(porch, {since: 0, now: 4 * 3600000}).text, 'Recording');
	assert.equal(cameraState({...porch, healthy: false}, {since: 0, now: 1000}).text, 'Not answering');
	assert.equal(elapsed(-5), '0:00');
	assert.equal(elapsed(61999), '1:01');
});

test('the sensors a camera has, which are on, and what opens its events', () => {
	assert.deepEqual(sensorsOf(porch).map(sensor => sensor.text), ['person on', 'vehicle', 'animal', 'motion on']);
	assert.deepEqual(sensorsOf(porch).map(sensor => sensor.on), [true, false, false, true]);
	assert.equal(sensorsOf(porch)[0].entity, 'binary_sensor.porch_person');
	const away = {...yard, sensors: {person: {entity: 'binary_sensor.x', state: 'unavailable'}}};
	assert.deepEqual(sensorsOf(away), [{kind: 'person', entity: 'binary_sensor.x', on: false, away: true, text: 'person unavailable'}]);
	assert.deepEqual(sensorsOf({}), []);
	assert.equal(sensorWords(porch), 'person, vehicle, animal and motion sensors');
	assert.equal(sensorWords(away), 'person sensor');
	assert.equal(sensorWords({sensors: {}}), 'no sensors');
	assert.equal(ruleWords(porch), '1 of 2 line and area rules on');
	assert.equal(ruleWords({rules: [{state: 'off'}]}), '0 of 1 line and area rule on');
	assert.equal(ruleWords(yard), '');
	assert.equal(detectorWords(yard, health.home_assistant), '');
	const detecting = {...yard, trigger: 'fluent'};
	assert.match(detectorWords(detecting, health.home_assistant), /because this camera has no person, vehicle or animal sensor/);
	assert.match(detectorWords(detecting, {connected: false, fallback_after_s: 300}), /Home Assistant has been unreachable for over 5 minutes/);
	// The camera maker's stream names stay out of the page.
	assert.doesNotMatch(detectorWords(detecting) + detectorWords(detecting, {connected: false}), /fluent|clear/i);
});

test('the widest picture takes a row of Live, the others sit two by two', () => {
	assert.equal(pictureRatio(porch), 640 / 180);
	assert.equal(pictureRatio({main: {size: [1920, 1080]}}), 16 / 9);
	assert.equal(pictureRatio({}), 16 / 9);
	assert.equal(shapeOf(porch), 'Panoramic 32:9');
	assert.equal(shapeOf(cam('a', [1536, 576])), 'Panoramic 8:3');
	assert.equal(shapeOf(cam('a', [1920, 1080])), '16:9');
	assert.equal(shapeOf(cam('a', [640, 480])), '4:3');
	const front = cam('front', [1536, 432]), left = cam('left', [1536, 576]), right = cam('right', [1536, 576]), shed = cam('shed', [640, 360]);
	assert.deepEqual([...wholeRows([front, left, right])], ['front']);
	assert.deepEqual([...wholeRows([left, front, right])].sort(), ['front', 'left', 'right'], 'neither has a neighbour');
	assert.deepEqual([...wholeRows([front, left, right, shed])].sort(), ['front', 'shed'], 'the odd one out does not sit beside nothing');
	assert.deepEqual([...wholeRows([left])], ['left']);
	assert.deepEqual([...wholeRows([])], []);
});

test('storage in words: the share and its fill, what waits, and a share that is away', () => {
	assert.equal(fill(61, 1800), '61 GB of 1,800 GB');
	assert.equal(fill(0.94), '0.9 GB');
	assert.equal(ageWords(12400), '12 s');
	assert.equal(ageWords(200000), '3 min');
	assert.equal(clockOfIso('2027-01-12T07:46:40-08:00'), 'Jan 12, 07:46', 'the home\'s own clock, whatever the browser\'s');
	assert.equal(clockOfIso(null), '');
	const there = storageOf(health.archive);
	assert.deepEqual(there.pill, {tone: 'ok', text: 'Share connected'});
	assert.equal(there.share.text, '9 events · 0.9 GB of 400 GB · the oldest are deleted first when it fills');
	assert.deepEqual([there.share.used, there.share.max], [0.9, 400]);
	assert.equal(there.local.text, '0 events waiting · 0.1 GB of 20 GB. Used while the share is away.');
	assert.equal(there.away, '');
	const moving = storageOf({...health.archive, waiting: 1, archiving: 'an-event'});
	assert.equal(moving.local.text, '1 event waiting · 0.1 GB of 20 GB. They move to the share one at a time.');
	assert.equal(moving.moving, 'An event is being moved to the share now.');
	const away = storageOf({...health.archive, available: false, mounted: false, waiting: 5, local_gb: 0.4});
	assert.deepEqual(away.pill, {tone: 'warn', text: 'Share unavailable'});
	assert.equal(away.local.text, '5 events waiting · 0.4 GB of 20 GB. They move to the share when it returns.');
	assert.equal(away.away, 'The share is not mounted.');
	assert.equal(storageOf({...health.archive, available: false}).away, 'The share is mounted but cannot be used.');
	const none = storageOf({enabled: false, local_gb: 3.2, local_max_gb: 50});
	assert.equal(none.pill, null);
	assert.equal(none.share, null);
	assert.equal(none.local.text, '3.2 GB of 50 GB · the oldest events are deleted first when it fills');
	assert.equal(storageOf(undefined).share, null);
});
