// People filters and action wording, without a browser.
import assert from 'node:assert/strict';
import test from 'node:test';

import * as filters from '../src/lib/bulk/filters.js';
import { run, tally } from '../src/lib/bulk/runner.js';
import { DIRECTORY, GALLERY, inQuality, matchesGallery, matchesPerson } from '../src/lib/people/filters.js';
import {
	STOPPED, accessFacts, accessFailure, accessPlan, confirmAccess, confirmDeletePhotos, confirmDeleteProfile,
	photoFacts, photoFailure, photoPlan, plural, result, resultText, settle,
} from '../src/lib/people/actions.js';
import { LEVELS, accessLabel, accessTone, localCounts, sourceLabel } from '../src/lib/people/words.js';

test('quality steps split at the floor without sharing a face', () => {
	assert.ok(inQuality(0.3999, 'low') && !inQuality(0.4, 'low'));
	assert.ok(inQuality(0.4, 'usable') && !inQuality(0.3999, 'usable'));
	assert.ok(inQuality(0.65, 'good') && !inQuality(0.6499, 'good') && inQuality(0.6499, 'usable'));
	assert.ok(inQuality(null, '') && inQuality(0.1, '') && !inQuality(null, 'low') && !inQuality(undefined, 'good'));
});

test('short lists are filtered where they are shown', () => {
	const photo = { source: 'guided', quality_score: 0.5 };
	const gallery = (query) => matchesGallery(photo, filters.read(GALLERY, new URLSearchParams(query)));
	assert.ok(gallery('') && gallery('source=guided&quality=usable'));
	assert.ok(!gallery('source=upload') && !gallery('quality=good') && gallery('source=made-up'));

	const person = { name: 'Élodie Example', access_level: 'guest' };
	const directory = (query) => matchesPerson(person, filters.read(DIRECTORY, new URLSearchParams(query)));
	assert.ok(directory('') && directory('q=élodie') && directory('q=EXAM&access=guest'));
	assert.ok(!directory('q=robin') && !directory('access=blocked') && directory('access=owner'));
});

const answers = (chunk, bad = {}) => chunk.map((item) => (
	{ id: item.id, ok: !(item.id in bad), status: bad[item.id] ?? 'deleted' }
));
const items = (count) => Array.from({ length: count }, (_, index) => ({ id: `i${index}` }));

test('each failure has a reason a person can read', () => {
	assert.equal(photoFailure('protected'), 'Is the primary photo');
	assert.equal(photoFailure('unconfirmed'), 'Could not be confirmed');
	assert.equal(photoFailure('failed'), 'Not deleted');
	assert.equal(accessFailure('missing'), 'No longer exists');
	assert.equal(accessFailure('other'), 'Not changed');
});

test('confirmations state exactly how many items and what kind', () => {
	assert.equal(plural(1, 'person', 'people'), '1 person');
	assert.equal(plural(2, 'person', 'people'), '2 people');

	const photos = confirmDeletePhotos(4, 'Robin');
	assert.equal(photos.title, 'Delete 4 reference photos of Robin?');
	assert.equal(photos.confirm, 'Delete 4 photos');
	assert.ok(photos.destructive && photos.lines[0].includes('these 4 photos and their embeddings'));
	assert.deepEqual(photos.lines.slice(1), ['This cannot be undone.']);
	assert.equal(confirmDeletePhotos(1, 'Robin').title, 'Delete 1 reference photo of Robin?');

	const access = confirmAccess(3, 'guest');
	assert.equal(access.title, 'Set 3 people to guest?');
	assert.equal(confirmAccess(1, 'blocked').confirm, 'Set 1 profile to blocked');

	const profile = confirmDeleteProfile('Resident A');
	assert.equal(profile.title, 'Delete the profile of Resident A?');
	assert.ok(profile.destructive && profile.lines.at(-1) === 'This cannot be undone.');
	assert.equal(profile.confirm, 'Delete profile');
});

test('a result says how many succeeded, why the rest failed and what stays selected', async () => {
	const words = { done: 'Deleted', one: 'reference photo', describe: photoFailure };
	const clean = await run(items(3), { size: 3, send: async (chunk) => answers(chunk) });
	assert.deepEqual(result(clean, words), { headline: 'Deleted 3 reference photos.', failed: [], notes: [], clean: true });
	const partial = await run(items(4), { size: 4, send: async (chunk) => answers(chunk, { i2: 'protected' }) });
	assert.deepEqual(result(partial, words), {
		headline: 'Deleted 3 of 4 reference photos.',
		failed: [{ reason: 'Is the primary photo', ids: ['i2'] }],
		notes: ['Everything that is not done stays selected.'],
		clean: false,
	});
	let calls = 0;
	const stopped = await run(items(4), {
		size: 1,
		send: async (chunk) => { if (++calls === 2) throw new Error('lost'); return answers(chunk); },
	});
	const text = result(stopped, { done: 'Set', one: 'profile', describe: accessFailure, suffix: ' to Guest' });
	assert.equal(text.headline, 'Set 1 of 4 profiles to Guest.');
	assert.deepEqual(text.notes, [
		'The reply for 1 profile was lost or could not be verified. It may have changed. Refresh and check before trying again.',
		'2 profiles were not sent.',
		'Everything that is not done stays selected.',
	]);
	assert.ok(!text.clean && !text.failed.length);
});

test('an item that was already gone needs nothing more and is not counted as deleted', async () => {
	const words = { done: 'Deleted', one: 'reference photo', describe: photoFailure, gone: 'missing' };
	const outcome = await run(items(4), {
		size: 4,
		send: async (chunk) => chunk.map((item) => ({ id: item.id, ok: true, status: item.id === 'i1' ? 'missing' : 'deleted' })),
	});
	assert.deepEqual(result(outcome, words), {
		headline: 'Deleted 3 of 4 reference photos.', failed: [], notes: ['1 reference photo was already gone.'], clean: true,
	});
	// Without the option the same outcome reads as four deletions.
	assert.equal(result(outcome, { ...words, gone: undefined }).headline, 'Deleted 4 reference photos.');
	const mixed = await run(items(3), {
		size: 3,
		send: async (chunk) => chunk.map((item, index) => ({ id: item.id, ok: index < 2, status: ['missing', 'missing', 'protected'][index] })),
	});
	assert.deepEqual(result(mixed, words).notes, ['2 reference photos were already gone.', 'Everything that is not done stays selected.']);
	assert.equal(result(mixed, words).headline, 'Deleted 0 of 3 reference photos.');
});

test('a stopped job reports what it never sent as not sent, and a result is one sentence', async () => {
	let stopped = false;
	const outcome = settle(await run(['a', 'b', 'c', 'd', 'e'].map((id) => ({ id })), {
		size: 2,
		send: async (chunk) => {
			if (stopped) return chunk.map(({ id }) => ({ id, ok: false, status: STOPPED }));
			stopped = true;
			return chunk.map(({ id }) => ({ id, ok: id !== 'b', status: id === 'b' ? 'missing' : 'updated' }));
		},
	}));
	assert.deepEqual(tally(outcome), { total: 5, ok: 1, failed: 1, unknown: 0, skipped: 3 });
	assert.deepEqual(outcome.skipped, ['c', 'd', 'e']);
	assert.equal(outcome.stopped, true);
	const words = { done: 'Set', one: 'profile', describe: accessFailure, suffix: ' to Guest' };
	assert.equal(resultText(result(outcome, words), { not: 'not changed', skipped: [{ count: 2, why: 'already Guest' }, { count: 0, why: 'never said' }] }),
		'Set 1 of 5 profiles to Guest. 1 not changed: no longer exists. 2 skipped: already Guest. ' +
		'3 profiles were not sent. Everything that is not done stays selected.');
	// Nothing stopped: the outcome is returned as it is.
	const whole = { results: [{ id: 'a', ok: true, status: 'updated' }], unknown: [], skipped: [], stopped: false };
	assert.equal(settle(whole), whole);
	assert.equal(resultText(result(whole, words), { not: 'not changed' }), 'Set 1 profile to Guest.');
	// A caller may mark what it did not send with its own status.
	assert.deepEqual(settle({ results: [{ id: 'a', ok: false, status: '0' }], unknown: [], skipped: ['b'], stopped: false }, '0').skipped, ['a', 'b']);
});

test('a short list counts its own chips', () => {
	const rows = [
		{ source: 'guided', quality_score: 0.7 },
		{ source: 'guided', quality_score: 0.2 },
		{ source: 'upload', quality_score: 0.5 },
	];
	const options = { quality: ['good', 'usable', 'low'], source: ['guided', 'upload'] };
	const read = (query) => filters.read(GALLERY, new URLSearchParams(query));
	assert.deepEqual(localCounts(rows, read(''), options, matchesGallery), {
		quality: { good: 1, usable: 2, low: 1 }, source: { guided: 2, upload: 1 },
	});
	// A group is counted without its own choice, and with the others.
	assert.deepEqual(localCounts(rows, read('quality=low&source=guided'), options, matchesGallery), {
		quality: { good: 1, usable: 1, low: 1 }, source: { guided: 1, upload: 0 },
	});
});

test('the directory is filtered by photos too, and an access level reads as a word', () => {
	const read = (query) => filters.read(DIRECTORY, new URLSearchParams(query));
	const empty = { name: 'Resident A', access_level: 'resident', image_count: 0 };
	assert.ok(matchesPerson(empty, read('photos=none')) && !matchesPerson(empty, read('photos=some')));
	assert.ok(matchesPerson({ ...empty, image_count: 2 }, read('photos=some&access=resident&q=res')));
	// A list without a count reads as "no photos", and an edited value is dropped.
	assert.ok(matchesPerson({ name: 'Guest C', access_level: 'guest' }, read('photos=none')));
	assert.deepEqual(read('photos=few'), { q: '', access: '', photos: '' });
	assert.deepEqual(LEVELS.map(accessLabel), ['Resident', 'Guest', 'Blocked', 'Not set']);
	assert.deepEqual(LEVELS.map(accessTone), ['ok', 'warn', 'bad', '']);
	assert.equal(accessLabel('owner'), 'owner');
	assert.equal(sourceLabel('guided'), 'Approved capture');
	assert.equal(sourceLabel('camera_event'), 'Named camera event');
	assert.equal(sourceLabel('made_up'), 'made_up');
});

test('one access level for a selection: who changes from what, and who has it already', () => {
	const chosen = [['a', 'resident'], ['b', 'guest'], ['c', 'unknown'], ['d', 'resident']].map(([id, access_level]) => ({ id, access_level }));
	// Before a level is chosen: what the selection has now.
	const before = accessPlan(chosen, '');
	assert.deepEqual(before, { change: ['a', 'b', 'c', 'd'], same: [], from: [['resident', 2], ['guest', 1], ['unknown', 1]] });
	assert.deepEqual(accessFacts(before, '', accessLabel), [
		{ label: 'Resident now', value: '2' }, { label: 'Guest now', value: '1' }, { label: 'Not set now', value: '1' },
	]);
	const plan = accessPlan(chosen, 'guest');
	assert.deepEqual(plan, { change: ['a', 'c', 'd'], same: ['b'], from: [['resident', 2], ['unknown', 1]] });
	assert.deepEqual(accessFacts(plan, 'guest', accessLabel), [
		{ label: 'Resident to Guest', value: '2' }, { label: 'Not set to Guest', value: '1' },
		{ label: 'Already Guest, left as they are', value: '1' },
	]);
	const none = accessPlan(chosen.slice(0, 1), 'resident');
	assert.deepEqual([none.change, none.same], [[], ['a']]);
	assert.deepEqual(accessFacts(none, 'resident', accessLabel), [{ label: 'Already Resident, left as they are', value: '1' }]);
});

test('deleting reference photos says what recognition rests on, and warns when nothing remains', () => {
	const images = ['guided', 'upload', 'camera_event', 'camera_event', 'agent_enroll'].map((source, i) => ({ id: 'p' + i, source }));
	const plan = photoPlan(images, ['p3', 'p1', 'p2', 'gone']);
	assert.deepEqual(plan, { ids: ['p1', 'p2', 'p3'], total: 5, left: 2 });
	assert.deepEqual(photoFacts(plan, 'Resident A'), [
		{ label: 'Reference photos deleted', value: '3 of 5' },
		{ label: 'Recognition of Resident A then rests on', value: '2 photos' },
	]);
	assert.deepEqual(photoFacts(photoPlan(images, ['p0', 'p1', 'p2', 'p3']), 'Resident A').at(-1),
		{ label: 'Recognition of Resident A then rests on', value: '1 photo' });
	const all = photoPlan(images.slice(0, 2), ['p0', 'p1']);
	assert.deepEqual(photoFacts(all, 'Resident A'), [
		{ label: 'Reference photos deleted', value: '2 of 2' },
		{ label: 'No reference photo remains: Resident A will not be recognised', value: '0 photos', warn: true },
	]);
});
