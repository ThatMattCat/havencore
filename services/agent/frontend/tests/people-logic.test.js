// People filters, action wording and the bulk review plan, without a browser.
// A fixed zone makes the local-day boundaries below exact.
process.env.TZ = 'America/Denver';

import assert from 'node:assert/strict';
import test from 'node:test';

import * as filters from '../src/lib/bulk/filters.js';
import { run, tally } from '../src/lib/bulk/runner.js';
import {
	DIRECTORY, GALLERY, HISTORY, QUEUE, dayRange, historyQuery, inDays, inQuality,
	matchesGallery, matchesPerson, matchesQueue, pageSize,
} from '../src/lib/people/filters.js';
import {
	MAX_REVIEW, accessFailure, confirmAccess, confirmDeleteEvents, confirmDeletePhotos, confirmIgnore,
	confirmLabel, eventFailure, keyOf, photoFailure, plural, result, reviewFailure, rowOf, split,
} from '../src/lib/people/actions.js';
import { previews, review } from '../src/lib/people/review.js';

test('face event filters become the face service query', () => {
	const values = filters.read(HISTORY, new URLSearchParams(
		'camera=camera.front&who=unnamed&outcome=unknown&state=auto&quality=usable&from=2026-12-01&to=2026-12-24&limit=100'));
	assert.deepEqual(historyQuery(values), {
		camera: 'camera.front', linked: false, outcome: 'unknown', review_state: 'auto', min_quality: 0.4,
		// Denver is UTC-7 in December. The last day is covered up to its final instant.
		captured_after: '2026-12-01T07:00:00.000Z', captured_before: '2026-12-25T07:00:00.000Z',
	});
	assert.equal(pageSize(values), 100);
	assert.deepEqual(historyQuery(filters.defaults(HISTORY)), {});
	assert.equal(pageSize(filters.defaults(HISTORY)), 50);
	// A chosen person already implies a name.
	const person = '3f2a91bc-0000-4000-8000-0123456789ab';
	assert.deepEqual(historyQuery({ ...filters.defaults(HISTORY), who: 'unnamed', person }), { person_id: person });
	assert.deepEqual(historyQuery({ ...filters.defaults(HISTORY), who: 'named', quality: 'low' }),
		{ linked: true, below_quality: 0.4 });
	assert.deepEqual(historyQuery({ ...filters.defaults(HISTORY), quality: 'good' }), { min_quality: 0.65 });
});

test('day ranges follow local days, swap a reversed pair and cross a clock change', () => {
	const range = dayRange('2026-12-24', '2026-12-01');
	assert.equal(range.after.toISOString(), '2026-12-01T07:00:00.000Z');
	assert.equal(range.before.toISOString(), '2026-12-25T07:00:00.000Z');
	assert.deepEqual(dayRange('', ''), { after: null, before: null });
	assert.equal(dayRange('2026-12-24', '').before, null);
	// The day clocks go back has 25 hours and still ends at local midnight.
	const autumn = dayRange('2026-11-01', '2026-11-01');
	assert.equal(autumn.after.toISOString(), '2026-11-01T06:00:00.000Z');
	assert.equal(autumn.before.toISOString(), '2026-11-02T07:00:00.000Z');
	assert.ok(inDays('2026-12-24T06:59:59Z', '', '2026-12-23'));
	assert.ok(!inDays('2026-12-24T07:00:00Z', '', '2026-12-23'));
	assert.ok(inDays('2026-12-24T07:00:00Z', '2026-12-24', ''));
	assert.ok(!inDays(null, '2026-12-24', '') && inDays(null, '', ''));
});

test('quality steps split at the floor without sharing a face', () => {
	assert.ok(inQuality(0.3999, 'low') && !inQuality(0.4, 'low'));
	assert.ok(inQuality(0.4, 'usable') && !inQuality(0.3999, 'usable'));
	assert.ok(inQuality(0.65, 'good') && !inQuality(0.6499, 'good') && inQuality(0.6499, 'usable'));
	assert.ok(inQuality(null, '') && inQuality(0.1, '') && !inQuality(null, 'low') && !inQuality(undefined, 'good'));
});

test('short lists are filtered where they are shown', () => {
	const face = { camera: 'camera.front', quality_score: 0.7, captured_at: '2026-12-20T18:00:00Z' };
	const queue = (query) => matchesQueue(face, filters.read(QUEUE, new URLSearchParams(query)));
	assert.ok(queue('') && queue('camera=camera.front&quality=good&from=2026-12-20&to=2026-12-20'));
	assert.ok(!queue('camera=camera.back') && !queue('quality=low') && !queue('from=2026-12-21'));

	const photo = { source: 'detection_auto', quality_score: 0.5 };
	const gallery = (query) => matchesGallery(photo, filters.read(GALLERY, new URLSearchParams(query)));
	assert.ok(gallery('') && gallery('source=detection_auto&quality=usable'));
	assert.ok(!gallery('source=upload') && !gallery('quality=good') && gallery('source=made-up'));

	const person = { name: 'Élodie Example', access_level: 'guest' };
	const directory = (query) => matchesPerson(person, filters.read(DIRECTORY, new URLSearchParams(query)));
	assert.ok(directory('') && directory('q=élodie') && directory('q=EXAM&access=guest'));
	assert.ok(!directory('q=robin') && !directory('access=blocked') && directory('access=owner'));
});

const answers = (chunk, bad = {}) => chunk.map((item) => (
	{ id: item.id, ok: !(item.id in bad), status: bad[item.id] ?? 'deleted' }
));
const items = (count) => Array.from({ length: count }, (_, index) => ({ id: `i${index}`, revision: index }));

test('each failure has a reason a person can read', () => {
	assert.deepEqual(['changed', 'linked', 'unconfirmed', 'other'].map(eventFailure), [
		'Changed after it was listed', 'Has a name, so it was kept', 'Could not be confirmed', 'Not deleted',
	]);
	assert.equal(photoFailure('protected'), 'Is the primary photo, or an automatic primary depends on it');
	assert.equal(photoFailure('failed'), 'Not deleted');
	assert.equal(accessFailure('missing'), 'No longer exists');
	assert.deepEqual(['404', '409', '410', 'unverified', '502'].map(reviewFailure), [
		'No longer exists', 'Changed or already reviewed', 'Photo is no longer available',
		'Photo could not be verified', 'Could not be confirmed',
	]);
});

test('a selection splits into what Delete and the reviews may touch', () => {
	const rows = [
		{ id: 'open', revision: 3, person_id: null },
		{ id: 'ignored', revision: 0, person_id: null },
		{ id: 'named', revision: 2, person_id: 'p1' },
		{ id: 'old-server', person_id: null },
	];
	const keys = rows.map((row) => keyOf(row, row.id === 'open'));
	assert.deepEqual(keys[0], { id: 'open', revision: 3, linked: false, open: true });
	assert.equal(keys[3].revision, null);
	const parts = split(keys);
	assert.deepEqual(parts.remove.map((key) => key.id), ['open', 'ignored']);
	assert.deepEqual(parts.review.map((key) => key.id), ['open']);
	assert.equal(parts.named, 1);
	assert.equal(parts.closed, 3);
	assert.equal(MAX_REVIEW, 100);
});

test('a key from the matching list becomes a row the single review checks accept', () => {
	const item = { id: 'a', revision: 4, linked: false, open: true, outcome: 'unknown', review_state: 'pending' };
	assert.deepEqual(rowOf(item), {
		id: 'a', revision: 4, outcome: 'unknown', review_state: 'pending', person_id: null, person_name: null,
		review_eligible: true, snapshot_available: true,
	});
	const closed = rowOf({ ...item, open: false, review_state: 'rejected' });
	assert.ok(!closed.review_eligible && !closed.snapshot_available);
});

test('confirmations state exactly how many items and what kind', () => {
	assert.equal(plural(1, 'person', 'people'), '1 person');
	assert.equal(plural(2, 'person', 'people'), '2 people');
	const one = confirmDeleteEvents(1);
	assert.equal(one.title, 'Delete 1 face event?');
	assert.equal(one.confirm, 'Delete 1 event');
	assert.ok(one.destructive && one.lines.length === 2 && one.lines[0].includes('this event and its snapshot'));
	const many = confirmDeleteEvents(212, 3);
	assert.equal(many.title, 'Delete 212 face events?');
	assert.equal(many.confirm, 'Delete 212 events');
	assert.ok(many.lines[0].includes('these 212 events and their snapshots'));
	assert.equal(many.lines[1], 'This cannot be undone.');
	assert.equal(many.lines[2], '3 selected events have a name and will be kept. Named sightings expire on their own.');
	assert.ok(confirmDeleteEvents(5, 1).lines[2].startsWith('1 selected event has a name'));
	const grouped = confirmDeleteEvents(4, 0, 2);
	assert.equal(grouped.lines.length, 3);
	assert.equal(grouped.lines[2], '2 faces stand for several photos of one visit. ' +
		'Only the photo shown is deleted, so the visit stays in Needs review with its next photo.');
	assert.ok(confirmDeleteEvents(4, 1, 1).lines[3].startsWith('1 face stands for several photos'));

	const photos = confirmDeletePhotos(4, 'Robin');
	assert.equal(photos.title, 'Delete 4 reference photos of Robin?');
	assert.equal(photos.confirm, 'Delete 4 photos');
	assert.ok(photos.destructive && photos.lines[0].includes('these 4 photos and their embeddings'));
	assert.equal(confirmDeletePhotos(1, 'Robin').title, 'Delete 1 reference photo of Robin?');

	const ignore = confirmIgnore(6, 2);
	assert.equal(ignore.title, 'Ignore 6 faces?');
	assert.ok(!ignore.destructive && ignore.lines[2].startsWith('2 faces stand for several photos of one visit.'));
	assert.equal(confirmIgnore(1).lines.length, 2);

	const label = confirmLabel(6, 'Robin', false);
	assert.equal(label.title, 'Label 6 faces as Robin?');
	assert.equal(label.lines[0], 'This labels these 6 faces as Robin.');
	const create = confirmLabel(1, 'Sam', true, 1);
	assert.equal(create.lines[0], 'This creates the profile Sam and labels this face with it.');
	assert.ok(create.lines[2].startsWith('1 face stands for several photos'));
	assert.ok(label.lines[1].startsWith('No reference photos are added.'));

	const access = confirmAccess(3, 'guest');
	assert.equal(access.title, 'Set 3 people to guest?');
	assert.equal(confirmAccess(1, 'blocked').confirm, 'Set 1 profile to blocked');
});

test('a result says how many succeeded, why the rest failed and what stays selected', async () => {
	const words = { done: 'Deleted', one: 'face event', describe: eventFailure };
	const clean = await run(items(3), { size: 3, send: async (chunk) => answers(chunk) });
	assert.deepEqual(result(clean, words), { headline: 'Deleted 3 face events.', failed: [], notes: [], clean: true });
	const partial = await run(items(4), { size: 4, send: async (chunk) => answers(chunk, { i2: 'changed' }) });
	assert.deepEqual(result(partial, words), {
		headline: 'Deleted 3 of 4 face events.',
		failed: [{ reason: 'Changed after it was listed', ids: ['i2'] }],
		notes: ['Everything that is not done stays selected.'],
		clean: false,
	});
	let calls = 0;
	const stopped = await run(items(4), {
		size: 1,
		send: async (chunk) => { if (++calls === 2) throw new Error('lost'); return answers(chunk); },
	});
	const text = result(stopped, { ...words, done: 'Labeled', one: 'face', suffix: ' as Robin' });
	assert.equal(text.headline, 'Labeled 1 of 4 faces as Robin.');
	assert.deepEqual(text.notes, [
		'The reply for 1 face was lost or could not be verified. It may have changed. Refresh and check before trying again.',
		'2 faces were not sent.',
		'Everything that is not done stays selected.',
	]);
	assert.ok(!text.clean && !text.failed.length);
});

test('an item that was already gone needs nothing more and is not counted as deleted', async () => {
	const words = { done: 'Deleted', one: 'face event', describe: eventFailure, gone: 'missing' };
	const outcome = await run(items(4), {
		size: 4,
		send: async (chunk) => chunk.map((item) => ({ id: item.id, ok: true, status: item.id === 'i1' ? 'missing' : 'deleted' })),
	});
	assert.deepEqual(result(outcome, words), {
		headline: 'Deleted 3 of 4 face events.', failed: [], notes: ['1 face event was already gone.'], clean: true,
	});
	// Without the option the same outcome reads as four deletions.
	assert.equal(result(outcome, { ...words, gone: undefined }).headline, 'Deleted 4 face events.');
	const mixed = await run(items(3), {
		size: 3,
		send: async (chunk) => chunk.map((item, index) => ({ id: item.id, ok: index < 2, status: ['missing', 'missing', 'changed'][index] })),
	});
	assert.deepEqual(result(mixed, words).notes, ['2 face events were already gone.', 'Everything that is not done stays selected.']);
	assert.equal(result(mixed, words).headline, 'Deleted 0 of 3 face events.');
});

const preview = (id, extra = {}) => ({ id, revision: 0, actions: ['label', 'dismiss'], evidence_id: 'e'.repeat(64), ...extra });

test('previews are fetched in chunks and each one passes the single check', async () => {
	const asked = [];
	const outcome = await previews(['a', 'b', 'c', 'd', 'e'], {
		size: 2,
		check: (item) => item.id !== 'd',
		send: async (ids) => {
			asked.push(ids);
			return { results: ids.map((id) => id === 'b' ? { id, status: 410 }
				: id === 'e' ? { id, status: 200, preview: preview('other') } : { id, status: 200, preview: preview(id) }) };
		},
	});
	assert.deepEqual(asked, [['a', 'b'], ['c', 'd'], ['e']]);
	assert.deepEqual(outcome.results.map((item) => [item.id, item.ok, item.status]), [
		['a', true, '200'], ['b', false, '410'], ['c', true, '200'], ['d', false, 'unverified'], ['e', false, 'unverified'],
	]);
	assert.deepEqual(outcome.results[0].detail, preview('a'));
	assert.equal(outcome.results[3].detail, undefined);
});

// A stand-in for the face service and for the single review's own command and receipt functions.
function reviewer(script = {}) {
	const sent = [];
	const names = { p1: 'Robin' };
	return {
		sent,
		command: (face, action, person, name) => ({ action, face: face.id, ...(person ? { person_id: person.id } : {}), ...(name ? { name } : {}) }),
		verified: (face, command, target, receipt) => receipt?.for === face.id && receipt.person_name === target,
		send: async (list) => {
			sent.push(list.map((item) => ({ ...item.command })));
			return { results: list.map((item) => {
				const fate = script[item.id];
				if (fate === 'throw') throw new Error('lost');
				if (typeof fate === 'number') return { id: item.id, status: fate };
				const { action, name, person_id } = item.command;
				// The service trims a new name and creates its profile.
				if (action === 'label' && name) names['p-new'] = name.trim();
				return { id: item.id, status: 200, receipt: {
					for: fate === 'forged' ? 'someone-else' : item.id,
					person_id: action === 'label' ? (person_id ?? 'p-new') : null,
					person_name: action === 'label' ? names[person_id ?? 'p-new'] : null,
				} };
			}) };
		},
	};
}

test('labels for an existing profile go out in chunks with its ID', async () => {
	const tools = reviewer({ c: 409 });
	const progress = [];
	const outcome = await review({
		previews: ['a', 'b', 'c', 'd', 'e'].map((id) => preview(id)), action: 'label',
		person: { id: 'p1', name: 'Robin' }, size: 2, progress: (done) => progress.push(done), ...tools,
	});
	assert.deepEqual(tools.sent.map((chunk) => chunk.map((command) => command.face)), [['a', 'b'], ['c', 'd'], ['e']]);
	assert.ok(tools.sent.flat().every((command) => command.person_id === 'p1' && !('name' in command)));
	assert.deepEqual(outcome.results.map((item) => item.status), ['200', '200', '409', '200', '200']);
	assert.deepEqual(outcome.person, { id: 'p1', name: 'Robin' });
	assert.deepEqual(progress, [0, 0, 2, 4, 5]);
	assert.deepEqual(tally(outcome), { total: 5, ok: 4, failed: 1, unknown: 0, skipped: 0 });
});

test('a new profile is created by the first label that succeeds, sent alone', async () => {
	const tools = reviewer({ a: 409 });
	const outcome = await review({
		previews: ['a', 'b', 'c', 'd', 'e'].map((id) => preview(id)), action: 'label', name: ' Sam ', size: 2, ...tools,
	});
	// The refused first face creates nothing. The second creates the profile. The rest use its ID.
	assert.deepEqual(tools.sent, [
		[{ action: 'label', face: 'a', name: ' Sam ' }],
		[{ action: 'label', face: 'b', name: ' Sam ' }],
		[{ action: 'label', face: 'c', person_id: 'p-new' }, { action: 'label', face: 'd', person_id: 'p-new' }],
		[{ action: 'label', face: 'e', person_id: 'p-new' }],
	]);
	assert.deepEqual(outcome.person, { id: 'p-new', name: 'Sam' });
	assert.deepEqual(tally(outcome), { total: 5, ok: 4, failed: 1, unknown: 0, skipped: 0 });

	const taken = reviewer({ a: 409, b: 409, c: 409 });
	const none = await review({ previews: ['a', 'b', 'c'].map((id) => preview(id)), action: 'label', name: 'Sam', size: 2, ...taken });
	assert.equal(taken.sent.length, 3);
	assert.ok(taken.sent.every((chunk) => chunk.length === 1 && chunk[0].name === 'Sam'));
	assert.equal(none.person, null);
	assert.deepEqual(tally(none), { total: 3, ok: 0, failed: 3, unknown: 0, skipped: 0 });
});

test('a lost reply or a forged receipt stops a review run before it sends more', async () => {
	for (const fate of ['throw', 'forged']) {
		const creating = reviewer({ a: fate });
		const first = await review({ previews: ['a', 'b', 'c'].map((id) => preview(id)), action: 'label', name: 'Sam', size: 2, ...creating });
		assert.equal(creating.sent.length, 1, fate);
		assert.deepEqual([first.unknown, first.skipped, first.person], [['a'], ['b', 'c'], null]);

		const later = reviewer({ c: fate });
		const second = await review({
			previews: ['a', 'b', 'c', 'd', 'e'].map((id) => preview(id)), action: 'dismiss', size: 2, ...later,
		});
		assert.deepEqual(second.results.map((item) => item.id), ['a', 'b']);
		assert.deepEqual([second.unknown, second.skipped, second.stopped], [['c', 'd'], ['e'], true]);
		assert.equal(second.person, null);
	}
});

test('ignore and undo never carry a profile', async () => {
	for (const action of ['dismiss', 'undo']) {
		const tools = reviewer();
		const outcome = await review({
			previews: ['a', 'b', 'c'].map((id) => preview(id)), action, size: 5,
			name: 'Sam', person: { id: 'p1', name: 'Robin' }, ...tools,
		});
		assert.deepEqual(tools.sent, [[{ action, face: 'a' }, { action, face: 'b' }, { action, face: 'c' }]]);
		assert.deepEqual(tally(outcome), { total: 3, ok: 3, failed: 0, unknown: 0, skipped: 0 });
		assert.equal(outcome.person, null);
	}
});
