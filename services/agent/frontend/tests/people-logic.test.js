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

// --- The dashboard's shared parts on the People pages ---

import {
	STOPPED, confirmUndo, deleteFacts, deletePlan, resultText, settle, undoFailure,
} from '../src/lib/people/actions.js';
import { cameraName, daysSummary, facetQueries, historyCounts, localCounts, moreSummary, statusTone, whoOf, zeroed } from '../src/lib/people/words.js';

test('a delete says what it removes, what the owner might not expect and what it skips', () => {
	const entry = (id, key, row = {}) => ({ key: { id, revision: 0, linked: false, open: false, ...key }, row });
	const plan = deletePlan([
		entry('a', { open: true }, { outcome: 'unknown', review_state: 'auto', appearances: 3 }),
		entry('b', { open: true }, { outcome: 'unknown', review_state: 'auto' }),
		entry('c', {}, { outcome: 'unknown', review_state: 'rejected' }),
		entry('d', {}, { outcome: 'no_face', review_state: 'auto' }),
		entry('e', { linked: true }, { outcome: 'identified', review_state: 'auto' }),
		entry('f', { revision: null }, { outcome: 'unknown', review_state: 'auto' }),
	]);
	assert.deepEqual(plan.items, ['a', 'b', 'c', 'd'].map((id) => ({ id, revision: 0 })));
	assert.deepEqual(deleteFacts(plan), [
		{ label: 'Events and their snapshots', value: '4' },
		{ label: 'Without a usable face', value: '1' },
		{ label: 'Ignored faces', value: '1' },
		{ label: 'Faces that still wait for a review', value: '2', warn: true },
		{ label: 'Best photo of a visit with more photos', value: '1', warn: true },
		{ label: 'Skipped: named faces, which are never deleted here', value: '1', warn: true },
	]);
	// Nothing unexpected: the list is one line.
	assert.deepEqual(deleteFacts(deletePlan([entry('c', {}, { review_state: 'rejected', outcome: 'no_face' })])).map((fact) => fact.warn), [undefined, undefined, undefined]);
	assert.equal(deletePlan([entry('e', { linked: true })]).items.length, 0);
});

test('a stopped job reports what it never sent as not sent, and a result is one sentence', async () => {
	let stopped = false;
	const items = ['a', 'b', 'c', 'd', 'e'].map((id) => ({ id }));
	const outcome = settle(await run(items, {
		size: 2,
		send: async (chunk) => {
			if (stopped) return chunk.map(({ id }) => ({ id, ok: false, status: STOPPED }));
			stopped = true;
			return chunk.map(({ id }) => ({ id, ok: id !== 'b', status: id === 'b' ? 'changed' : 'deleted' }));
		},
	}));
	assert.deepEqual(tally(outcome), { total: 5, ok: 1, failed: 1, unknown: 0, skipped: 3 });
	assert.deepEqual(outcome.skipped, ['c', 'd', 'e']);
	assert.equal(outcome.stopped, true);
	const words = result(outcome, { done: 'Deleted', one: 'face event', describe: eventFailure });
	assert.equal(resultText(words, { not: 'not deleted', skipped: [{ count: 2, why: 'named faces are never deleted here' }, { count: 0, why: 'never said' }] }),
		'Deleted 1 of 5 face events. 1 not deleted: changed after it was listed. 2 skipped: named faces are never deleted here. ' +
		'3 face events were not sent. Everything that is not done stays selected.');
	// Nothing stopped: the outcome is returned as it is.
	const whole = { results: [{ id: 'a', ok: true, status: 'deleted' }], unknown: [], skipped: [], stopped: false };
	assert.equal(settle(whole), whole);
	assert.equal(resultText(result(whole, { done: 'Deleted', one: 'face event', describe: eventFailure }), { not: 'not deleted' }), 'Deleted 1 face event.');
	// A review marks what it did not send with its own status.
	assert.deepEqual(settle({ results: [{ id: 'a', ok: false, status: '0' }], unknown: [], skipped: ['b'], stopped: false }, '0').skipped, ['a', 'b']);
});

test('an undo is asked in plain words and says why a face kept its review', () => {
	assert.equal(confirmUndo(1).title, 'Undo the review of 1 face?');
	assert.equal(confirmUndo(3).confirm, 'Undo 3 reviews');
	assert.match(confirmUndo(3).lines[0], /^These 3 faces go back to what they were before the last review/);
	assert.equal(confirmUndo(3).destructive, false);
	assert.equal(undoFailure('unverified'), 'Has no review to undo');
	assert.equal(undoFailure('409'), 'Changed since it was listed');
	assert.equal(undoFailure('502'), 'Could not be confirmed');
});

test('a detection gets one identity chip and one status tone', () => {
	assert.equal(cameraName('camera.front_duo_3_clear'), 'front_duo_3');
	assert.equal(cameraName('camera.porch'), 'porch');
	assert.equal(whoOf({ person_id: 'p', person_name: 'Resident A' }, false), 'recognised');
	assert.equal(whoOf({ person_id: null, person_name: null, outcome: 'identified' }, false), 'recognised');
	assert.equal(whoOf({ person_id: null, person_name: null, outcome: 'unknown', review_state: 'auto' }, false), 'unknown');
	assert.equal(whoOf({ person_id: null, person_name: null, outcome: 'uncertain', review_state: 'auto' }, false), 'unknown');
	assert.equal(whoOf({ person_id: null, person_name: null, outcome: 'no_face', review_state: 'auto' }, true), 'noface');
	assert.equal(statusTone({ review_state: 'confirmed' }, false), 'ok');
	assert.equal(statusTone({ review_state: 'auto' }, true), 'warn');
	assert.equal(statusTone({ review_state: 'rejected' }, false), '');
	assert.equal(statusTone({ review_state: 'auto' }, false), '');
});

test('each group of face event chips is counted without its own filter', () => {
	const read = (query) => filters.read(HISTORY, new URLSearchParams(query));
	// Nothing set: one query serves all four groups.
	assert.equal(new Set(Object.values(facetQueries(read('')))).size, 1);
	const queries = facetQueries(read('state=rejected&person=11111111-1111-4111-8111-111111111111&quality=good'));
	assert.deepEqual(JSON.parse(queries.state), { person_id: '11111111-1111-4111-8111-111111111111', min_quality: 0.65 });
	assert.deepEqual(JSON.parse(queries.person), { review_state: 'rejected', min_quality: 0.65 });
	assert.equal(queries.outcome, queries.camera);
	assert.deepEqual(JSON.parse(queries.camera), { person_id: '11111111-1111-4111-8111-111111111111', review_state: 'rejected', min_quality: 0.65 });
	assert.deepEqual(JSON.parse(facetQueries(read('who=named')).person), {});

	const reply = { total: 9, open: 2, linked: 3, unlinked: 6, cameras: { 'camera.porch': 9 }, outcomes: { unknown: 6, identified: 3 }, review_states: { auto: 8, rejected: 1 }, people: { p1: 3 } };
	assert.deepEqual(historyCounts({ state: reply, outcome: reply, camera: reply, person: reply }), {
		state: { auto: 8, confirmed: 0, rejected: 1, pending: 0 },
		outcome: { identified: 3, unknown: 6, uncertain: 0, no_face: 0 },
		camera: { 'camera.porch': 9 },
		person: { p1: 3, named: 3, unnamed: 6 },
	});
	// A reply that did not arrive leaves its group without counts.
	assert.deepEqual(Object.keys(historyCounts({ state: reply, outcome: null })), ['state']);
	assert.deepEqual(zeroed({ p1: 3 }, [{ value: 'p1' }, { value: 'p2' }]), { p1: 3, p2: 0 });
	assert.equal(zeroed(undefined, [{ value: 'p1' }]), undefined);
	assert.equal(moreSummary(read('')), '');
	assert.equal(moreSummary(read('from=2026-12-01&to=2026-12-24')), '1');
	assert.equal(moreSummary(read('to=2026-12-24&quality=low&limit=100')), '2');
});

test('a short list counts its own chips, and its days read as a few words', () => {
	const rows = [
		{ camera: 'camera.porch', quality_score: 0.7, captured_at: '2026-12-24T18:00:00Z' },
		{ camera: 'camera.porch', quality_score: 0.2, captured_at: '2026-12-24T19:00:00Z' },
		{ camera: 'camera.drive', quality_score: 0.5, captured_at: '2026-12-23T19:00:00Z' },
	];
	const options = { quality: ['good', 'usable', 'low'], camera: ['camera.porch', 'camera.drive'] };
	const read = (query) => filters.read(QUEUE, new URLSearchParams(query));
	assert.deepEqual(localCounts(rows, read(''), options, matchesQueue), {
		quality: { good: 1, usable: 2, low: 1 }, camera: { 'camera.porch': 2, 'camera.drive': 1 },
	});
	// A group is counted without its own choice, and with the others.
	assert.deepEqual(localCounts(rows, read('quality=low&camera=camera.porch'), options, matchesQueue), {
		quality: { good: 1, usable: 1, low: 1 }, camera: { 'camera.porch': 1, 'camera.drive': 0 },
	});
	assert.deepEqual(localCounts(rows, read('from=2026-12-24'), options, matchesQueue).camera, { 'camera.porch': 2, 'camera.drive': 0 });
	assert.equal(daysSummary(read('')), '');
	assert.match(daysSummary(read('from=2026-12-24')), /^from \S+ \S+$/);
	assert.match(daysSummary(read('to=2026-12-24')), /^to /);
	assert.equal(daysSummary(read('from=2026-12-24&to=2026-12-24')).includes('–'), false);
	assert.equal(daysSummary(read('from=2026-12-23&to=2026-12-24')).includes(' – '), true);
});

test('the directory is filtered by photos too, and an access level reads as a word', async () => {
	const { accessLabel, accessTone, ago, sourceLabel, LEVELS } = await import('../src/lib/people/words.js');
	const read = (query) => filters.read(DIRECTORY, new URLSearchParams(query));
	const empty = { name: 'Resident A', access_level: 'resident', image_count: 0 };
	assert.ok(matchesPerson(empty, read('photos=none')) && !matchesPerson(empty, read('photos=some')));
	assert.ok(matchesPerson({ ...empty, image_count: 2 }, read('photos=some&access=resident&q=res')));
	// A list from an older service has no count: that is "no photos", and an edited value is dropped.
	assert.ok(matchesPerson({ name: 'Guest C', access_level: 'guest' }, read('photos=none')));
	assert.deepEqual(read('photos=few'), { q: '', access: '', photos: '' });
	assert.deepEqual(LEVELS.map(accessLabel), ['Resident', 'Guest', 'Blocked', 'Not set']);
	assert.deepEqual(LEVELS.map(accessTone), ['ok', 'warn', 'bad', '']);
	assert.equal(accessLabel('owner'), 'owner');
	assert.equal(sourceLabel('detection_auto'), 'Automatic');
	assert.equal(sourceLabel('made_up'), 'made_up');
	const now = Date.parse('2026-12-24T12:00:00Z');
	assert.deepEqual(['2026-12-24T11:59:20Z', '2026-12-24T11:15:00Z', '2026-12-24T03:00:00Z', '2026-12-01T12:00:00Z', '2026-12-25T12:00:00Z', null, 'soon']
		.map((time) => ago(time, now)), ['40s ago', '45m ago', '9h ago', '23d ago', '0s ago', '', '']);
});

test('one access level for a selection: who changes from what, and who has it already', async () => {
	const { accessFacts, accessPlan } = await import('../src/lib/people/actions.js');
	const { accessLabel } = await import('../src/lib/people/words.js');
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

test('deleting reference photos says what recognition rests on, and warns when nothing remains', async () => {
	const { confirmDeleteProfile, photoFacts, photoPlan } = await import('../src/lib/people/actions.js');
	const images = ['guided', 'upload', 'detection_auto', 'detection_auto', 'camera_event'].map((source, i) => ({ id: 'p' + i, source }));
	const plan = photoPlan(images, ['p3', 'p1', 'p2', 'gone']);
	assert.deepEqual(plan, { ids: ['p1', 'p2', 'p3'], total: 5, left: 2, automatic: 2 });
	assert.deepEqual(photoFacts(plan, 'Resident A'), [
		{ label: 'Reference photos deleted', value: '3 of 5' },
		{ label: 'Of them learned automatically', value: '2' },
		{ label: 'Recognition of Resident A then rests on', value: '2 photos' },
	]);
	assert.deepEqual(photoFacts(photoPlan(images, ['p0', 'p1', 'p2', 'p3']), 'Resident A').at(-1),
		{ label: 'Recognition of Resident A then rests on', value: '1 photo' });
	const all = photoPlan(images.slice(0, 2), ['p0', 'p1']);
	assert.deepEqual(photoFacts(all, 'Resident A'), [
		{ label: 'Reference photos deleted', value: '2 of 2' },
		{ label: 'No reference photo remains: Resident A will not be recognised', value: '0 photos', warn: true },
	]);
	const profile = confirmDeleteProfile('Resident A');
	assert.equal(profile.title, 'Delete the profile of Resident A?');
	assert.ok(profile.destructive && profile.lines[1].endsWith('This cannot be undone.'));
	assert.equal(profile.confirm, 'Delete profile');
});
