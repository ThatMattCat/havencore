// Selection, filter and bulk-run logic without a browser or a framework.
import assert from 'node:assert/strict';
import test from 'node:test';

import * as selection from '../src/lib/bulk/selection.js';
import * as filters from '../src/lib/bulk/filters.js';
import { failures, run, tally, unfinished } from '../src/lib/bulk/runner.js';

const order = ['a', 'b', 'c', 'd', 'e'];
const picked = (state) => [...state.ids].sort().join('');
// One filter of each kind, and a page size with a default.
const HISTORY = [
	{ key: 'camera', kind: 'text', max: 255 },
	{ key: 'who', kind: 'choice', values: ['named', 'unnamed'] },
	{ key: 'person', kind: 'id' },
	{ key: 'outcome', kind: 'choice', values: ['identified', 'unknown', 'no_face', 'uncertain'] },
	{ key: 'state', kind: 'choice', values: ['auto', 'confirmed', 'rejected', 'pending'] },
	{ key: 'quality', kind: 'choice', values: ['low', 'usable', 'good'] },
	{ key: 'from', kind: 'date' },
	{ key: 'to', kind: 'date' },
	{ key: 'limit', kind: 'choice', values: ['20', '50', '100', '200'], fallback: '50' },
];
const reason = (status) => ({ changed: 'Changed after it was listed', linked: 'Has a name' }[status] ?? 'Other');

test('one click toggles a row and starts the next range there', () => {
	let state = selection.none();
	assert.deepEqual(selection.summary(state, order), { count: 0, shown: 0, hidden: 0, header: 'none' });
	state = selection.toggle(state, 'b');
	assert.equal(picked(state), 'b');
	assert.equal(state.anchor, 'b');
	state = selection.toggle(state, 'b');
	assert.equal(picked(state), '');
	assert.equal(state.anchor, 'b');
});

test('shift-click selects or clears every shown row between two clicks, in either direction', () => {
	let state = selection.toggle(selection.none(), 'b');
	state = selection.range(state, 'd', order);
	assert.equal(picked(state), 'bcd');
	// The next range starts at the row just clicked.
	state = selection.range(state, 'a', order);
	assert.equal(picked(state), 'abcd');
	// A selected row clears its range.
	state = selection.range(selection.toggle(selection.toggle(state, 'e'), 'e'), 'c', order);
	assert.equal(picked(state), 'ab');
	// Rows that cannot be selected are not in the order and are never swept in.
	state = selection.range(selection.toggle(selection.none(), 'a'), 'e', ['a', 'c', 'e']);
	assert.equal(picked(state), 'ace');
});

test('shift-click without a usable start is a plain toggle', () => {
	assert.equal(picked(selection.range(selection.none(), 'c', order)), 'c');
	const filteredAway = selection.toggle(selection.none(), 'z');
	assert.equal(picked(selection.range(filteredAway, 'c', order)), 'cz');
	const same = selection.toggle(selection.none(), 'c');
	assert.equal(picked(selection.range(same, 'c', order)), '');
});

test('select all covers shown rows, keeps hidden ones and reports both', () => {
	let state = selection.toggle(selection.none(), 'z');
	assert.deepEqual(selection.summary(state, order), { count: 1, shown: 0, hidden: 1, header: 'some' });
	state = selection.toggleAll(state, order);
	assert.equal(picked(state), 'abcdez');
	assert.deepEqual(selection.summary(state, order), { count: 6, shown: 5, hidden: 1, header: 'all' });
	// With every shown row selected the same control clears only what is shown.
	state = selection.toggleAll(state, order);
	assert.equal(picked(state), 'z');
	assert.equal(selection.summary(selection.none(), []).header, 'none');
	assert.equal(selection.summary(selection.all(selection.none(), ['a']), []).header, 'some');
});

test('all matching replaces the selection and any manual change ends that state', () => {
	let state = selection.matching(['a', 'b', 'x', 'y'], 9, true);
	assert.deepEqual(state.matching, { total: 9, truncated: true });
	assert.deepEqual(selection.summary(state, order), { count: 4, shown: 2, hidden: 2, header: 'some' });
	assert.equal(selection.toggle(state, 'x').matching, null);
	assert.equal(selection.range(state, 'c', order).matching, null);
	assert.equal(selection.all(state, order).matching, null);
	assert.equal(selection.without(state, ['x']).matching, null);
});

test('finished rows leave the selection and failed rows stay', () => {
	const state = selection.range(selection.toggle(selection.none(), 'a'), 'd', order);
	const failed = selection.only(state, ['b', 'd', 'not-selected']);
	assert.equal(picked(failed), 'bd');
	assert.equal(failed.anchor, 'd');
	const done = selection.without(state, ['d', 'c']);
	assert.equal(picked(done), 'ab');
	assert.equal(done.anchor, null);
	// Nothing to change returns the same object, so a holder need not update.
	assert.equal(selection.without(state, ['z']), state);
	assert.equal(selection.only(state, order), state);
});

test('filters read from a URL fall back to defaults for anything invalid', () => {
	const read = (query) => filters.read(HISTORY, new URLSearchParams(query));
	assert.deepEqual(read(''), filters.defaults(HISTORY));
	assert.equal(read('').limit, '50');
	const id = '3f2a91bc-0000-4000-8000-0123456789ab';
	assert.deepEqual(read(`camera=%20camera.front%20&who=unnamed&person=${id}&outcome=no_face&state=rejected` +
		'&quality=low&from=2026-12-01&to=2026-12-24&limit=200'), {
		camera: 'camera.front', who: 'unnamed', person: id, outcome: 'no_face', state: 'rejected',
		quality: 'low', from: '2026-12-01', to: '2026-12-24', limit: '200',
	});
	assert.deepEqual(read('who=everyone&person=1&outcome=UNKNOWN&state=&quality=best&from=2026-02-30&to=12/24/2026&limit=5000'),
		filters.defaults(HISTORY));
	assert.equal(read('camera=' + 'c'.repeat(300)).camera.length, 255);
	assert.ok(filters.validDay('2028-02-29') && !filters.validDay('2027-02-29') && !filters.validDay('2026-13-01'));
});

test('filters write only what narrows the list and keep other parameters', () => {
	const values = { ...filters.defaults(HISTORY), state: 'rejected', camera: 'camera.front', limit: '100' };
	assert.equal(filters.write(HISTORY, values).toString(), 'camera=camera.front&state=rejected&limit=100');
	const kept = filters.write(HISTORY, filters.defaults(HISTORY), new URLSearchParams('tab=2&state=auto&limit=20'));
	assert.equal(kept.toString(), 'tab=2');
	// A link survives a round trip unchanged.
	const link = 'camera=camera.front&who=named&from=2026-12-01&limit=20';
	assert.equal(filters.write(HISTORY, filters.read(HISTORY, new URLSearchParams(link))).toString(), link);
	assert.equal(filters.write(HISTORY, { ...values, state: 'bogus' }).toString(), 'camera=camera.front&limit=100');
});

test('a page address carries its filters and nothing for the defaults', () => {
	const url = new URL('https://haven.test/people/detections?tab=2&state=auto');
	const values = filters.change(HISTORY, filters.read(HISTORY, url.searchParams), 'who', 'unnamed');
	assert.equal(filters.href(HISTORY, values, url), '/people/detections?tab=2&state=auto&who=unnamed');
	// Back at the defaults the address is the plain page.
	assert.equal(filters.href(HISTORY, filters.defaults(HISTORY), new URL('https://haven.test/people/detections?state=auto')),
		'/people/detections');
});

test('a change is cleaned like a URL value and active filters ignore the page size', () => {
	let values = filters.defaults(HISTORY);
	values = filters.change(HISTORY, values, 'state', 'rejected');
	values = filters.change(HISTORY, values, 'who', 'nobody');
	values = filters.change(HISTORY, values, 'limit', '100');
	values = filters.change(HISTORY, values, 'unknown-key', 'x');
	assert.deepEqual(values, { ...filters.defaults(HISTORY), state: 'rejected', limit: '100' });
	assert.deepEqual(filters.active(HISTORY, values), ['state', 'limit']);
	assert.deepEqual(filters.active(HISTORY, values, ['limit']), ['state']);
	assert.ok(filters.same(HISTORY, values, { ...values, who: 'nobody' }));
	assert.ok(!filters.same(HISTORY, values, { ...values, who: 'named' }));
});

const answers = (chunk, bad = {}) => chunk.map((item) => (
	{ id: item.id, ok: !(item.id in bad), status: bad[item.id] ?? 'deleted' }
));
const items = (count) => Array.from({ length: count }, (_, index) => ({ id: `i${index}`, revision: index }));

test('a run sends chunks in order, one at a time, and reports progress', async () => {
	const sent = [];
	const progress = [];
	let active = 0;
	const outcome = await run(items(5), {
		size: 2,
		progress: (done, total) => progress.push([done, total]),
		send: async (chunk) => {
			assert.equal(++active, 1);
			await new Promise((resolve) => setTimeout(resolve, 2));
			sent.push(chunk.map((item) => item.id));
			active--;
			// A reply may list its items in any order.
			return answers(chunk, { i3: 'changed' }).reverse();
		},
	});
	assert.deepEqual(sent, [['i0', 'i1'], ['i2', 'i3'], ['i4']]);
	assert.deepEqual(progress, [[0, 5], [2, 5], [4, 5], [5, 5]]);
	assert.deepEqual(outcome.results.map((item) => item.id), ['i0', 'i1', 'i2', 'i3', 'i4']);
	assert.deepEqual(tally(outcome), { total: 5, ok: 4, failed: 1, unknown: 0, skipped: 0 });
	assert.deepEqual(unfinished(outcome), ['i3']);
	assert.ok(!outcome.stopped);
	const empty = await run([], { size: 2, send: () => assert.fail('nothing to send') });
	assert.deepEqual(tally(empty), { total: 0, ok: 0, failed: 0, unknown: 0, skipped: 0 });
});

test('a lost or incomplete reply stops the run and is never retried', async () => {
	for (const fault of ['throw', 'missing', 'extra', 'duplicate']) {
		let calls = 0;
		const outcome = await run(items(7), {
			size: 3,
			send: async (chunk) => {
				if (++calls < 2) return answers(chunk, { i1: 'linked' });
				if (fault === 'throw') throw new Error('502: lost');
				if (fault === 'missing') return answers(chunk).slice(1);
				if (fault === 'extra') return [...answers(chunk), { id: 'other', ok: true, status: 'deleted' }];
				return answers([chunk[0], chunk[0], chunk[1]]);
			},
		});
		assert.equal(calls, 2, fault);
		assert.ok(outcome.stopped);
		assert.deepEqual(outcome.unknown, ['i3', 'i4', 'i5'], fault);
		assert.deepEqual(outcome.skipped, ['i6']);
		assert.deepEqual(tally(outcome), { total: 7, ok: 2, failed: 1, unknown: 3, skipped: 1 });
		assert.deepEqual(unfinished(outcome), ['i1', 'i3', 'i4', 'i5', 'i6']);
	}
	await assert.rejects(run(items(1), { size: 0, send: answers }), RangeError);
});

test('failures are grouped by the reason a person reads', async () => {
	const outcome = await run(items(6), {
		size: 6,
		send: async (chunk) => answers(chunk, { i1: 'changed', i2: 'linked', i4: 'changed', i5: 'unconfirmed' }),
	});
	assert.deepEqual(failures(outcome, reason), [
		{ reason: 'Changed after it was listed', ids: ['i1', 'i4'] },
		{ reason: 'Has a name', ids: ['i2'] },
		{ reason: 'Other', ids: ['i5'] },
	]);
});
