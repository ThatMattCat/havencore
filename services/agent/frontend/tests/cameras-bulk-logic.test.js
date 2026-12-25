// Actions on several camera events, without a browser: what a delete would
// remove, the loop of one-event requests, and the words for its result.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { AT_ONCE, SMALL_JOB, applies, deleteFacts, deletePlan, each, flaws, resultWords, sizeWords } from '../src/lib/cameras/bulk.js';
import { unfinished } from '../src/lib/bulk/runner.js';
import { events as details, ids, row } from './fixtures-cameras.js';

const rows = details.map(row);
const byId = Object.fromEntries(rows.map(event => [event.id, event]));

test('a delete says how much it removes, what is in it, and what it must leave', () => {
	assert.equal(sizeWords(0), 'nothing');
	assert.equal(sizeWords(400_000), 'under 1 MB');
	assert.equal(sizeWords(339_600_000), 'about 340 MB');
	assert.equal(sizeWords(1_130_000_000), 'about 1.1 GB');

	const listed = rows.map(event => (event.id === ids.AWAY ? {...event, available: false} : event));
	const plan = deletePlan(listed);
	assert.deepEqual(plan.recording.map(event => event.id), [ids.RECORDING]);
	assert.deepEqual(plan.away.map(event => event.id), [ids.AWAY]);
	assert.equal(plan.go.length, 9);
	assert.ok(!plan.go.some(event => [ids.RECORDING, ids.AWAY].includes(event.id)));
	assert.equal(plan.bytes, plan.go.reduce((sum, event) => sum + event.bytes, 0));
	assert.equal(plan.none, 5);
	assert.equal(plan.flagged, 2, 'the night delivery and the concern; the other notable one is on the share');
	assert.equal(plan.people, plan.go.filter(event => (event.clear_labels ?? event.labels).person > 0).length);
	assert.ok(plan.people >= 5);

	const facts = deleteFacts(plan);
	assert.deepEqual(facts.map(fact => fact.label), [
		'Video and pictures', 'No concern', 'Notable or concern', 'With a person in them',
		'Skipped: being recorded', 'Skipped: on the share, which is unavailable'
	]);
	assert.equal(facts[0].value, sizeWords(plan.bytes));
	assert.deepEqual(facts.slice(1).map(fact => fact.value), ['5', '2', String(plan.people), '1', '1']);
	assert.deepEqual(facts.map(fact => !!fact.warn), [false, false, true, true, true, true]);
	// Nothing to warn about in a quiet selection, and no "skipped" lines.
	const quiet = deleteFacts(deletePlan([byId[ids.STREET], byId[ids.EMPTY]]));
	assert.equal(quiet.length, 4);
	assert.ok(quiet.every(fact => !fact.warn));
	assert.deepEqual(quiet.map(fact => fact.value).slice(1), ['2', '0', '0']);
	// A selection of events that cannot be deleted leaves nothing to do.
	assert.equal(deletePlan([byId[ids.RECORDING]]).go.length, 0);
	assert.doesNotMatch(JSON.stringify(facts), /clear|fluent/i);
});

test('judging and confirming apply only where they can', () => {
	assert.equal(applies.judge(byId[ids.NIGHT]), true);
	assert.equal(applies.judge(byId[ids.RECORDING]), false);
	assert.equal(applies.judge(byId[ids.ANALYSING]), false);
	assert.equal(applies.judge({...byId[ids.NIGHT], available: false}), false);
	assert.equal(applies.judge(byId[ids.NO_VERDICT]), true, 'an event without a verdict is the one to judge again');
	assert.equal(applies.right(byId[ids.NIGHT]), true);
	assert.equal(applies.right(byId[ids.STREET]), true);
	assert.equal(applies.right(byId[ids.NO_VERDICT]), false);
	assert.equal(applies.right(byId[ids.ANALYSING]), false);
});

test('the loop sends one request per event, a few at a time, and keeps an answer for each', async () => {
	const items = rows.slice(0, 9);
	let flying = 0, most = 0;
	const sent = [], seen = [];
	const refused = {
		[items[2].id]: Object.assign(new Error('The event is being moved to the share'), {status: 409}),
		[items[5].id]: Object.assign(new Error('The share is unavailable'), {status: 503}),
		[items[6].id]: Object.assign(new Error('The share is unavailable'), {status: 503}),
		[items[7].id]: new Error('')
	};
	const outcome = await each(items, async event => {
		sent.push(event.id);
		most = Math.max(most, flying += 1);
		await new Promise(done => setTimeout(done, 3));
		flying -= 1;
		if (refused[event.id]) throw refused[event.id];
		// What the worker answers must not pass for the result.
		if (event === items[0]) return undefined;
	}, {size: 4, progress: (done, total) => seen.push([done, total])});

	assert.deepEqual(sent, items.map(event => event.id), 'every event was asked for, a failure does not stop the rest');
	assert.equal(most, 4, 'never more than four requests at once');
	assert.deepEqual(seen, [[0, 9], [4, 9], [8, 9], [9, 9]]);
	assert.equal(outcome.stopped, false);
	assert.deepEqual(outcome.results.filter(result => result.ok).map(result => result.id), [0, 1, 3, 4, 8].map(i => items[i].id));
	assert.deepEqual(unfinished(outcome), [2, 5, 6, 7].map(i => items[i].id), 'what stays selected');
	assert.equal(outcome.results[7].status, 'the request failed');

	const words = resultWords(outcome, {done: 'deleted', skipped: [{count: 1, why: 'being recorded'}, {count: 0, why: 'on the share, which is unavailable'}]});
	const time = id => `${id.slice(9, 11)}:${id.slice(11, 13)}`;
	assert.equal(words.text, [
		'5 events deleted.',
		`1 not deleted: the event is being moved to the share (${time(items[2].id)}).`,
		`2 not deleted: the share is unavailable (${time(items[5].id)}, ${time(items[6].id)}).`,
		`1 not deleted: the request failed (${time(items[7].id)}).`,
		'1 skipped: being recorded.'
	].join(' '));
	assert.deepEqual([words.ok, words.failed, words.clean], [5, 4, false]);
	assert.deepEqual(flaws(outcome, 'deleted'), {
		[items[2].id]: 'Not deleted: the event is being moved to the share',
		[items[5].id]: 'Not deleted: the share is unavailable',
		[items[6].id]: 'Not deleted: the share is unavailable',
		[items[7].id]: 'Not deleted: the request failed'
	});

	// All done: one sentence, and nothing to mark.
	const clean = await each(items.slice(0, 1), async () => {}, {size: AT_ONCE.delete});
	assert.deepEqual(resultWords(clean, {done: 'deleted'}), {text: '1 event deleted.', ok: 1, failed: 0, clean: true});
	assert.deepEqual(flaws(clean, 'deleted'), {});
	// An answer of its own, as when the model gives no verdict.
	const none = await each(items.slice(0, 2), async event => (event === items[1] ? {ok: false, status: 'the model gave no verdict'} : undefined), {size: AT_ONCE.judge});
	assert.equal(resultWords(none, {done: 'judged again'}).text, `1 event judged again. 1 not judged again: the model gave no verdict (${time(items[1].id)}).`);
	// More than four failures of one kind are counted, not listed.
	const many = await each(items.slice(0, 7), async () => { throw new Error('The share is unavailable'); }, {size: 4});
	assert.match(resultWords(many, {done: 'deleted'}).text, /^0 events deleted\. 7 not deleted: the share is unavailable \((\d\d:\d\d, ){3}\d\d:\d\d and 3 more\)\.$/);
	assert.ok(AT_ONCE.judge < AT_ONCE.delete && SMALL_JOB === 6);
});

test('a stopped job sends nothing more and says which events it did not reach', async () => {
	const items = rows.slice(0, 7);
	let stop = false;
	const sent = [];
	const outcome = await each(items, async event => {
		sent.push(event.id);
		if (sent.length === 2) stop = true;
	}, {size: 2, stopped: () => stop});
	assert.deepEqual(sent, items.slice(0, 2).map(event => event.id));
	assert.equal(outcome.results.filter(result => result.ok).length, 2);
	assert.deepEqual(unfinished(outcome), items.slice(2).map(event => event.id));
	assert.match(resultWords(outcome, {done: 'judged again'}).text, /^2 events judged again\. 5 not judged again: stopped before it was reached \(.* and 1 more\)\.$/);
});
