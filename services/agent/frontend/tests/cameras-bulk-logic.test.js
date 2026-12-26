// Actions on several camera events, without a browser: what a delete would
// remove and how it asks, which rows an action applies to, and what a job
// over these rows says when it ends. Following a job, and every way one can
// end, are in cameras-jobs-logic.test.js.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SMALL_JOB, applies, cannotDelete, deleteFacts, deletePlan, deleteWords, planOf, rightNothing, sizeWords } from '../src/lib/cameras/bulk.js';
import { ACTIONS, DELETE_AT_ONCE, SKIPPED, jobFlaws, jobWords } from '../src/lib/cameras/jobs.js';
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
	// The numbers a job needs: how many go, and how many of each kind are left out.
	assert.equal(plan.count, 9);
	assert.deepEqual(plan.skipped, {recording: 1, unavailable: 1});
	assert.deepEqual(deletePlan([byId[ids.RECORDING]]).skipped, {recording: 1, unavailable: 0});
});

test('"all that match" asks with the numbers the worker counted, not with rows', () => {
	// What the worker's events/selection answers for 1,300 events, three of them out of reach.
	const found = {events: 1300, bytes: 31_400_000_000, none: 1100, flagged: 197, people: 420, recording: 1, unavailable: 2, judged: 1297, right: 12};
	const plan = planOf(found);
	assert.equal(plan.count, 1297, 'what is being recorded or on a share that is away is not counted as going');
	assert.deepEqual(plan.skipped, {recording: 1, unavailable: 2});
	assert.deepEqual(deleteFacts(plan).map(fact => [fact.label, fact.value, !!fact.warn]), [
		['Video and pictures', 'about 31.4 GB', false],
		['No concern', '1,100', false],
		['Notable or concern', '197', true],
		['With a person in them', '420', true],
		['Skipped: being recorded', '1', true],
		['Skipped: on the share, which is unavailable', '2', true]
	]);
	// The same facts as for rows the page holds.
	const listed = rows.map(event => (event.id === ids.AWAY ? {...event, available: false} : event));
	const held = deletePlan(listed);
	const counted = planOf({events: listed.length, bytes: held.bytes, none: held.none, flagged: held.flagged, people: held.people, recording: 1, unavailable: 1});
	assert.deepEqual(deleteFacts(counted), deleteFacts(held));
	assert.equal(counted.count, held.count);
	// Nothing in it can go, or the worker answered with nothing.
	assert.equal(planOf({events: 2, recording: 1, unavailable: 1}).count, 0);
	assert.deepEqual(planOf({}), {count: 0, skipped: {recording: 0, unavailable: 0}, bytes: 0, none: 0, flagged: 0, people: 0});
	assert.equal(deleteFacts(planOf({events: 4, bytes: 2_000_000})).length, 4, 'no "skipped" lines without anything skipped');
});

test('the question before a delete says what happens to the events, and for how long they can come back', () => {
	// The worker keeps deleted events for a day: they can be brought back.
	assert.deepEqual(deleteWords(9, '24 hours'), {
		title: 'Delete 9 events?', confirm: 'Delete 9 events',
		text: ['They leave the list now. Their video and pictures are removed from storage after 24 hours; until then you can bring them back from Recently deleted in Settings.']
	});
	assert.deepEqual(deleteWords(1, '1 hour'), {
		title: 'Delete 1 event?', confirm: 'Delete 1 event',
		text: ['It leaves the list now. Its video and pictures are removed from storage after 1 hour; until then you can bring it back from Recently deleted in Settings.']
	});
	assert.equal(deleteWords(1297, '30 minutes').title, 'Delete 1,297 events?');
	assert.doesNotMatch(deleteWords(9, '24 hours').text.join(' '), /permanent|cannot be/);
	// The worker keeps nothing: the delete is for good, and says so.
	assert.deepEqual(deleteWords(9, '').text, ['Their video, pictures and reports are removed from storage.', 'This is permanent. A deleted event cannot be restored.']);
	assert.deepEqual(deleteWords(1, '').text, ['Its video, pictures and report are removed from storage.', 'This is permanent. A deleted event cannot be restored.']);
	assert.doesNotMatch(deleteWords(9, '').text.join(' '), /Recently deleted|bring/);
	// Nothing of the selection can go.
	assert.equal(cannotDelete(1, {recording: 1, unavailable: 0}), 'This event cannot be deleted: it is being recorded.');
	assert.equal(cannotDelete(1, {recording: 0, unavailable: 1}), 'This event cannot be deleted: it is on the share, which is unavailable.');
	assert.equal(cannotDelete(1200, {recording: 1, unavailable: 1199}), 'None of the 1,200 selected events can be deleted: they are being recorded, or on the share, which is unavailable.');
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
	// "Right" leaves an event where the owner said what the verdict should have been, and says so.
	assert.equal(rightNothing(1, 0), 'This verdict is already marked right.');
	assert.equal(rightNothing(3, 0), 'All 3 verdicts are already marked right.');
	assert.equal(rightNothing(0, 1), 'You said what this verdict should have been. Your answer stays.');
	assert.equal(rightNothing(0, 2), 'You said what all 2 verdicts should have been. Your answers stay.');
	assert.equal(rightNothing(2, 1), 'Nothing to mark: 2 already marked right, and 1 where you said what the verdict should have been.');
	assert.equal(SKIPPED.corrected, 'you said what the verdict should have been');
	// The worker's own count, for "all that match": it skips them itself.
	assert.equal(jobWords({state: 'done', ok: 4, skipped: {corrected: 2, already_right: 1}, failures: 0}, ACTIONS.right).text,
		'4 events marked right. 2 skipped: you said what the verdict should have been. 1 skipped: already marked right.');
});

// The worker's answer for a job over these rows: `failed` is index -> reason, `skipped` is word -> count.
function ended(items, {action = 'delete', failed = {}, skipped = {}, done = items.length, stopped = null} = {}) {
	const list = Object.entries(failed).filter(([at]) => at < done).map(([at, reason]) => ({id: items[at].id, result: 'failed', reason: reason || 'failed'}));
	const passed = Object.values(skipped).reduce((sum, count) => sum + count, 0);
	return {
		id: 'job1', action, state: stopped ? 'stopped' : 'done', running: false, total: items.length, done, left: items.length - done,
		ok: done - list.length - passed, results: {}, skipped, failures: list.length, failed: list, stopped, selection: 'ids'
	};
}

test('a job over the selection says what happened to every event, and each event it could not do says why', () => {
	const items = rows.slice(0, 9);
	const job = ended(items, {failed: {
		2: 'The event could not be moved. It is where it was.',
		5: 'OSError', 6: 'OSError',
		7: ''
	}});
	const time = id => `${id.slice(9, 11)}:${id.slice(11, 13)}`;
	// What the page left out before it asked is in the same sentence as what the worker did.
	const words = jobWords(job, {...ACTIONS.delete, skipped: [{count: 1, why: SKIPPED.recording}, {count: 0, why: SKIPPED.unavailable}]});
	assert.equal(words.text, [
		'5 events moved to Recently deleted.',
		`1 not deleted: the event could not be moved (${time(items[2].id)}).`,
		`2 not deleted: OSError (${time(items[5].id)}, ${time(items[6].id)}).`,
		`1 not deleted: failed (${time(items[7].id)}).`,
		'1 skipped: being recorded.'
	].join(' '));
	assert.deepEqual([words.ok, words.failed, words.clean], [5, 4, false]);
	assert.deepEqual(jobFlaws(job, ACTIONS.delete.not), {
		[items[2].id]: 'Not deleted: the event could not be moved',
		[items[5].id]: 'Not deleted: OSError',
		[items[6].id]: 'Not deleted: OSError',
		[items[7].id]: 'Not deleted: failed'
	}, 'what stays in the list says why in its row');

	// All done: one sentence, and nothing to mark. For good where the worker keeps nothing.
	const clean = ended(items.slice(0, 1));
	assert.deepEqual(jobWords(clean, ACTIONS.delete), {text: '1 event moved to Recently deleted.', ok: 1, failed: 0, clean: true});
	assert.deepEqual(jobWords(clean, DELETE_AT_ONCE), {text: '1 event deleted.', ok: 1, failed: 0, clean: true});
	assert.deepEqual(jobFlaws(clean, 'deleted'), {});
	// The model gives no verdict for one.
	const none = ended(items.slice(0, 2), {action: 'judge', failed: {1: 'The model gave no verdict.'}});
	assert.equal(jobWords(none, ACTIONS.judge).text, `1 event judged again. 1 not judged again: the model gave no verdict (${time(items[1].id)}).`);
	// More than four failures of one kind are counted, not listed.
	const many = ended(items.slice(0, 7), {failed: Object.fromEntries(Array.from({length: 7}, (_, at) => [at, 'The event could not be moved. It is where it was.']))});
	assert.match(jobWords(many, ACTIONS.delete).text, /^0 events moved to Recently deleted\. 7 not deleted: the event could not be moved \((\d\d:\d\d, ){3}\d\d:\d\d and 3 more\)\.$/);
	// What the worker passed over has no id: it is counted, and no row is marked for it.
	const passed = ended(items, {skipped: {busy: 2, missing: 1}});
	assert.equal(jobWords(passed, ACTIONS.delete).text, '6 events moved to Recently deleted. 2 skipped: in use by the worker just then. 1 skipped: no longer there.');
	assert.deepEqual(jobFlaws(passed, 'deleted'), {});
	assert.equal(SMALL_JOB, 6);
});

test('a stopped job says how many events it did not reach, and marks none of them', () => {
	const items = rows.slice(0, 7);
	const job = ended(items, {action: 'judge', done: 2, stopped: 'Stopped. The remaining events were left as they are.'});
	const words = jobWords(job, ACTIONS.judge);
	assert.equal(words.text, '2 events judged again. Stopped: 5 events were left as they are.');
	assert.deepEqual([words.ok, words.failed, words.clean], [2, 0, false]);
	assert.deepEqual(jobFlaws(job, ACTIONS.judge.done), {}, 'an event that was not reached has nothing wrong with it');
});
