// Jobs in the camera worker, without a browser: following one to its end,
// the words for what it did, and Recently deleted's small helpers.
import { afterEach, test } from 'node:test';
import assert from 'node:assert/strict';
import { ACTIONS, DELETE_AT_ONCE, POLL_MS, SKIPPED, dayOfId, filterOf, follow, jobFlaws, jobWords, keptFor, refusalWords, start, stop, trash } from '../src/lib/cameras/jobs.js';
import { ApiError } from '../src/lib/cameras/api.js';
import { queryOf } from '../src/lib/cameras/list.js';

const realFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = realFetch; });

const time = id => `${id.slice(9, 11)}:${id.slice(11, 13)}`;
const A = '20270110-231200-yard', B = '20270110-231400-yard', C = '20270111-101500-porch', D = '20270111-121200-porch', E = '20270111-162900-porch', F = '20270111-174230-yard';
const job = (extra = {}) => ({
	id: 'job1', action: 'delete', state: 'done', running: false, total: 9, done: 9, ok: 9, left: 0,
	results: {deleted: 9}, skipped: {}, failures: 0, failed: [], stopped: null, selection: 'ids', ...extra
});

/** The worker's answers, one per request: an object, a status with a detail, or 'down'. */
function worker(answers) {
	const asked = [];
	globalThis.fetch = async (url, options = {}) => {
		asked.push(`${options.method ?? 'GET'} ${url}${options.body ? ' ' + options.body : ''}`);
		const answer = answers.shift();
		if (answer === 'down' || answer === undefined) throw new TypeError('fetch failed');
		const status = answer.status ?? 200;
		return {ok: status < 400, status, json: async () => (answer.status ? {detail: answer.detail} : answer)};
	};
	return asked;
}

test('a job is started, stopped and followed by its id', async () => {
	const asked = worker([job({running: true, state: 'waiting'}), job({state: 'stopped'}), {rows: []}, {status: 404, detail: 'Not in Recently deleted'}, {restored: A}, {removed: A}]);
	assert.equal((await start('delete', {filter: {has: 'person'}, except: [A]})).id, 'job1');
	await stop('job1');
	await trash.list();
	assert.equal(await trash.one(A), null, 'an event that is not in Recently deleted is no error');
	await trash.restore(A);
	await trash.purge(A);
	assert.deepEqual(asked, [
		`POST /api/camera-events/jobs {"action":"delete","filter":{"has":"person"},"except":["${A}"]}`,
		'POST /api/camera-events/jobs/job1/stop',
		'GET /api/camera-events/trash',
		`GET /api/camera-events/trash/${A}`,
		`POST /api/camera-events/trash/${A}/restore`,
		`DELETE /api/camera-events/trash/${A}`
	]);
	// Anything but "not there" is an error for the caller.
	worker([{status: 503, detail: 'The recordings share is unavailable'}]);
	await assert.rejects(trash.one(A), error => error instanceof ApiError && error.status === 503);
});

test('following a job asks until it has ended and passes on its progress', async () => {
	const waits = [], seen = [];
	const wait = async ms => { waits.push(ms); };
	const asked = worker([job({running: true, state: 'running', done: 3, ok: 3, left: 6}), job({running: true, state: 'running', done: 6, ok: 6, left: 3}), job()]);
	const ended = await follow(job({running: true, state: 'waiting', done: 0, ok: 0, left: 9}), {wait, progress: now => seen.push(now.done)});
	assert.equal(ended.state, 'done');
	assert.deepEqual(seen, [0, 3, 6, 9], 'the job as it started, and after every look');
	assert.deepEqual(waits, [POLL_MS, POLL_MS, POLL_MS]);
	assert.deepEqual(asked, Array(3).fill('GET /api/camera-events/jobs/job1'));
	// A job that had already ended is not asked about.
	const none = worker([]);
	assert.equal((await follow(job(), {wait})).state, 'done');
	assert.deepEqual(none, []);
});

test('a worker that restarted has lost the job; one that does not answer is asked again, later each time', async () => {
	const waits = [];
	const wait = async ms => { waits.push(ms); };
	const running = job({running: true, state: 'running', done: 4, ok: 4, left: 5});
	// 404: the worker restarted and has forgotten it.
	worker([running, {status: 404, detail: 'No such job. Jobs are forgotten when the worker restarts.'}]);
	const lost = await follow(job({running: true, state: 'running', done: 0, ok: 0, left: 9}), {wait});
	assert.deepEqual([lost.state, lost.running, lost.done], ['lost', false, 4], 'as it was at the last look');
	// It does not answer twice (the relay's 503, then nothing at all), then goes on.
	waits.length = 0;
	const seen = [];
	worker([{status: 503, detail: 'Camera worker unavailable'}, 'down', running, 'down', job()]);
	const ended = await follow(job({running: true, state: 'running', done: 0, ok: 0, left: 9}), {wait, progress: now => seen.push(now.done)});
	assert.equal(ended.state, 'done');
	assert.deepEqual(waits, [POLL_MS, 2 * POLL_MS, 3 * POLL_MS, POLL_MS, 2 * POLL_MS], 'later after each miss, and as before after an answer');
	assert.deepEqual(seen, [0, 4, 9]);
	// It never answers again: the page gives up, and does not claim the job ended.
	waits.length = 0;
	const asked = worker([running]);
	const unknown = await follow(job({running: true, state: 'running', done: 0, ok: 0, left: 9}), {wait, patience: 3});
	assert.deepEqual([unknown.state, unknown.running, unknown.done], ['unknown', false, 4]);
	assert.equal(asked.length, 4, 'one answer, then three looks in vain');
	assert.deepEqual(waits, [POLL_MS, POLL_MS, 2 * POLL_MS, 3 * POLL_MS]);
});

test('a finished job says what it did, why some events were not done, and what it skipped', () => {
	assert.deepEqual(jobWords(job(), ACTIONS.delete), {text: '9 events moved to Recently deleted.', ok: 9, failed: 0, clean: true});
	assert.equal(jobWords(job({ok: 1, done: 1, total: 1}), DELETE_AT_ONCE).text, '1 event deleted.');
	assert.equal(jobWords(job({action: 'restore', ok: 1234}), ACTIONS.restore).text, '1,234 events restored.');
	assert.equal(jobWords(job({action: 'purge', ok: 2}), ACTIONS.purge).text, '2 events removed for good.');

	// Failures by reason, in the worker's words less the advice after them, with the events' times.
	const mixed = job({
		ok: 4, failures: 3, skipped: {recording: 1, busy: 1},
		failed: [
			{id: A, result: 'failed', reason: 'The event could not be moved. It is where it was.'},
			{id: C, result: 'failed', reason: 'An event of this name is already in Recently deleted.'},
			{id: B, result: 'failed', reason: 'The event could not be moved. It is where it was.'}
		]
	});
	const words = jobWords(mixed, ACTIONS.delete);
	assert.equal(words.text, [
		'4 events moved to Recently deleted.',
		`2 not deleted: the event could not be moved (${time(A)}, ${time(B)}).`,
		`1 not deleted: an event of this name is already in Recently deleted (${time(C)}).`,
		'1 skipped: being recorded.',
		'1 skipped: in use by the worker just then.'
	].join(' '));
	assert.deepEqual([words.ok, words.failed, words.clean], [4, 3, false]);
	assert.deepEqual(jobFlaws(mixed, 'deleted'), {
		[A]: 'Not deleted: the event could not be moved',
		[B]: 'Not deleted: the event could not be moved',
		[C]: 'Not deleted: an event of this name is already in Recently deleted'
	});
	assert.deepEqual(jobFlaws(job(), 'deleted'), {});
	// A skipped event is not a failure: the result is still a good one.
	assert.equal(jobWords(job({ok: 8, skipped: {missing: 1}}), ACTIONS.delete).clean, true);

	// What the page left out before it asked is counted with what the worker skipped, in the same words.
	assert.equal(jobWords(job({ok: 7, skipped: {recording: 1, unavailable: 2}}), {...ACTIONS.delete, skipped: [
		{count: 1, why: SKIPPED.recording}, {count: 0, why: SKIPPED.unavailable}, {count: 3, why: 'never seen before'}
	]}).text, '7 events moved to Recently deleted. 2 skipped: being recorded. 3 skipped: never seen before. 2 skipped: on the share, which is unavailable.');

	// More than four of a kind are counted; failures the worker did not list are counted too.
	const many = job({ok: 0, failures: 230, failed: [A, B, C, D, E, F].map(id => ({id, result: 'failed', reason: 'OSError'}))});
	assert.equal(jobWords(many, ACTIONS.delete).text, `0 events moved to Recently deleted. 6 not deleted: OSError (${[A, B, C, D].map(time).join(', ')} and 2 more). 224 more not deleted.`);
	// A reason the worker did not give, and a skip word this page does not know.
	assert.match(jobWords(job({ok: 0, failures: 1, failed: [{id: A, result: 'failed', reason: ''}], skipped: {out_of_reach: 2}}), ACTIONS.delete).text,
		/1 not deleted: the worker could not do it \(23:12\)\. 2 skipped: out of reach\.$/);

	// Judging: the model gives no verdict for one, and every way an event can be passed over has its words.
	const judged = job({action: 'judge', ok: 2, failures: 1, results: {judged: 1, unchanged: 1, no_verdict: 1}, failed: [{id: D, result: 'no_verdict', reason: 'The model gave no verdict.'}]});
	assert.equal(jobWords(judged, ACTIONS.judge).text, `2 events judged again. 1 not judged again: the model gave no verdict (${time(D)}).`);
	assert.deepEqual(jobFlaws(judged, ACTIONS.judge.done), {[D]: 'Not judged again: the model gave no verdict'});
	assert.equal(jobWords(job({action: 'right', ok: 1, skipped: {already_right: 1, no_verdict: 1, skipped: 1}}), ACTIONS.right).text,
		'1 event marked right. 1 skipped: already marked right. 1 skipped: no verdict to confirm. 1 skipped: never analysed.');
	for (const word of ['recording', 'busy', 'unavailable', 'missing', 'skipped', 'no_verdict', 'already_right', 'not_asked']) assert.ok(SKIPPED[word], word);
});

test('a job that ended early says how, and how many events it left', () => {
	const stopped = jobWords(job({state: 'stopped', ok: 4, done: 4, left: 5, stopped: 'Stopped. The remaining events were left as they are.'}), ACTIONS.judge);
	assert.equal(stopped.text, '4 events judged again. Stopped: 5 events were left as they are.');
	assert.equal(stopped.clean, false, 'a job that was stopped did not do what was asked');
	assert.equal(jobWords(job({state: 'stopped', ok: 8, done: 8, left: 1, stopped: 'Stopped. The remaining events were left as they are.'}), ACTIONS.delete).text,
		'8 events moved to Recently deleted. Stopped: 1 event was left as it is.');
	assert.equal(jobWords(job({state: 'stopped', ok: 0, done: 0, left: 9, stopped: 'Stopped before it began.'}), ACTIONS.delete).text,
		'0 events moved to Recently deleted. Stopped before it began: 9 events were left as they are.');
	// The model stopped answering: the worker ends the job itself.
	assert.equal(jobWords(job({action: 'judge', state: 'stopped', ok: 3, done: 4, left: 5, skipped: {not_asked: 1}, stopped: 'The model is not answering. The remaining events were left as they are.'}), ACTIONS.judge).text,
		'3 events judged again. 1 skipped: the model is not answering. The model is not answering: 5 events were left as they are.');
	assert.equal(jobWords(job({action: 'judge', state: 'stopped', ok: 8, done: 9, left: 0, skipped: {not_asked: 1}, stopped: 'The model is not answering. The remaining events were left as they are.'}), ACTIONS.judge).text,
		'8 events judged again. 1 skipped: the model is not answering. The model is not answering.');

	// Not seen to its end: what it did is at least what was last seen, and the page does not claim more.
	const lost = jobWords(job({state: 'lost', ok: 4, done: 4, left: 5}), ACTIONS.delete);
	assert.equal(lost.text, 'At least 4 events moved to Recently deleted. The camera worker restarted before the job ended. Up to 5 events were left as they are.');
	assert.equal(lost.clean, false);
	assert.equal(jobWords(job({state: 'lost', ok: 9, done: 9, left: 0}), ACTIONS.delete).text, '9 events moved to Recently deleted. The camera worker restarted before the job ended.');
	const unknown = jobWords(job({state: 'unknown', ok: 4, done: 4, left: 5}), ACTIONS.delete);
	assert.equal(unknown.text, 'At least 4 events moved to Recently deleted. The camera worker stopped answering. The job may still be running there.');
	assert.equal(unknown.clean, false);
});

test('a job the worker did not take says why; every action has its title', () => {
	assert.equal(refusalWords('delete', new ApiError('Too many jobs are waiting. Try again when one has finished.', 409)),
		'The delete did not start: too many jobs are waiting. Try again when one has finished.');
	assert.equal(refusalWords('judge', new ApiError('Verdicts are turned off (CAMERA_VERDICT)', 409)), 'Judging again did not start: verdicts are turned off (CAMERA_VERDICT).');
	assert.equal(refusalWords('restore', new ApiError('the dashboard could not reach the camera worker', 0)), 'The restore did not start: the dashboard could not reach the camera worker.');
	assert.equal(refusalWords('other', null), 'The job did not start: the camera worker did not answer.');
	assert.deepEqual(Object.keys(ACTIONS), ['delete', 'restore', 'purge', 'judge', 'right']);
	assert.deepEqual(Object.values(ACTIONS).map(action => action.title(1234)),
		['Deleting 1,234 events', 'Restoring 1,234 events', 'Removing 1,234 deleted events for good', 'Judging 1,234 events again', 'Marking 1,234 verdicts right']);
	assert.equal(ACTIONS.right.title(1), 'Marking 1 verdict right');
});

test('how long a deleted event is kept, and the day of an event, in words', () => {
	assert.equal(keptFor(24), '24 hours');
	assert.equal(keptFor(1), '1 hour');
	assert.equal(keptFor(1.5), '1.5 hours');
	assert.equal(keptFor(72), '72 hours');
	assert.equal(keptFor(0.5), '30 minutes');
	assert.equal(keptFor(0.01), '1 minute');
	// Nothing is kept: there is no Recently deleted to speak of.
	for (const none of [0, -1, null, undefined, NaN]) assert.equal(keptFor(none), '');
	assert.equal(dayOfId('20261225-074640-front'), 'Dec 25');
	assert.equal(dayOfId('20270103-000000-yard'), 'Jan 3');
});

test('the list\'s filters go to the worker as they are in the query', () => {
	assert.deepEqual(filterOf(''), {}, 'no filter is every stored event');
	const filters = {chosen: {level: ['notable', 'concern'], has: ['person'], who: ['is:Resident%20A'], cam: ['porch']}, look: true, q: ' parcel at the door '};
	assert.deepEqual(filterOf(queryOf(filters)), {level: 'notable,concern', has: 'person', who: 'is:Resident%20A', cam: 'porch', look: '1', q: 'parcel at the door'});
	assert.deepEqual(filterOf(queryOf({chosen: {}, look: false, q: ''})), {});
	// The worker reads it as it reads the list's own query.
	assert.equal(new URLSearchParams(filterOf(queryOf(filters))).toString(), queryOf(filters));
});
