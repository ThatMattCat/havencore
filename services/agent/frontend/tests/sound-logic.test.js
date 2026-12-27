// The Audio Test page without a browser: scores and levels in words, what a
// camera hears, the tally, a capture's lines, the filters and the list after
// a poll. Invented data only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
	LEAD_S, clearFacts, clipWords, decibels, detectionsOf, filtersOf, heardOf, levelWords, listenerOf, markOf, merged, moved, nameOf,
	percent, queryOf, rulesWords, soundWord, tallyOf, usageWords, whenOf
} from '../src/lib/cameras/sound.js';
import { captures, heard, heardCrowd, heardPage, heardUsage, sound } from './fixtures-cameras.js';

const byId = id => captures.find(capture => capture.id === id);
const counts = () => heardPage(captures).counts;

test('scores are percent and levels are decibels with one decimal', () => {
	assert.equal(percent(0.834), '83%');
	assert.equal(percent(1), '100%');
	assert.equal(percent(0), '0%');
	assert.equal(percent(null), '');
	assert.equal(percent(undefined), '');
	assert.equal(decibels(-38.24, 'dBFS'), '−38.2 dBFS');
	assert.equal(decibels(6), '6.0 dB');
	assert.equal(decibels(-0.01), '0.0 dB', 'no minus before a zero');
	assert.equal(decibels(null), '');
	assert.equal(levelWords(-38.2, -41), 'Level −38.2 dBFS, 2.8 dB over its floor of −41.0 dBFS');
	assert.equal(levelWords(-44.6, -43.1), 'Level −44.6 dBFS, 1.5 dB under its floor of −43.1 dBFS');
	assert.equal(levelWords(-50, null), 'Level −50.0 dBFS, floor not measured yet');
	assert.equal(levelWords(null, -41), '');
});

test('a class of the worker has a name, also one this page does not know', () => {
	assert.deepEqual(sound.classes.map(soundWord), ['Knock', 'Bark', 'Impact', 'Alarm', 'Horn', 'Shout', 'Scream', 'Breaking glass', 'Loud change']);
	assert.equal(soundWord('door_slam'), 'Door slam');
	assert.equal(soundWord(''), 'Unknown');
});

test('what a camera hears: listening with its level, no sound track, paused, waiting, and its problems', () => {
	const [porch, yard] = sound.cameras;
	assert.deepEqual(listenerOf(porch), {tone: 'ok', text: 'Listening', about: 'Level −38.2 dBFS, 2.8 dB over its floor of −41.0 dBFS', problem: ''});
	assert.equal(listenerOf(yard).about, 'Level −44.6 dBFS, 1.5 dB under its floor of −43.1 dBFS');
	assert.equal(listenerOf({...porch, level_dbfs: null, floor_dbfs: null}).about, 'No level measured yet');
	const silent = listenerOf({id: 'side', name: 'Side gate', state: 'no_audio', audio: false});
	assert.deepEqual([silent.tone, silent.text], ['warn', 'No sound track']);
	const paused = listenerOf({...porch, state: 'paused', paused_until: '2027-01-12T06:40:00.000-08:00'});
	assert.deepEqual([paused.tone, paused.text], ['warn', 'Paused until 06:40']);
	assert.match(paused.about, /returns when the stream is next opened after 06:40\.$/);
	assert.equal(listenerOf({...porch, state: 'paused'}).text, 'Paused');
	// A camera that has not listened yet has only its id, name and state.
	assert.deepEqual(listenerOf({id: 'side', name: 'Side gate', state: 'waiting', audio: null}), {tone: '', text: 'Waiting for the stream', about: 'The stream has not sent any sound yet.', problem: ''});
	assert.equal(listenerOf({id: 'side', name: 'Side gate', state: 'off', audio: null}).text, 'Off');
	assert.equal(listenerOf({state: 'later'}).text, 'Unknown');
	assert.equal(listenerOf(null).text, 'Unknown');
	const failing = {...porch, errors: 3, last_error: {at: '2027-01-12T05:10:09.120-08:00', error: 'capture: OSError'}};
	assert.equal(listenerOf(failing).problem, '3 problems since the worker started. The last, Jan 12, 05:10: capture: OSError.');
	assert.equal(listenerOf({...porch, errors: 1, last_error: null}).problem, '1 problem since the worker started.');
});

test('what is stored and when a sound is captured, from the worker\'s own numbers', () => {
	assert.equal(usageWords({count: 6, bytes: 11_040_000, keep: 300}), '6 captures stored, about 11 MB. The newest 300 are kept.');
	assert.equal(usageWords({count: 1, bytes: 400_000, keep: 300}), '1 capture stored, under 1 MB. The newest 300 are kept.');
	assert.equal(usageWords({count: 0, bytes: 0, keep: 300}), 'No captures stored. The newest 300 are kept.');
	assert.equal(usageWords(undefined), 'No captures stored.');
	assert.equal(rulesWords(sound.settings), 'A sound is captured at a score of 50% or more that rises 6 dB over the floor. A loud change needs 18 dB and no score. At most one clip per camera in 30 s.');
	assert.equal(rulesWords({min_score: 0.65, rise_db: 7.5}), 'A sound is captured at a score of 65% or more that rises 7.5 dB over the floor.');
	assert.equal(rulesWords(null), '');
});

test('the tally: per sound how many captures, right, wrong and unmarked, and the share right of those marked', () => {
	const tally = tallyOf(counts(), sound.classes);
	assert.deepEqual(tally.rows.map(line => line.name), ['Knock', 'Bark', 'Impact', 'Alarm', 'Horn', 'Shout', 'Scream', 'Breaking glass', 'Loud change']);
	const line = id => tally.rows.find(row => row.id === id);
	assert.deepEqual(line('bark'), {id: 'bark', name: 'Bark', total: 2, right: 1, wrong: 0, unmarked: 1, share: '100%'});
	assert.deepEqual(line('glass_break'), {id: 'glass_break', name: 'Breaking glass', total: 1, right: 0, wrong: 1, unmarked: 0, share: '0%'});
	assert.equal(line('loud_change').share, '', 'none marked, no share');
	assert.deepEqual(line('impact'), {id: 'impact', name: 'Impact', total: 0, right: 0, wrong: 0, unmarked: 0, share: ''});
	// Every capture once, though one of them heard two sounds.
	assert.deepEqual(tally.all, {id: '', name: 'All captures', total: 6, right: 2, wrong: 2, unmarked: 2, share: '50%'});
	assert.equal(tallyOf({marks: {right: 2, wrong: 1, unmarked: 0, total: 3}, classes: {}}).all.share, '67%');
	// A class the worker counts and does not list still has its row; without counts every row is empty.
	assert.deepEqual(tallyOf({classes: {door_slam: {right: 1, wrong: 0, unmarked: 0, total: 1}}}, ['bark']).rows.map(row => [row.name, row.total]), [['Bark', 0], ['Door slam', 1]]);
	assert.equal(tallyOf(null, sound.classes).all.total, 0);
});

test('a mark moves the tally in place, under each sound of the capture, and a delete takes the capture out', () => {
	const before = counts();
	// The capture with a bark and a shout, marked right, is called wrong.
	const wrong = moved(before, byId(heard.SHOUT), 'wrong');
	assert.deepEqual(wrong.marks, {right: 1, wrong: 3, unmarked: 2, total: 6});
	assert.deepEqual(wrong.classes.bark, {right: 0, wrong: 1, unmarked: 1, total: 2});
	assert.deepEqual(wrong.classes.shout, {right: 0, wrong: 1, unmarked: 0, total: 1});
	assert.deepEqual(wrong.classes.knock, before.classes.knock, 'the other sounds are untouched');
	assert.deepEqual(before.marks, {right: 2, wrong: 2, unmarked: 2, total: 6}, 'the counts in hand are not changed');
	// It matches what the worker counts after the same mark.
	const marked = captures.map(capture => (capture.id === heard.SHOUT ? {...capture, mark: 'wrong'} : capture));
	assert.deepEqual(wrong, heardPage(marked).counts);
	// Cleared: unmarked again.
	assert.deepEqual(moved(before, byId(heard.KNOCK), 'unmarked').classes.knock, {right: 0, wrong: 0, unmarked: 1, total: 1});
	assert.equal(moved(before, byId(heard.KNOCK), 'right'), before, 'the same mark changes nothing');
	// Deleted: out of its sounds, the marks and its camera.
	const gone = moved(before, byId(heard.BARK), '');
	assert.deepEqual(gone, heardPage(captures.filter(capture => capture.id !== heard.BARK)).counts);
	assert.equal(gone.cameras.yard, 2);
	assert.equal(moved(null, byId(heard.BARK), 'right'), null);
});

test('the filters are in the address and go to the worker by the same names', () => {
	const read = text => filtersOf(new URLSearchParams(text));
	assert.deepEqual(read(''), {camera: '', class: '', mark: ''});
	assert.deepEqual(read('camera=yard&class=glass_break&mark=unmarked'), {camera: 'yard', class: 'glass_break', mark: 'unmarked'});
	assert.deepEqual(read('mark=maybe&camera=Not%20one&class=../x'), {camera: '', class: '', mark: ''}, 'anything else is no filter');
	assert.equal(queryOf(read('')), '');
	assert.equal(queryOf({camera: 'yard', class: '', mark: 'wrong'}), 'camera=yard&mark=wrong');
	assert.equal(queryOf({camera: '', class: 'bark', mark: ''}, {limit: 20}), 'class=bark&limit=20');
	assert.equal(queryOf({camera: 'porch', class: 'horn', mark: 'right'}, {limit: 20, before: heard.HORN}), `camera=porch&class=horn&mark=right&limit=20&before=${heard.HORN}`);
	assert.equal(queryOf(null, {limit: 20}), 'limit=20');
});

test('a capture in words: when, what was heard with its score, and each detection with its level, interference and best guesses', () => {
	const bark = byId(heard.BARK);
	assert.equal(whenOf(bark), 'Jan 12, 05:59:30', 'the digits the worker wrote, whatever the browser\'s zone');
	assert.equal(whenOf({at: 'nonsense'}), '');
	assert.equal(nameOf(bark), 'the 05:59:30 Back yard capture of Jan 12');
	assert.equal(nameOf({id: 'x', camera: 'side'}), 'the side capture');
	assert.deepEqual(heardOf(bark), [{name: 'bark', text: 'Bark 83%'}], 'one sound heard twice, with its best score');
	assert.deepEqual(heardOf(byId(heard.SHOUT)).map(found => found.text), ['Bark 90%', 'Shout 66%']);
	// A loud change is a level and no guess: its score is not shown.
	assert.deepEqual(heardOf(byId(heard.LOUD)).map(found => found.text), ['Loud change']);
	assert.deepEqual(heardOf({classes: ['bark']}).map(found => found.text), ['Bark']);

	const [first, second] = detectionsOf(bark);
	assert.deepEqual(first, {
		key: 0, at: '0:10', seek: 10.4 - LEAD_S, heard: 'Bark 83%', level: 'Level −31.2 dBFS, rise 14.3 dB over its floor of −45.5 dBFS', interference: '',
		guesses: ['Dog 83%', 'Bark 79%', 'Animal 74%', 'Domestic animals, pets 70%', 'Bow-wow 41%']
	});
	assert.deepEqual([second.at, second.seek, second.level], ['0:15', 13.7, 'Level −33.9 dBFS, rise 11.6 dB over its floor of −45.5 dBFS']);
	const [glass] = detectionsOf(byId(heard.GLASS));
	assert.deepEqual([glass.heard, glass.interference, glass.guesses[0]], ['Breaking glass 55%', 'wind', 'Chime 61%']);
	const [loud] = detectionsOf(byId(heard.LOUD));
	assert.deepEqual([loud.heard, loud.at, loud.seek, loud.interference], ['Loud change', '0:03', 1, 'clipping']);
	// A jump never lands before the clip, and a detection without its numbers still has a line.
	assert.deepEqual(detectionsOf({detections: [{offset_ms: 900, class: 'knock', score: 0.5}]}), [{key: 0, at: '0:00', seek: 0, heard: 'Knock 50%', level: '', interference: '', guesses: []}]);
	assert.deepEqual(detectionsOf({}), []);

	assert.equal(clipWords(bark), '20 s clip');
	assert.equal(clipWords(byId(heard.HORN)), '14 s clip, cut short: the stream restarted');
});

test('the question before deleting everything says what goes', () => {
	assert.deepEqual(clearFacts(counts(), heardUsage(captures)), [
		{label: 'Clips and pictures', value: 'about 11 MB'},
		{label: 'Marked right', value: '2', warn: true},
		{label: 'Marked wrong', value: '2', warn: true},
		{label: 'Unmarked', value: '2'}
	]);
	assert.deepEqual(clearFacts(null, null).map(fact => fact.value), ['nothing', '0', '0', '0']);
	assert.equal(markOf({mark: 'right'}), 'right');
	assert.equal(markOf({mark: null}), 'unmarked');
	assert.equal(markOf({mark: 'perhaps'}), 'unmarked');
});

test('a poll puts new captures in their place and leaves every row that did not change as it is', () => {
	const page = (rows, params = '') => heardPage(rows, new URLSearchParams(params));
	const held = page(captures).captures;
	// Nothing new: the same objects, so nothing is drawn again.
	const same = merged(held, page(structuredClone(captures)));
	assert.ok(same.rows.every((row, index) => row === held[index]));
	assert.equal(same.next, null);
	// A new capture comes first; a row that changed elsewhere is replaced, the others are kept.
	const fresh = {...structuredClone(held[0]), id: '20270112-070000-porch', camera: 'porch'};
	const changed = structuredClone(captures).map(capture => (capture.id === heard.GLASS ? {...capture, note: 'Changed elsewhere.'} : capture));
	const now = merged(held, page([fresh, ...changed]));
	assert.deepEqual(now.rows.map(row => row.id), [fresh.id, ...held.map(row => row.id)]);
	assert.equal(now.rows.find(row => row.id === heard.GLASS).note, 'Changed elsewhere.');
	assert.ok(now.rows.find(row => row.id === heard.BARK) === held[0]);
	// One deleted elsewhere is gone.
	assert.deepEqual(merged(held, page(captures.filter(capture => capture.id !== heard.KNOCK))).rows.map(row => row.id), held.map(row => row.id).filter(id => id !== heard.KNOCK));
	assert.deepEqual(merged(held, page([])), {rows: [], next: null});
});

test('a capture marked here stays in a list filtered by mark, and rows older than the answer reaches are left alone', () => {
	const page = (rows, params = '') => heardPage(rows, new URLSearchParams(params));
	// Unmarked only. One of the two is marked right here: the worker no longer lists it, the page still does.
	const held = page(captures, 'mark=unmarked').captures;
	assert.deepEqual(held.map(row => row.id), [heard.BARK, heard.LOUD]);
	const marked = captures.map(capture => (capture.id === heard.BARK ? {...capture, mark: 'right'} : capture));
	const shown = held.map(row => marked.find(capture => capture.id === row.id));
	assert.deepEqual(merged(shown, page(marked, 'mark=unmarked'), {keep: new Set([heard.BARK])}).rows.map(row => row.id), [heard.BARK, heard.LOUD]);
	assert.deepEqual(merged(shown, page(marked, 'mark=unmarked')).rows.map(row => row.id), [heard.LOUD], 'marked elsewhere, it leaves');

	// A long list read two pages deep. The answer to a poll reaches less far than the rows in hand.
	const many = [...captures, ...heardCrowd(40)];
	const first = page(many, 'limit=20');
	const second = page(many, `limit=20&before=${first.next}`);
	const deep = [...first.captures, ...second.captures];
	const fresh = {...structuredClone(captures[0]), id: '20270112-070000-porch', camera: 'porch'};
	const polled = merged(deep, page([fresh, ...many], 'limit=20'), {next: second.next});
	assert.equal(polled.rows.length, 41);
	assert.equal(polled.rows[0].id, fresh.id);
	assert.ok(polled.rows.slice(1).every((row, index) => row === deep[index]), 'the rows in hand keep their objects and their order');
	assert.equal(polled.next, second.next, 'the next page still starts after the oldest row in hand');
	// An answer that reaches as far as the rows in hand brings its own cursor, and the end of the list when it is one.
	assert.equal(merged(deep, page(many, 'limit=40'), {next: 'an older cursor'}).next, deep.at(-1).id);
	assert.equal(merged(deep, page(many.slice(0, 40), 'limit=40'), {next: 'an older cursor'}).next, null);
	// One deleted elsewhere, inside what the answer reaches, is gone; older rows are not doubted.
	const without = many.filter(capture => capture.id !== heard.KNOCK);
	assert.equal(merged(deep, page(without, 'limit=20'), {next: second.next}).rows.length, 39);
});
