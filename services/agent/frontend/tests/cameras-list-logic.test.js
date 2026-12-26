// The Events list without a browser: what a row says, quiet events and
// their runs, days, the day strip, every filter with its count, the search
// and the address. Invented data only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { cleared, href, readEvent, readFilters } from '../src/lib/cameras/address.js';
import { media } from '../src/lib/cameras/api.js';
import {
	GROUPS, PAGE, PAGE_MAX, countsOf, dayWords, days, filtered, filtersOf, found, groupsFor, groupsOf, homeDay, isCorrected, isNight, isQuiet, isWorth,
	kindsOf, lengthWords, levelFor, listed, othersOf, ownerLevel, personOption, placeOf, queryOf, quietWords, runHiding, runWords, saidOf, sentenceOf, stops,
	strip, test as listTest, timeOf, whoOf, whosOf
} from '../src/lib/cameras/list.js';
import { SHORTCUTS, escapeStep, shortcutsFor } from '../src/lib/cameras/shortcuts.js';
import { crowd, events as details, ids, row } from './fixtures-cameras.js';

const events = details.map(row); // the list's rows, newest first
const by = Object.fromEntries(events.map(e => [e.id, e]));
const cameras = [{id: 'porch', name: 'Front porch'}, {id: 'yard', name: 'Back yard'}];
const nameOf = id => cameras.find(cam => cam.id === id)?.name ?? id;
const none = {chosen: {}, look: false, corrected: false, q: '', fold: true};
const list = (filters, options) => listed(events, {...none, ...filters}, {nameOf, ...options});
const idsOf = rows => rows.map(e => e.id);

test('a row says what it holds, who it is and whether it is worth a look', () => {
	assert.deepEqual(kindsOf(by[ids.ARRIVAL]), {person: 1, vehicle: 3, animal: 0});
	assert.deepEqual(kindsOf({labels: {animal: 2}}), {person: 0, vehicle: 0, animal: 2});
	assert.deepEqual(kindsOf({}), {person: 0, vehicle: 0, animal: 0});
	// A verdict's level; none yet while the event is recorded or analysed.
	assert.deepEqual([ids.CONCERN, ids.NIGHT, ids.STREET, ids.NO_VERDICT, ids.RECORDING, ids.ANALYSING].map(id => levelFor(by[id])),
		['concern', 'notable', 'none', 'unknown', '', '']);
	assert.equal(levelFor({state: 'analysed'}), 'unknown', 'a finished event that was never judged');
	// Who: a name, a saved face nobody matched, no face, nobody.
	assert.deepEqual([ids.ARRIVAL, ids.NIGHT, ids.CONCERN, ids.STREET, ids.RECORDING].map(id => whoOf(by[id])),
		['recognised', 'unknown', 'noface', '', '']);
	assert.equal(whoOf({...by[ids.YARD_NEXT], who: 'carried'}), 'carried', 'the worker\'s word wins when it sends one');
	assert.deepEqual(idsOf(events.filter(isWorth)), [ids.NIGHT, ids.CONCERN, ids.AWAY, ids.NO_VERDICT]);
	assert.ok(isWorth({...by[ids.ARRIVAL], names: [], faces: 2}), 'an unknown face in a "No concern" event');
	// Quiet: no concern, nobody and no animal, nothing on the property, no answer from the owner.
	assert.deepEqual(idsOf(events.filter(isQuiet)), [ids.STREET, ids.EMPTY]);
	assert.ok(!isQuiet({...by[ids.STREET], feedback: {right: true}}));
	assert.ok(!isQuiet({...by[ids.STREET], zones: {tags: ['on_driveway']}}), 'a vehicle on the driveway');
	assert.ok(!isQuiet(by[ids.ARRIVAL]), 'a resident coming home keeps a full row');
	assert.equal(quietWords(by[ids.STREET]), '2 vehicles on the street');
	assert.equal(quietWords(by[ids.EMPTY]), 'nothing moved');
	assert.equal(quietWords({clear_labels: {vehicle: 1}}), '1 vehicle passing');
	assert.equal(sentenceOf(by[ids.RECORDING]), 'Recording now.');
	assert.equal(sentenceOf(by[ids.ANALYSING]), 'Being analysed. This takes about a minute.');
	assert.equal(sentenceOf(by[ids.NO_VERDICT]), 'The chat model gave no verdict.');
	assert.equal(sentenceOf(by[ids.ARRIVAL]), 'Resident A came home by car.');
	assert.equal(placeOf(by[ids.NIGHT]), 'at the door');
	assert.equal(placeOf(by[ids.CONCERN]), '');
	assert.equal(timeOf(ids.NIGHT), '03:21');
	assert.deepEqual([44000, 76000, 120000, 400].map(lengthWords), ['44 s', '1 min 16 s', '2 min', '0 s']);
	// Night by the home's clock until the worker says whether it was dark.
	assert.deepEqual(['20270112-032110-porch', '20270112-060300-porch', '20270111-205959-porch', '20270111-210000-porch'].map(id => isNight({id})), [true, false, false, true]);
	assert.equal(isNight({id: ids.NIGHT, night: false}), false);
	// No word of the camera maker's stream names in anything a row says.
	for (const e of events) assert.doesNotMatch([sentenceOf(e), quietWords(e), placeOf(e)].join(' '), /clear|fluent/i);
});

test('a row\'s small picture names its version, and an old row gets the first picture', () => {
	assert.equal(media.small(by[ids.NIGHT]), `/api/camera-events/events/${ids.NIGHT}/thumb.jpg?kind=subject&size=1&v=2027011203211000`);
	assert.match(media.small(by[ids.NIGHT], 2), /kind=subject&size=2&v=2027011203211000$/);
	assert.equal(by[ids.NO_VERDICT].thumbs, undefined);
	assert.equal(media.small(by[ids.NO_VERDICT]), `/api/camera-events/events/${ids.NO_VERDICT}/thumb.jpg`);
});

test('events are grouped by day, and three quiet ones in a row fold into a run', () => {
	const groups = days(events);
	assert.deepEqual(groups.map(g => [g.day, g.events.length, g.worth]), [['20270112', 3, 1], ['20270111', 5, 0], ['20270110', 3, 3]]);
	assert.ok(groups.every(g => g.items.every(item => item.type === 'event')), 'two quiet events are not a run');
	// A long, mostly quiet history.
	const long = crowd(120).map(row);
	const folded = days(long);
	const runs = folded.flatMap(g => g.items).filter(item => item.type === 'run');
	assert.ok(runs.length > 5);
	for (const run of runs) {
		assert.ok(run.events.length >= 3 && run.events.every(isQuiet));
		assert.equal(new Set(run.events.map(e => e.id.slice(0, 8))).size, 1, 'a run stays within its day');
		assert.equal(run.moving + run.still, run.events.length);
		assert.equal(run.key, run.events.at(-1).id);
		assert.equal(run.from, timeOf(run.events.at(-1).id));
		assert.equal(run.to, timeOf(run.events[0].id));
	}
	const loose = folded.flatMap(g => g.items).filter(item => item.type === 'event' && item.quiet);
	assert.ok(loose.length > 0, 'one or two quiet events between others stay rows');
	// Every event is in exactly one place, in the list's order.
	const flat = folded.flatMap(g => g.items).flatMap(item => (item.type === 'run' ? item.events : [item.event]));
	assert.deepEqual(idsOf(flat), idsOf(long));
	assert.equal(runWords({moving: 2, still: 1}), '2 with vehicles passing, 1 with nothing moving');
	assert.equal(runWords({moving: 0, still: 4}), '4 with nothing moving');
	// "Fold quiet" off: no runs. A run that was opened says so.
	assert.equal(days(long, {fold: false}).flatMap(g => g.items).filter(item => item.type === 'run').length, 0);
	const opened = days(long, {unfolded: new Set([runs[0].key])}).flatMap(g => g.items).find(item => item.type === 'run');
	assert.ok(opened.unfolded);
	assert.equal(runHiding(folded, runs[0].events[1].id).key, runs[0].key);
	assert.equal(runHiding(days(long, {unfolded: new Set([runs[0].key])}), runs[0].events[1].id), undefined);
	// The keyboard stops at rows and runs; an opened run's rows are stops too.
	const closed = stops(folded);
	assert.equal(closed.filter(stop => stop.type === 'run').length, runs.length);
	assert.equal(closed.filter(stop => stop.type === 'event').length, long.length - runs.reduce((sum, run) => sum + run.events.length, 0));
	assert.equal(stops(days(long, {unfolded: new Set([runs[0].key])})).length, closed.length + runs[0].events.length);
});

test('days are named on the home\'s clock', () => {
	// 06:10 at home on 12 January, which is the 13th already in Tokyo.
	const today = homeDay(events, Date.UTC(2027, 0, 12, 14, 10));
	assert.equal(today, '20270112');
	assert.equal(homeDay(events, Date.UTC(2027, 0, 12, 7, 59)), '20270111', 'one minute before midnight at home');
	assert.deepEqual(dayWords('20270112', today), {title: 'Today', date: 'Tue 12 Jan'});
	assert.deepEqual(dayWords('20270111', today), {title: 'Yesterday', date: 'Mon 11 Jan'});
	assert.deepEqual(dayWords('20270110', today), {title: 'Sunday', date: 'Sun 10 Jan'});
	assert.deepEqual(dayWords('20261231', today), {title: 'Thursday', date: 'Thu 31 Dec 2026'});
});

test('the day strip has a lane per camera and a tick per event', () => {
	const lanes = strip(days(events)[2].events, cameras);
	assert.deepEqual(lanes.map(lane => [lane.name, lane.ticks.length]), [['Front porch', 1], ['Back yard', 2]]);
	assert.deepEqual(lanes[1].ticks.map(tick => tick.tone), ['concern', 'notable']);
	assert.equal(Math.round(lanes[1].ticks[0].at * 86400), 23 * 3600 + 14 * 60);
	assert.equal(strip([by[ids.ARRIVAL]], cameras)[0].ticks[0].tone, 'person');
	assert.equal(strip([by[ids.STREET]], cameras)[0].ticks[0].tone, '');
	// An event of a camera that is no longer watched still gets a lane.
	assert.deepEqual(strip([{...by[ids.STREET], camera: 'shed'}], cameras).map(lane => lane.id), ['porch', 'yard', 'shed']);
});

test('each filter narrows the list, and each chip counts what it would show', () => {
	const all = list({});
	assert.equal(all.matching.length, 11);
	assert.equal(all.worth, 4);
	assert.equal(all.look, 4);
	assert.deepEqual(all.counts.level, {concern: 1, notable: 2, none: 5, unknown: 1});
	assert.deepEqual(all.counts.has, {person: 8, vehicle: 3, animal: 2});
	assert.deepEqual(all.counts.tag, {at_door: 2, on_property: 0, on_driveway: 2, crossed_onto: 2, crossed_off: 0,
		came_out: 0, went_in: 0, came_into_view: 0, went_out_of_view: 0, on_street: 3});
	// One chip of each group.
	assert.deepEqual(idsOf(list({chosen: {level: ['concern']}}).matching), [ids.CONCERN]);
	assert.deepEqual(idsOf(list({chosen: {level: ['notable']}}).matching), [ids.NIGHT, ids.AWAY]);
	assert.deepEqual(idsOf(list({chosen: {level: ['unknown']}}).matching), [ids.NO_VERDICT]);
	assert.equal(list({chosen: {level: ['none']}}).matching.length, 5);
	assert.deepEqual(idsOf(list({chosen: {has: ['animal']}}).matching), [ids.ANALYSING, ids.YARD_NEXT]);
	assert.deepEqual(idsOf(list({chosen: {has: ['vehicle']}}).matching), [ids.NIGHT, ids.ARRIVAL, ids.STREET]);
	assert.equal(list({chosen: {has: ['person']}}).matching.length, 8);
	assert.deepEqual(idsOf(list({chosen: {who: ['recognised']}}).matching), [ids.YARD_FIRST, ids.ARRIVAL]);
	assert.deepEqual(idsOf(list({chosen: {who: [personOption('Resident A')]}}).matching), [ids.YARD_FIRST, ids.ARRIVAL]);
	assert.deepEqual(idsOf(list({chosen: {who: [personOption('Resident B')]}}).matching), []);
	assert.deepEqual(idsOf(list({chosen: {who: ['unknown']}}).matching), [ids.NIGHT]);
	assert.deepEqual(idsOf(list({chosen: {who: ['noface']}}).matching), [ids.YARD_NEXT, ids.CONCERN, ids.AWAY, ids.NO_VERDICT]);
	assert.deepEqual(idsOf(list({chosen: {tag: ['at_door']}}).matching), [ids.NIGHT, ids.ARRIVAL]);
	assert.deepEqual(idsOf(list({chosen: {tag: ['on_street']}}).matching), [ids.ARRIVAL, ids.STREET, ids.NO_VERDICT]);
	assert.equal(list({chosen: {cam: ['yard']}}).matching.length, 5);
	assert.deepEqual(idsOf(list({look: true}).matching), [ids.NIGHT, ids.CONCERN, ids.AWAY, ids.NO_VERDICT]);
	// "Or" within a group, "and" between groups.
	assert.deepEqual(idsOf(list({chosen: {level: ['concern', 'notable']}}).matching), [ids.NIGHT, ids.CONCERN, ids.AWAY]);
	const yardPeople = list({chosen: {cam: ['yard'], level: ['concern', 'notable']}});
	assert.deepEqual(idsOf(yardPeople.matching), [ids.CONCERN, ids.AWAY]);
	// A chip's count leaves out its own group and keeps the others, the lead chip and the search.
	assert.deepEqual(yardPeople.counts.level, {concern: 1, notable: 1, none: 2, unknown: 0});
	assert.deepEqual(yardPeople.counts.cam, {});
	const groups = groupsFor(events, cameras);
	const counted = listed(events, {...none, chosen: {level: ['concern', 'notable']}}, {groups, nameOf});
	assert.deepEqual(counted.counts.cam, {porch: 1, yard: 2});
	assert.deepEqual(counted.counts.who, {recognised: 0, [personOption('Resident A')]: 0, unknown: 1, noface: 2});
	const looking = listed(events, {...none, look: true, chosen: {cam: ['porch']}}, {groups, nameOf});
	assert.equal(looking.look, 2);
	assert.deepEqual(looking.counts.cam, {porch: 2, yard: 2});
	assert.deepEqual(looking.counts.level, {concern: 0, notable: 1, none: 0, unknown: 1});
	assert.equal(listed(events, {...none, q: 'yard', chosen: {level: ['none']}}, {groups, nameOf}).counts.level.concern, 1);
	// The open event stays in the list, in its place, when the filters would hide it.
	const kept = list({chosen: {level: ['concern']}}, {open: ids.EMPTY});
	assert.deepEqual(idsOf(kept.shown), [ids.EMPTY, ids.CONCERN]);
	assert.deepEqual(idsOf(kept.matching), [ids.CONCERN]);
	assert.equal(list({chosen: {cam: ['attic']}}).shown.length, 0);
	assert.ok(filtered({...none, look: true}) && filtered({...none, q: 'x'}) && filtered({...none, chosen: {cam: ['yard']}}));
	assert.ok(!filtered({...none, fold: false}), 'folding is not a filter');
});

test('the Who and Camera menus grow with what the events hold', () => {
	const groups = groupsFor(events, cameras);
	const who = groups.find(g => g.id === 'who').options;
	assert.deepEqual(who.map(o => o.label), ['Anyone recognised', 'Resident A', 'Unknown face', 'No usable face']);
	assert.deepEqual(groups.find(g => g.id === 'cam').options, [{value: 'porch', label: 'Front porch'}, {value: 'yard', label: 'Back yard'}]);
	// A name with a comma survives the address, which separates values by commas.
	assert.equal(personOption('Doe, Jane'), 'is:Doe%2C%20Jane');
	const comma = groupsFor([{...by[ids.ARRIVAL], names: ['Doe, Jane']}], cameras).find(g => g.id === 'who').options[1];
	assert.deepEqual([comma.value, comma.label], ['is:Doe%2C%20Jane', 'Doe, Jane']);
	// "Name carried over" is offered once a row says so; a camera that left and a choice from the address stay listed.
	const later = groupsFor([{...by[ids.YARD_NEXT], who: 'carried', camera: 'shed'}], cameras, {cam: ['attic'], who: [personOption('Resident B')]});
	assert.deepEqual(later.find(g => g.id === 'who').options.map(o => o.label), ['Anyone recognised', 'Resident B', 'Name carried over', 'Unknown face', 'No usable face']);
	assert.deepEqual(later.find(g => g.id === 'cam').options.map(o => o.value), ['porch', 'yard', 'shed', 'attic']);
	assert.deepEqual(GROUPS.map(g => g.id), ['level', 'has', 'who', 'tag', 'cam']);
});

test('the search looks at names, cameras, reasons, kinds and places', () => {
	const hits = q => idsOf(list({q}).matching);
	assert.deepEqual(hits('resident a'), [ids.YARD_NEXT, ids.YARD_FIRST, ids.ARRIVAL]);
	assert.deepEqual(hits('RESIDENT car'), [ids.ARRIVAL]);
	assert.deepEqual(hits('delivery'), [ids.NIGHT]);
	assert.equal(hits('back yard').length, 5);
	assert.deepEqual(hits('porch door'), [ids.NIGHT, ids.ARRIVAL]);
	assert.deepEqual(hits('animal'), [ids.ANALYSING, ids.YARD_NEXT]);
	assert.deepEqual(hits('nothing moved'), [ids.EMPTY]);
	assert.deepEqual(hits('unknown'), [ids.NIGHT]);
	assert.deepEqual(hits('zebra'), []);
	assert.equal(hits('   ').length, 11);
	assert.ok(found(by[ids.NIGHT], 'porch', nameOf) && !found(by[ids.NIGHT], 'yard', nameOf));
});

test('the address holds the open event, the filters and the search, and drops what it cannot read', () => {
	const read = query => readFilters(new URLSearchParams(query));
	assert.deepEqual(read(''), none);
	assert.deepEqual(read('level=notable,concern&has=person&who=unknown,is:Resident%2520A&tag=at_door&cam=porch&look=1&q=parcel&fold=0'), {
		chosen: {level: ['notable', 'concern'], has: ['person'], who: ['unknown', 'is:Resident%20A'], tag: ['at_door'], cam: ['porch']},
		look: true, corrected: false, q: 'parcel', fold: false
	});
	assert.deepEqual(read('level=loud,concern&has=ghost&tag=&look=yes&corrected=yes&fold=1&quiet=1'), {...none, chosen: {level: ['concern']}});
	assert.deepEqual(read('corrected=1'), {...none, corrected: true});
	assert.equal(read('q=' + 'x'.repeat(300)).q.length, 100);
	assert.deepEqual(read('cam=' + 'y'.repeat(101)).chosen, {});
	assert.equal(readEvent(new URLSearchParams('event=20270111-174400-yard')), '20270111-174400-yard');
	assert.equal(readEvent(new URLSearchParams('event=../../health')), '');

	// Every filter makes the round trip through the address.
	const url = new URL('http://dash/cameras');
	const set = {chosen: {level: ['notable', 'concern'], has: ['animal'], who: ['recognised', personOption('Doe, Jane')], tag: ['on_driveway'], cam: ['yard', 'porch']}, look: true, corrected: true, q: 'two words', fold: false};
	const there = href(url, set);
	assert.deepEqual(readFilters(new URL('http://dash' + there).searchParams), set);
	assert.deepEqual(readFilters(new URL('http://dash' + href(new URL('http://dash' + there), {})).searchParams), set);
	assert.equal(href(url, {chosen: {cam: ['yard']}, fold: false}), '/cameras?cam=yard&fold=0');
	assert.equal(href(url, {q: '   '}), '/cameras');
	// The page's other parameters stay; a filter at its default and the old "quiet" leave.
	const busy = new URL('http://dash/cameras?cam=yard&event=20270111-174400-yard&from=push&quiet=1');
	assert.equal(href(busy, {event: ''}), '/cameras?cam=yard&from=push');
	assert.equal(href(busy, {look: true}), '/cameras?cam=yard&event=20270111-174400-yard&from=push&look=1');
	assert.equal(href(busy, {corrected: true}), '/cameras?cam=yard&event=20270111-174400-yard&from=push&corrected=1');
	assert.equal(href(new URL('http://dash/cameras?corrected=1&look=1'), {corrected: false}), '/cameras?look=1');
	assert.equal(cleared(new URL('http://dash/cameras?cam=yard&look=1&corrected=1&q=a&fold=0&event=20270111-174400-yard')), '/cameras?fold=0&event=20270111-174400-yard');
	assert.equal(PAGE, 50);
});

test('Esc steps back from the nearest thing first, one step per press', () => {
	const all = { full: true, theatre: true, selected: true, open: true };
	assert.equal(escapeStep(all), 'full');
	assert.equal(escapeStep({ ...all, full: false }), 'theatre');
	assert.equal(escapeStep({ ...all, full: false, theatre: false }), 'selection');
	assert.equal(escapeStep({ open: true }), 'event');
	assert.equal(escapeStep({ selected: true }), 'selection');
	assert.equal(escapeStep({}), '');
	assert.equal(escapeStep(), '');
});

test('the shortcut list names every key once per part of the page', () => {
	const events = SHORTCUTS.filter(section => !section.view);
	assert.deepEqual(events.map(section => section.title), ['The list', 'Selecting', 'The open event', 'The player']);
	// A letter means one thing on the page: the list's and the view's keys do not overlap.
	const letters = events.flatMap(section => section.keys.flatMap(line => line.keys.filter(key => /^[a-z]$/i.test(key))));
	assert.equal(new Set(letters).size, letters.length, letters.join(' '));
	for (const key of ['j', 'k', 'o', 'x', 'r', 'w', 't', 'f', 'z', 'c', 'b', 'p', 'm']) assert.ok(letters.includes(key), key);
	// The Zones editor's keys are in the same sheet, and first when it is opened there.
	const zones = SHORTCUTS.filter(section => section.view === 'zones');
	assert.deepEqual(zones.map(section => section.title), ['Zones: drawing a shape', 'Zones: a chosen shape', 'Zones: the picture and your changes']);
	const zoneKeys = zones.flatMap(section => section.keys.flatMap(line => line.keys));
	for (const key of ['Space', 'Enter', 'Backspace', 'Esc', 'Tab', 'Insert', 'n', 'Delete', '+', '-', '0', 'Ctrl Z', 'Ctrl Shift Z', '?']) assert.ok(zoneKeys.includes(key), key);
	assert.deepEqual(shortcutsFor().map(section => section.title), SHORTCUTS.map(section => section.title), 'Events first on Events');
	assert.deepEqual(shortcutsFor('zones').map(section => section.title).slice(0, 3), zones.map(section => section.title), 'Zones first on Zones');
	assert.equal(shortcutsFor('zones').length, SHORTCUTS.length, 'and nothing is left out');
	// Within a section a description is said once (the sheet keys its lines by it).
	for (const section of SHORTCUTS) assert.equal(new Set(section.keys.map(line => line.what)).size, section.keys.length, section.title);
});

// --- The worker's list: its query, its counts, what its rows say -----------

test('the filters go to the worker under the address\'s own names, and come back the same', () => {
	assert.equal(queryOf(none), '', 'no filter, no query');
	assert.equal(queryOf({...none, fold: false}), '', 'folding is a way of showing, not a question for the worker');
	assert.equal(queryOf({chosen: {level: ['notable', 'concern'], cam: ['yard']}, look: true, q: '  two words ', fold: true}),
		'level=notable%2Cconcern&cam=yard&look=1&q=two+words');
	assert.equal(queryOf({...none, chosen: {who: [personOption('Doe, Jane')], has: []}}), 'who=is%3ADoe%252C%2520Jane');
	// Out and back: every group, the lead chip and the search.
	const sets = [
		none,
		{chosen: {level: ['notable', 'concern'], has: ['animal'], who: ['recognised', personOption('Doe, Jane')], tag: ['on_driveway', 'at_door'], cam: ['yard', 'porch']}, look: true, corrected: true, q: 'two words'},
		{chosen: {who: ['carried', 'unknown', 'noface']}, look: false, corrected: false, q: 'porch'},
		{chosen: {cam: ['attic']}, look: true, corrected: false, q: ''},
		{chosen: {}, look: false, corrected: true, q: ''}
	];
	for (const set of sets) {
		const back = filtersOf(new URLSearchParams(queryOf({...set, fold: true})));
		assert.deepEqual(back, {chosen: set.chosen, look: set.look, corrected: set.corrected, q: set.q});
		assert.equal(queryOf(back), queryOf(set), 'and the same query again');
	}
	assert.deepEqual(filtersOf(new URLSearchParams('look=yes&corrected=yes&level=&q=')), {chosen: {}, look: false, corrected: false, q: ''});
	assert.equal(queryOf({...none, corrected: true}), 'corrected=1', 'the worker\'s own name for it');
	// It is the address's own writing: what the page shows is what the worker is asked for.
	const address = new URL('http://dash' + href(new URL('http://dash/cameras?event=20270111-174400-yard&fold=0'), sets[1]));
	const asked = new URLSearchParams(queryOf(readFilters(address.searchParams)));
	for (const [key, value] of asked) assert.equal(address.searchParams.get(key), value, key);
	assert.deepEqual([...asked.keys()], ['level', 'has', 'who', 'tag', 'cam', 'look', 'corrected', 'q']);
	assert.deepEqual(filtersOf(asked), {chosen: sets[1].chosen, look: true, corrected: true, q: 'two words'});
	assert.equal(PAGE, 50);
	assert.equal(PAGE_MAX, 500);
});

test('the counts worked out for a set of rows are those of the list: totals, chips, days, people and cameras', () => {
	const history = [...details, ...crowd(400, Date.UTC(2027, 0, 10, 18, 0))].map(row).sort((a, b) => (a.id < b.id ? 1 : -1));
	const sets = [
		none, {...none, look: true}, {...none, q: 'resident'}, {...none, chosen: {level: ['concern', 'notable']}},
		{...none, chosen: {has: ['person'], cam: ['porch']}}, {chosen: {who: ['recognised'], tag: ['at_door']}, look: false, q: 'home'},
		{...none, chosen: {who: [personOption('Resident B'), 'unknown']}, look: true}, {...none, chosen: {cam: ['attic']}}
	];
	for (const filters of sets) {
		const counts = countsOf(history, filters, nameOf);
		const shown = listed(history, filters, {nameOf, groups: groupsFor(history, cameras, filters.chosen)});
		const words = queryOf({...filters, fold: true}) || 'no filter';
		assert.equal(counts.total, history.length, words);
		assert.equal(counts.matched, shown.matching.length, words);
		assert.equal(counts.worth, shown.worth, words);
		assert.equal(counts.look, shown.look, words);
		assert.equal(counts.bytes, shown.matching.reduce((sum, e) => sum + e.bytes, 0), words);
		// Every choice the page offers has the count the page would work out itself.
		for (const [group, options] of Object.entries(shown.counts)) {
			for (const [option, n] of Object.entries(options)) assert.equal(counts.groups[group][option] ?? 0, n, `${words}: ${group} ${option}`);
		}
		// The days, newest first, add up to the matches; a day's "worth a look" is what days() says.
		assert.deepEqual(counts.days, days(shown.matching).map(day => ({day: day.day, events: day.events.length, worth: day.worth})), words);
		assert.equal(counts.days.reduce((sum, day) => sum + day.events, 0), counts.matched);
		assert.equal(counts.days.reduce((sum, day) => sum + day.worth, 0), counts.worth);
	}
	// What the choices can be comes from every row, whatever the filters.
	const narrow = countsOf(history, {...none, chosen: {cam: ['attic']}}, nameOf);
	assert.equal(narrow.matched, 0);
	assert.deepEqual(narrow.days, []);
	assert.deepEqual(narrow.people, ['Resident A', 'Resident B']);
	assert.deepEqual(narrow.cameras, ['porch', 'yard']);
	assert.equal(narrow.groups.cam.porch + narrow.groups.cam.yard, history.length, 'a group\'s own choice does not narrow its counts');
	assert.deepEqual(countsOf([], none), {total: 0, matched: 0, worth: 0, look: 0, corrected: 0, bytes: 0, groups: countsOf([], none).groups, days: [], people: [], cameras: []});
	// With the search, the camera's name is what the owner types.
	assert.equal(countsOf(history, {...none, q: 'back yard'}, nameOf).matched, history.filter(e => e.camera === 'yard').length);
});

test('the menus are built from what the worker knows of every stored event', () => {
	const known = {people: ['Resident B', 'Resident A', 'Resident B'], cameras: ['yard', 'shed'], carried: false};
	const groups = groupsOf(known, cameras);
	const labels = id => groups.find(group => group.id === id).options.map(option => option.label);
	assert.deepEqual(labels('who'), ['Anyone recognised', 'Resident A', 'Resident B', 'Unknown face', 'No usable face'], 'people once each, by name');
	assert.deepEqual(groups.find(group => group.id === 'cam').options, [{value: 'porch', label: 'Front porch'}, {value: 'yard', label: 'Back yard'}, {value: 'shed', label: 'shed'}],
		'the watched cameras first, then one that has events and is no longer watched');
	assert.deepEqual(groups.filter(group => !['who', 'cam'].includes(group.id)), GROUPS.filter(group => !['who', 'cam'].includes(group.id)));
	// "Name carried over" once the worker has counted one, or while it is chosen. Choices from the address stay offered.
	assert.ok(groupsOf({...known, carried: true}, cameras).find(group => group.id === 'who').options.some(option => option.value === 'carried'));
	const chosen = groupsOf({}, cameras, {who: ['carried', personOption('Doe, Jane')], cam: ['attic']});
	assert.deepEqual(chosen.find(group => group.id === 'who').options.map(option => option.label), ['Anyone recognised', 'Doe, Jane', 'Name carried over', 'Unknown face', 'No usable face']);
	assert.deepEqual(chosen.find(group => group.id === 'cam').options.map(option => option.value), ['porch', 'yard', 'attic']);
	assert.deepEqual(groupsOf({}, []).find(group => group.id === 'cam').options, []);
	// From rows in hand it is the same thing.
	assert.deepEqual(groupsFor(events, cameras), groupsOf({people: ['Resident A'], cameras: ['porch', 'yard'], carried: false}, cameras));
});

test('an event with a recognised and an unknown person is both, when the worker says so', () => {
	const both = {...by[ids.ARRIVAL], who: 'recognised', whos: ['recognised', 'unknown']};
	assert.deepEqual(whosOf(both), ['recognised', 'unknown']);
	assert.equal(whoOf(both), 'recognised', 'the row shows the recognised one');
	assert.equal(levelFor(both), 'none');
	assert.ok(isWorth(both), 'an unknown face is worth a look whoever else is there');
	assert.ok(!isWorth(by[ids.ARRIVAL]));
	assert.ok(!isQuiet(both));
	// The Who chips and the search see both.
	const set = [both, by[ids.STREET]];
	const who = option => idsOf(listed(set, {...none, chosen: {who: [option]}}, {nameOf}).matching);
	assert.deepEqual(who('unknown'), [both.id]);
	assert.deepEqual(who('recognised'), [both.id]);
	assert.deepEqual(who('noface'), []);
	assert.deepEqual(idsOf(listed(set, {...none, q: 'unknown'}, {nameOf}).matching), [both.id]);
	assert.equal(listed(set, none, {nameOf}).look, 1);
	assert.equal(countsOf(set, none, nameOf).groups.who.unknown, 1);
	// Without `whos` it is the one kind a row can tell, or none.
	assert.deepEqual([ids.ARRIVAL, ids.NIGHT, ids.CONCERN, ids.STREET, ids.RECORDING].map(id => whosOf(by[id])), [['recognised'], ['unknown'], ['noface'], [], []]);
	assert.deepEqual(whosOf({...by[ids.YARD_NEXT], who: 'carried'}), ['carried']);
	assert.deepEqual(whosOf({...by[ids.STREET], whos: []}), []);
	assert.ok(isWorth({...by[ids.STREET], whos: ['noface', 'unknown']}) && !isWorth({...by[ids.STREET], whos: ['noface', 'carried']}));
	// A name carried over is "recognised" for the chip only when the worker says so.
	const carried = {...by[ids.YARD_NEXT], who: 'carried', whos: ['carried'], carried: ['Resident A']};
	assert.ok(listTest(carried, 'who', 'carried') && !listTest(carried, 'who', 'recognised') && listTest(carried, 'who', personOption('Resident A')));
});

test('what the owner corrected: its own filter and count, the level shown as theirs, and something that is no animal under no kind', () => {
	// As the worker serves them: a level the owner said, a rejected name, and a cat the owner called no animal.
	const said = {...by[ids.NIGHT], verdict: {...by[ids.NIGHT].verdict, level: 'none', model: by[ids.NIGHT].verdict.level, owner: true},
		feedback: {right: false, should: 'none', note: ''}, corrected: {what: ['should']}};
	const renamed = {...by[ids.YARD_NEXT], corrected: {what: ['identity']}};
	const thing = {...by[ids.STREET], labels: {animal: 1}, clear_labels: {object: 1}, kinds: {person: 0, vehicle: 0, animal: 0}, names: [],
		verdict: {level: 'none', reason: 'The owner said that what moved here is not an animal.', by: 'rule:owner_not_an_animal'},
		thumbs: {v: 'abcdef0123456789', shows: 'subject', label: 'object', box: [0.2, 0.2, 0.4, 0.6]}, corrected: {what: ['species']}};
	const rows = events.map(e => ({[ids.NIGHT]: said, [ids.YARD_NEXT]: renamed, [ids.STREET]: thing})[e.id] ?? e);
	const mine = [said, renamed, thing].map(e => e.id).toSorted().reverse();
	const of = filters => listed(rows, {...none, ...filters}, {nameOf});

	assert.deepEqual(rows.filter(isCorrected).map(e => e.id), mine);
	// The filter is "and" with the others, and its count is what it would show with them as they are.
	assert.deepEqual(idsOf(of({corrected: true}).matching), mine);
	assert.equal(of({}).corrected, 3);
	assert.equal(of({corrected: true}).corrected, 3, 'pressed, it counts what is listed');
	assert.equal(of({chosen: {cam: [said.camera]}}).corrected, rows.filter(e => isCorrected(e) && e.camera === said.camera).length);
	assert.equal(of({chosen: {has: ['animal']}}).corrected, rows.filter(e => isCorrected(e) && kindsOf(e).animal).length);
	assert.equal(of({corrected: true, look: true}).matching.length, mine.filter(id => isWorth(rows.find(e => e.id === id))).length);
	assert.equal(of({q: 'not an animal'}).corrected, 1);
	// The other chips count within it.
	assert.equal(of({corrected: true}).counts.level.none, [said, renamed, thing].filter(e => levelFor(e) === 'none').length);
	assert.equal(of({corrected: true}).look, [said, renamed, thing].filter(isWorth).length);
	assert.equal(countsOf(rows, {...none, corrected: true}, nameOf).matched, 3);
	assert.equal(countsOf(rows, none, nameOf).corrected, 3);
	assert.equal(countsOf(events, none, nameOf).corrected, 0);
	assert.equal(filtered({...none, corrected: true}), true, '"Clear filters" is offered');

	// The owner's level is the row's level: its chip, its tick, and whether it is worth a look.
	assert.equal(levelFor(said), 'none');
	assert.equal(isWorth(said), isWorth({...said, verdict: {level: 'none'}}));
	assert.deepEqual(ownerLevel(said), {level: 'none', model: by[ids.NIGHT].verdict.level, words: `Your answer: No concern. The chat model said ${{concern: 'Concern', notable: 'Notable'}[by[ids.NIGHT].verdict.level]}.`});
	assert.equal(ownerLevel({verdict: {level: 'concern', model: null, owner: true}}).words, 'Your answer: Concern. There was no verdict.');
	assert.equal(ownerLevel({verdict: {level: 'none', model: 'none', owner: true, by: 'rule:nothing_moving'}}).words, 'Your answer: No concern. A rule said No concern too.');
	assert.equal(ownerLevel(by[ids.NIGHT]), null);
	assert.equal(ownerLevel({}), null);
	// A corrected event is never one of the quiet ones, as in the worker.
	assert.equal(isQuiet({...by[ids.STREET]}), true);
	assert.equal(isQuiet({...by[ids.STREET], corrected: {what: ['should']}}), false);
	assert.equal(isQuiet(thing), false);

	// What is no animal is none of the three kinds: no chip lists it, no count has it, the search does not call it one.
	assert.deepEqual(kindsOf(thing), {person: 0, vehicle: 0, animal: 0});
	assert.deepEqual(kindsOf({clear_labels: {object: 2, animal: 1}}), {person: 0, vehicle: 0, animal: 1});
	assert.equal(othersOf(thing), 1);
	assert.equal(othersOf({clear_labels: {object: 2, animal: 1}}), 2);
	assert.equal(othersOf(by[ids.NIGHT]), 0);
	assert.equal(othersOf({}), 0);
	for (const kind of ['person', 'vehicle', 'animal']) assert.equal(listTest(thing, 'has', kind), false, kind);
	assert.equal(of({}).counts.has.animal, rows.filter(e => kindsOf(e).animal).length);
	assert.equal(found(thing, 'animal'), true, 'only by the sentence that says it is not one');
	assert.equal(found({...thing, verdict: {level: 'none', reason: 'Nothing of note.'}}, 'animal'), false);
	assert.equal(whoOf(thing), '');

	// The end of a row says what the owner said.
	assert.equal(saidOf(by[ids.NIGHT]), '');
	assert.equal(saidOf({feedback: {right: true}}), 'you said right');
	assert.equal(saidOf({feedback: {right: false}}), 'you said wrong');
	assert.equal(saidOf({feedback: {right: null, note: 'x'}}), 'you said noted');
	assert.equal(saidOf(said), '', 'the level is marked as theirs beside the badge');
	assert.equal(saidOf(renamed), 'you corrected who it was');
	assert.equal(saidOf({...thing, feedback: {right: false}}), 'you said wrong · you corrected what it was');
	assert.equal(saidOf({corrected: {what: ['should', 'identity', 'species']}, feedback: {right: false, should: 'none'}}), 'you corrected who it was and what it was');
});
