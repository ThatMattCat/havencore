// The logic of the shared parts in src/lib/ui. No browser.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { any, counts, passes, read, toggle, write } from '../src/lib/ui/chips.js';
import { LEVEL_WORDS, whoWords } from '../src/lib/ui/words.js';

const groups = [
	{id: 'level', options: [{value: 'concern'}, {value: 'notable'}, {value: 'none'}]},
	{id: 'has', options: [{value: 'person'}, {value: 'vehicle'}]},
	{id: 'who', open: true, options: []}
];
const items = [
	{level: 'none', has: ['vehicle']}, {level: 'none', has: ['person', 'vehicle']}, {level: 'notable', has: ['person']},
	{level: 'concern', has: ['person']}, {level: 'none', has: []}
];
const test_ = (item, group, option) => (group === 'level' ? item.level === option : item.has.includes(option));

test('a chip is chosen and dropped, and an empty group leaves the filter', () => {
	let chosen = toggle({}, 'level', 'notable');
	chosen = toggle(chosen, 'level', 'concern');
	assert.deepEqual(chosen, {level: ['notable', 'concern']});
	assert.ok(any(chosen));
	chosen = toggle(toggle(chosen, 'level', 'notable'), 'level', 'concern');
	assert.deepEqual(chosen, {});
	assert.equal(any(chosen), false);
});

test('choices are "or" within a group and "and" between groups', () => {
	const chosen = {level: ['notable', 'concern'], has: ['person']};
	assert.deepEqual(items.map(item => passes(item, chosen, test_)), [false, false, true, true, false]);
	assert.deepEqual(items.map(item => passes(item, {has: ['person', 'vehicle']}, test_)), [true, true, true, true, false]);
	assert.ok(items.every(item => passes(item, {}, test_)));
});

test('a count is what the chip would show with the other groups as they are', () => {
	const result = counts(items, groups.slice(0, 2), {level: ['none'], has: ['person']}, test_);
	// Verdict counts look at events with a person; Contains counts at "No concern" events.
	assert.deepEqual(result.level, {concern: 1, notable: 1, none: 1});
	assert.deepEqual(result.has, {person: 1, vehicle: 2});
	assert.deepEqual(counts(items, groups.slice(0, 2), {}, test_).level, {concern: 1, notable: 1, none: 3});
});

test('the address holds one parameter per group and drops what it does not know', () => {
	const params = new URLSearchParams('level=notable,concern,made-up&has=&who=person-a&event=20270112-032110-porch');
	const chosen = read(groups, params);
	assert.deepEqual(chosen, {level: ['notable', 'concern'], who: ['person-a']});
	const next = write(groups, toggle(chosen, 'level', 'notable'), params);
	assert.equal(next.get('level'), 'concern');
	assert.equal(next.get('event'), '20270112-032110-porch', 'other parameters stay');
	assert.equal(write(groups, {}, next).has('level'), false);
});

test('badges and identity chips always carry a word', () => {
	assert.deepEqual(Object.values(LEVEL_WORDS), ['Concern', 'Notable', 'No concern', 'No verdict']);
	assert.equal(whoWords('recognised', 'Resident A'), 'Resident A');
	assert.equal(whoWords('recognised', 'Resident A', true), 'Recognised');
	assert.equal(whoWords('carried', 'Resident A'), 'Resident A, carried over');
	assert.equal(whoWords('unknown'), 'Unknown');
	assert.equal(whoWords('noface'), 'No usable face');
	assert.equal(whoWords('unchecked'), 'Not checked');
});
