// The words for camera notifications: what a decision says on the settings
// page and beside an event's verdict. Invented data only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { channelMark, channelWords, clockChoices, dayRows, dayWords, heldWords, markOf, quietWords, replayWords, same, whenWords } from '../src/lib/cameras/notify.js';

const sent = (extra = {}) => ({send: true, reason: 'first', note: null, devices: ['Phone'], previous_level: null, more: 0, delivery: null, ...extra});
const held = (reason) => ({send: false, reason, note: null, devices: [], previous_level: null, more: 0, delivery: null});

test('one line says whether an event notified, in the words of its mode', () => {
	assert.deepEqual(markOf({phone: sent(), speaker: held('channel_off')}, 'shadow'), {sent: true, text: 'Would have notified: phone'});
	assert.deepEqual(markOf({phone: sent(), speaker: sent()}, 'shadow'), {sent: true, text: 'Would have notified: phone and speaker'});
	assert.deepEqual(markOf({phone: sent(), speaker: held('quiet_hours')}, 'live'), {sent: true, text: 'Notified: phone'});
	assert.deepEqual(markOf({phone: sent({reason: 'test'})}, 'test'), {sent: true, text: 'Test sent: phone'});
	assert.equal(markOf({}, 'shadow'), null);
	assert.equal(markOf(null, 'shadow'), null);
});

test('an event that did not notify gives the reason that got furthest', () => {
	assert.equal(markOf({phone: held('quiet_hours'), speaker: held('channel_off')}, 'shadow').text, 'Not notified: quiet hours');
	assert.equal(markOf({phone: held('below_level'), speaker: held('channel_off')}, 'shadow').text, 'Not notified: its level is not one that notifies');
	assert.equal(markOf({phone: held('channel_off'), speaker: held('visit_told')}, 'live').text, 'Not notified: this visit was already told');
	for (const [reason, words] of [
		['no_verdict', 'it has no verdict'], ['camera_off', 'this camera is turned off for notifications'],
		['owner_lowered', 'you corrected it to a level that does not notify'], ['no_device', 'nobody is set to be told'],
		['rate_limit', 'the hourly limit was reached'], ['missed', 'it was judged while the notifier was off-line'],
		['late', 'its verdict came too late to be news']
	]) assert.equal(markOf({phone: held(reason), speaker: held(reason)}, 'shadow').text, 'Not notified: ' + words);
	// A reason from a newer server is shown as it is, not hidden.
	assert.equal(markOf({phone: held('new_reason')}, 'shadow').text, 'Not notified: new_reason');
});

test('a rise, what the limit held back and nobody to tell are said beside the channel', () => {
	assert.equal(channelMark('phone', sent({reason: 'escalation', previous_level: 'notable'}), 'shadow').text, 'phone again, because it rose from notable');
	assert.equal(channelMark('phone', sent({more: 3}), 'shadow').text, 'phone with 3 more events since the one before');
	assert.equal(channelMark('phone', sent({more: 1}), 'shadow').text, 'phone with 1 more event since the one before');
	assert.equal(channelMark('phone', sent({note: 'no_device', devices: []}), 'shadow').text, 'phone (no phone has Camera notifications turned on yet)');
	assert.equal(channelMark('speaker', sent({note: 'no_device', devices: []}), 'shadow').text, 'speaker (no speaker is chosen yet)');
	const spoken = sent({delivery: [{target: 'Kitchen', played: true, error: null}, {target: 'Hall tablet', played: false, error: 'display is busy'}]});
	assert.equal(channelMark('speaker', spoken, 'live').text, 'speaker (Hall tablet: display is busy)');
	assert.equal(channelMark('speaker', spoken, 'shadow').text, 'speaker');
	assert.equal(channelMark('phone', held('quiet_hours'), 'live').text, 'quiet hours');
});

test('a channel and its quiet hours in a sentence', () => {
	const channel = {enabled: true, levels: ['concern'], max_per_hour: 4};
	assert.equal(channelWords(channel), 'Tells concern. At most 4 an hour.');
	assert.equal(channelWords({...channel, levels: ['notable', 'concern']}), 'Tells concern and notable. At most 4 an hour.');
	assert.equal(channelWords({...channel, levels: []}), 'On, with no level chosen: nothing is sent.');
	assert.equal(channelWords({...channel, enabled: false}), 'Off.');
	assert.equal(quietWords({on: true, start: '22:00', end: '07:00'}), '22:00 to 07:00');
	assert.equal(quietWords({on: true, start: '08:00', end: '08:00'}), 'all day');
	assert.equal(quietWords({on: false, start: '22:00', end: '07:00'}), 'none');
});

test('quiet hours are chosen by the half hour, and a stored time that is none of them stays', () => {
	const choices = clockChoices('22:00');
	assert.equal(choices.length, 48);
	assert.deepEqual([choices[0], choices[1], choices.at(-1)], ['00:00', '00:30', '23:30']);
	const odd = clockChoices('06:45', undefined);
	assert.equal(odd.length, 49);
	assert.equal(odd[odd.indexOf('06:45') - 1], '06:30');
});

test('the counts per day: what went out, what a setting held back, and what simply does not notify', () => {
	const rows = dayRows([
		{day: '2027-01-12', channel: 'phone', send: true, reason: 'first', n: 2},
		{day: '2027-01-12', channel: 'phone', send: true, reason: 'escalation', n: 1},
		{day: '2027-01-12', channel: 'phone', send: false, reason: 'quiet_hours', n: 3},
		{day: '2027-01-12', channel: 'phone', send: false, reason: 'below_level', n: 40},
		{day: '2027-01-12', channel: 'speaker', send: false, reason: 'channel_off', n: 46},
		{day: '2027-01-12', channel: 'speaker', send: false, reason: 'quiet_hours', n: 1},
		{day: '2027-01-12', channel: 'phone', send: true, reason: 'test', n: 5},
		{day: '2027-01-11', channel: 'speaker', send: true, reason: 'first', n: 1},
		{day: '2027-01-13', channel: 'phone', send: false, reason: 'missed', n: 2}
	]);
	assert.deepEqual(rows.map(row => row.day), ['2027-01-13', '2027-01-12', '2027-01-11']);
	assert.deepEqual(rows[1], {day: '2027-01-12', phone: 3, speaker: 0, held: {quiet_hours: 4}, quiet: 40});
	assert.equal(heldWords(rows[1].held), '4 quiet hours');
	assert.equal(heldWords(rows[0].held), '2 missed while off-line');
	assert.equal(heldWords({visit_told: 1, rate_limit: 2, no_verdict: 0}), '1 visit already told, 2 hourly limit');
	assert.equal(heldWords({}), '');
	assert.deepEqual(dayRows(undefined), []);
});

test('days and moments are on the home\'s clock, whatever the browser\'s zone', () => {
	assert.equal(dayWords('2027-01-12'), 'Tue 12 Jan');
	assert.equal(dayWords('nonsense'), 'nonsense');
	assert.equal(whenWords('2027-01-12T11:21:10+00:00', 'America/Los_Angeles'), '12 Jan 03:21');
	assert.equal(whenWords('2027-01-12T03:21:10-08:00', 'America/Los_Angeles'), '12 Jan 03:21');
	assert.equal(whenWords('2027-07-04T19:00:05+00:00', 'America/Los_Angeles'), '4 Jul 12:00');
	assert.equal(whenWords('not a time', 'America/Los_Angeles'), '');
	assert.equal(whenWords('2027-01-12T11:21:10+00:00', 'Not/AZone'), '');
});

test('a replay is told in numbers, never in an event\'s words', () => {
	const lines = replayWords({
		events: 41, days: 7, visits: 37,
		channels: {
			phone: {would_send: 2, visits_told: 2, not_sent: {below_level: 36, visit_told: 1, quiet_hours: 2}},
			speaker: {would_send: 0, visits_told: 0, not_sent: {channel_off: 41}}
		}
	});
	assert.deepEqual(lines, [
		'41 stored events of the last 7 days, in 37 visits.',
		'Phone: 2 would have been sent, for 2 visits. Held back: 1 visit already told, 2 quiet hours.',
		'Speaker: 0 would have been sent, for 0 visits. The channel is off.'
	]);
	assert.equal(replayWords({events: 1, days: 1, visits: 1, channels: {}})[0], '1 stored event of the last 1 day, in 1 visit.');
	assert.deepEqual(replayWords(null), []);
});

test('settings are the same whatever the order of their keys', () => {
	assert.ok(same({a: 1, b: {c: [1, 2], d: null}}, {b: {d: null, c: [1, 2]}, a: 1}));
	assert.ok(!same({a: 1, b: {c: [1, 2]}}, {a: 1, b: {c: [2, 1]}}));
	assert.ok(!same({a: 1}, {a: 1, b: undefined, c: 2}));
});
