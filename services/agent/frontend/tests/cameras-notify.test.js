// Cameras, Settings, Notifications and the mark on an event, against an
// in-memory agent and camera worker. Invented data only. No test here can
// reach a phone or a speaker: every request ends in the harness.
// Rebuild before running: the pages are loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { cameraService, dashboard, ids, notifyDefaults, origin, until } from './cameras-harness.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

const button = (scope, name) => scope.getByRole('button', {name, exact: true});
const box = (scope, name) => scope.getByRole('checkbox', {name, exact: true});
const toast = (page, text) => page.locator('.toast').getByText(text);
const section = page => page.getByRole('region', {name: 'Notifications', exact: true});
const group = (page, name) => section(page).getByRole('group', {name, exact: true});
const puts = state => state.notify.writes.filter(write => write.method === 'PUT' && write.path === 'settings');
const posts = (state, path) => state.notify.writes.filter(write => write.method === 'POST' && write.path === path);

const sent = (extra = {}) => ({send: true, reason: 'first', note: null, devices: ['Pixel'], text: 'A person stood at the door.', previous_level: null, more: 0, delivery: null, ...extra});
const held = (reason) => ({send: false, reason, note: null, devices: [], text: null, previous_level: null, more: 0, delivery: null});
const entry = (id, event, level, channels, extra = {}) => ({
	id, event, visit: event, camera: event ? event.slice(16) : null, level, mode: 'shadow', at: '2027-01-12T11:25:00+00:00', gone: false, channels, ...extra
});

async function open(t, {width = 1366, notify = {}, path = '/cameras/settings', touch = false} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'Asia/Tokyo', hasTouch: touch});
	const state = await cameraService(page, {notify});
	await page.goto(origin + path);
	return {page, state};
}

test('notifications start off, say so, and show the careful defaults', async t => {
	const {page, state} = await open(t);
	const panel = section(page);
	await panel.getByText('Off: nothing is sent.', {exact: true}).waitFor();
	await panel.getByText('Decisions below show what would have been sent.').waitFor();
	assert.equal((await panel.locator('.panel-head .state').textContent()).trim(), 'Off');
	await button(panel, 'Turn notifications on').waitFor();

	const phone = group(page, 'Phone app'), speaker = group(page, 'Speakers and displays');
	assert.ok(await box(phone, 'Tell phones').isChecked());
	assert.ok(await box(phone, 'Concern').isChecked());
	assert.ok(!await box(phone, 'Notable').isChecked());
	assert.ok(!await box(phone, 'Silent for concern').isChecked(), 'a concern reaches the phone at any hour');
	assert.ok(await box(phone, 'Silent for notable').isChecked());
	assert.equal(await phone.getByLabel('Phone app: silent for notable from').inputValue(), '22:00');
	assert.equal(await phone.getByLabel('Phone app: silent for notable until').inputValue(), '07:00');
	assert.equal(await phone.getByLabel('At most, in one hour').inputValue(), '4');
	await phone.getByText('Tells concern. At most 4 an hour.').waitFor();
	await phone.getByText('Quiet hours, on the home\'s clock (America/Los_Angeles)').waitFor();
	// Seeing a camera's events is not being told about them.
	await phone.getByText('No phone has Camera notifications turned on.').waitFor();
	assert.equal(await phone.getByRole('link', {name: 'Permissions'}).getAttribute('href'), '/permissions');

	assert.ok(!await box(speaker, 'Announce on speakers').isChecked());
	assert.ok(await box(speaker, 'Silent for concern').isChecked(), 'a speaker is silent at night for every level');
	assert.ok(await box(speaker, 'Silent for notable').isChecked());
	assert.ok(!await box(speaker, 'Say names aloud').isChecked());
	assert.equal(await button(speaker, 'A sentence').getAttribute('aria-pressed'), 'true');
	for (const name of ['Kitchen', 'Hall tablet · display']) assert.ok(!await box(speaker, name).isChecked());

	const cameras = group(page, 'Cameras');
	for (const name of ['Front porch', 'Back yard']) assert.ok(await box(cameras, name).isChecked());

	// Each test button says that it sends now, also while off. Nothing was sent by opening the page.
	assert.equal(await panel.getByText('Sends one clearly labelled test now, also while notifications are off.').count(), 2);
	await panel.getByText('No event has reached a level that notifies yet.').waitFor();
	assert.deepEqual(state.notify.writes, []);
	assert.ok(await button(panel, 'Save settings').isDisabled());
});

test('changed settings are the page\'s until saved, and the switch is not part of a save', async t => {
	const {page, state} = await open(t);
	const panel = section(page), phone = group(page, 'Phone app');
	await box(phone, 'Notable').check();
	await phone.getByLabel('At most, in one hour').selectOption('2');
	await box(phone, 'Silent for concern').check();
	await phone.getByLabel('Phone app: silent for concern from').selectOption('23:30');
	await box(group(page, 'Cameras'), 'Back yard').uncheck();
	await panel.getByText('Not saved yet').waitFor();
	await phone.getByText('Tells concern and notable. At most 2 an hour.').waitFor();
	// With changes waiting, it cannot be turned on or tested with the old settings.
	assert.ok(await button(panel, 'Turn notifications on').isDisabled());
	await panel.getByText('Save the settings before turning notifications on.').waitFor();
	assert.ok(await button(panel, 'Send a test notification').isDisabled());
	assert.deepEqual(state.notify.writes, []);

	await button(panel, 'Save settings').click();
	await toast(page, 'Saved. Notifications are still off: nothing is sent.').waitFor();
	const [{body}] = puts(state);
	assert.equal(body.enabled, false);
	assert.equal(body.revision, 0);
	assert.deepEqual(body.phone.levels.toSorted(), ['concern', 'notable']);
	assert.equal(body.phone.max_per_hour, 2);
	assert.deepEqual(body.phone.quiet.concern, {on: true, start: '23:30', end: '07:00'});
	assert.deepEqual(body.cameras, {yard: false});
	assert.deepEqual(body.speaker, notifyDefaults().speaker);
	assert.ok(await button(panel, 'Save settings').isDisabled());
	assert.ok(await button(panel, 'Turn notifications on').isEnabled());
	assert.equal((await panel.locator('.panel-head .state').textContent()).trim(), 'Off');
});

test('turning it on asks first and says who will be told; turning it off is one press', async t => {
	const {page, state} = await open(t, {notify: {phones: [{label: 'Pixel', cameras: ['porch'], push: true}]}});
	const panel = section(page);
	await group(page, 'Phone app').getByText('Pixel').waitFor();
	await button(panel, 'Turn notifications on').click();
	const dialog = page.getByRole('dialog', {name: 'Turn notifications on?'});
	await dialog.getByText('Stored events are not sent.').waitFor();
	await dialog.getByText('Tells concern. At most 4 an hour. 1 phone.').waitFor();
	await button(dialog, 'Cancel').click();
	assert.deepEqual(state.notify.writes, []);

	await button(panel, 'Turn notifications on').click();
	await button(page.getByRole('dialog'), 'Turn notifications on').click();
	await toast(page, 'Notifications are on.').waitFor();
	await panel.getByText('On: events are sent as set below.', {exact: true}).waitFor();
	assert.equal((await panel.locator('.panel-head .state').textContent()).trim(), 'On');
	assert.equal(puts(state)[0].body.enabled, true);
	assert.equal(await panel.getByText('Off: nothing is sent.').count(), 0);

	await button(panel, 'Turn notifications off').click();
	await toast(page, 'Notifications are off. Nothing is sent.').waitFor();
	await panel.getByText('Off: nothing is sent.', {exact: true}).waitFor();
	assert.deepEqual(puts(state).map(write => [write.body.enabled, write.body.revision]), [[true, 0], [false, 1]]);
});

test('the speaker settings: where, a sentence or a chime, names only when asked', async t => {
	const {page, state} = await open(t, {notify: {settings: {...notifyDefaults(), speaker: {...notifyDefaults().speaker, targets: ['Old speaker']}}}});
	const panel = section(page), speaker = group(page, 'Speakers and displays');
	// A chosen speaker that is no longer offered stays listed, so it can be removed.
	assert.ok(await box(speaker, 'Old speaker · not found now').isChecked());
	await box(speaker, 'Old speaker · not found now').uncheck();
	await box(speaker, 'Announce on speakers').check();
	await box(speaker, 'Kitchen').check();
	await box(speaker, 'Hall tablet · display').check();
	await speaker.getByText('For example: "A concern at the Front porch camera: a person."').waitFor();
	await speaker.getByText('Guests may hear it.').waitFor();
	await box(speaker, 'Say names aloud').check();
	await speaker.getByLabel('Volume').selectOption('40');
	await button(speaker, 'A chime').click();
	await speaker.getByText('It has not been heard on your speakers yet: try it with the test button.').waitFor();
	assert.equal(await box(speaker, 'Say names aloud').count(), 0, 'a chime has no words');
	await box(speaker, 'Silent for concern').uncheck();
	await button(panel, 'Save settings').click();
	await toast(page, 'Saved. Notifications are still off: nothing is sent.').waitFor();
	const {speaker: stored} = puts(state)[0].body;
	assert.deepEqual({...stored, quiet: stored.quiet.concern.on}, {
		enabled: true, levels: ['concern'], max_per_hour: 2, mode: 'chime', targets: ['Kitchen', 'Hall tablet'], say_names: true, volume: 40, quiet: false
	});
});

test('a save refused because the settings changed elsewhere says so and offers the stored ones', async t => {
	const {page, state} = await open(t);
	const panel = section(page);
	await box(group(page, 'Phone app'), 'Notable').check();
	state.notify.settings = {...state.notify.settings, revision: 3, phone: {...state.notify.settings.phone, max_per_hour: 8}};
	await button(panel, 'Save settings').click();
	await toast(page, 'Could not save: The settings were changed elsewhere. Load them again.').waitFor();
	await panel.getByRole('alert').getByText('The settings were changed elsewhere since these were loaded, so they were not saved.').waitFor();
	await button(panel, 'Load the stored settings').click();
	await until(() => group(page, 'Phone app').getByLabel('At most, in one hour').inputValue(), '8', 'the stored settings are shown');
	assert.ok(!await box(group(page, 'Phone app'), 'Notable').isChecked());
	assert.equal(await panel.getByRole('alert').count(), 0);
	// A value the server refuses is told in its words.
	await box(group(page, 'Phone app'), 'Notable').check();
	state.notify.refuse['PUT settings'] = {status: 422, detail: 'phone.max_per_hour: Input should be less than or equal to 30'};
	await button(panel, 'Save settings').click();
	await toast(page, 'Could not save: phone.max_per_hour: Input should be less than or equal to 30').waitFor();
	await panel.getByText('Not saved yet').waitFor();
});

test('a test is sent only by its button, and says who it reached', async t => {
	const {page, state} = await open(t, {notify: {phones: [{label: 'Pixel', cameras: ['porch'], push: true}, {label: 'Old phone', cameras: ['yard'], push: false}]}});
	const panel = section(page), phone = group(page, 'Phone app');
	await phone.getByText('the app has not registered for push yet, so it sees notifications only when opened').waitFor();
	await phone.getByText('Front porch').first().waitFor();
	assert.deepEqual(posts(state, 'test'), []);
	state.notify.tests.phone = {channel: 'phone', sent: 1, problem: null, results: [{target: 'Pixel', sent: true, error: null}, {target: 'Old phone', sent: false, error: 'no_endpoint'}]};
	await button(panel, 'Send a test notification').click();
	await toast(page, 'The test notification reached 1 of 2. Old phone: the app has not registered for push yet.').waitFor();
	assert.deepEqual(posts(state, 'test').map(write => write.body), [{channel: 'phone'}]);
	// The speaker with nothing chosen says what is missing.
	await button(panel, 'Send a test announcement').click();
	await toast(page, 'No speaker or display is chosen.').waitFor();
	state.notify.tests.speaker = {channel: 'speaker', sent: 1, problem: null, results: [{target: 'Kitchen', sent: true, error: null}]};
	await button(panel, 'Send a test announcement').click();
	await toast(page, 'Sent the test announcement to Kitchen.').waitFor();
	assert.deepEqual(posts(state, 'test').map(write => write.body.channel), ['phone', 'speaker', 'speaker']);
	assert.deepEqual(puts(state), []);
});

test('recent decisions: counts per day, each event with its reason, and the events that simply do not notify on request', async t => {
	const quiet = entry('e3', ids.STREET, 'none', {phone: held('below_level'), speaker: held('channel_off')});
	const {page, state} = await open(t, {notify: {
		decisions: [
			entry('e1', ids.CONCERN, 'concern', {phone: sent({note: 'no_device', devices: []}), speaker: held('channel_off')}),
			entry('e2', ids.NIGHT, 'notable', {phone: held('quiet_hours'), speaker: held('channel_off')}, {at: '2027-01-12T11:22:00+00:00'}),
			quiet,
			entry('e4', ids.YARD_FIRST, 'concern', {phone: held('visit_told'), speaker: held('channel_off')}, {gone: true, at: '2027-01-11T20:00:00+00:00'})
		],
		days: [
			{day: '2027-01-12', channel: 'phone', send: true, reason: 'first', n: 1, visits: 1},
			{day: '2027-01-12', channel: 'phone', send: false, reason: 'quiet_hours', n: 1, visits: 1},
			{day: '2027-01-12', channel: 'phone', send: false, reason: 'below_level', n: 38, visits: 38},
			{day: '2027-01-12', channel: 'speaker', send: false, reason: 'channel_off', n: 40, visits: 40}
		]
	}});
	const panel = section(page);
	const list = panel.getByRole('list', {name: 'Recent decisions'});
	await list.getByRole('listitem').first().waitFor();
	const rows = await list.getByRole('listitem').evaluateAll(all => all.map(li => li.querySelector('.what').innerText.replace(/\s+/g, ' ').trim()));
	assert.deepEqual(rows, [
		// The home's clock, though the browser is in Tokyo.
		'12 Jan 03:25 · Back yard Would have notified: phone (no phone has Camera notifications turned on yet) Phone: "A person stood at the door."',
		'12 Jan 03:22 · Front porch Not notified: quiet hours Phone: quiet hours. Speaker: the channel is turned off.',
		'11 Jan 12:00 · Back yard Not notified: this visit was already told · the event was deleted Phone: this visit was already told. Speaker: the channel is turned off.'
	]);
	assert.equal(await list.getByRole('link').first().getAttribute('href'), `/cameras?event=${ids.CONCERN}`);
	assert.equal(await list.getByRole('link').count(), 2, 'a deleted event has no link');
	const cells = await panel.getByRole('table').locator('tbody tr').first().locator('th, td').allTextContents();
	assert.deepEqual(cells.map(text => text.trim()), ['Tue 12 Jan', '1', '0', '1 quiet hours', '38']);

	await box(panel, 'Also list events whose level does not notify').check();
	await until(() => list.getByRole('listitem').count(), 4, 'every decision is listed');
	assert.ok(state.notify.asked.some(path => path.includes('everything=true')));
});

test('a replay in shadow is asked for by its button, sends nothing and is told in numbers', async t => {
	const {page, state} = await open(t, {notify: {replayDecisions: [
		entry('r1', ids.CONCERN, 'concern', {phone: sent(), speaker: held('channel_off')}, {mode: 'replay'})
	]}});
	const panel = section(page);
	await panel.getByText('Nothing is sent to any phone or speaker.').waitFor();
	await panel.getByLabel('Days to replay').selectOption('14');
	await button(panel, 'Replay in shadow').click();
	await toast(page, 'Replay done. Nothing was sent.').waitFor();
	assert.deepEqual(posts(state, 'replay').map(write => write.body), [{days: 14}]);
	const found = panel.getByRole('list', {name: 'What the last replay found'});
	assert.deepEqual((await found.getByRole('listitem').allTextContents()).map(text => text.trim()), [
		'Run 12 Jan 06:10.',
		'41 stored events of the last 14 days, in 37 visits.',
		'Phone: 2 would have been sent, for 2 visits. Held back: 1 visit already told.',
		'Speaker: 0 would have been sent, for 0 visits. The channel is off.'
	]);
	// The list now shows the replay's decisions, and says what they are.
	await panel.getByRole('heading', {name: 'The last replay'}).waitFor();
	await panel.getByText('Stored events decided again with today\'s settings, each at its own time. Nothing was sent.').waitFor();
	assert.ok(state.notify.asked.some(path => path.includes('replay=true')));
	await button(panel, 'As they happened').click();
	await panel.getByRole('heading', {name: 'Recent decisions'}).waitFor();
	assert.deepEqual(posts(state, 'test'), []);
});

test('the section says when the agent or the worker cannot be asked, and nothing is assumed', async t => {
	const {page, state} = await open(t, {notify: {down: true}});
	const panel = section(page);
	await panel.getByText('Could not load the notification settings.').waitFor();
	assert.equal(await button(panel, 'Turn notifications on').count(), 0);
	state.notify.down = false;
	state.notify.worker = 'unreachable';
	state.notify.hintsReady = false;
	await button(panel, 'Try again').click();
	await panel.getByText('The camera worker is not answering.').waitFor();
	await panel.getByText('One that is more than 15 minutes old by then is listed as missed and not sent.').waitFor();
	await panel.getByText('No push server is set up for hints').waitFor();
});

test('an address that names the section opens on it, on a phone without sideways scrolling', async t => {
	const {page} = await open(t, {width: 390, touch: true, path: '/cameras/settings#notifications', notify: {
		phones: [{label: 'Pixel', cameras: ['porch', 'yard'], push: true}],
		decisions: [entry('e1', ids.CONCERN, 'concern', {phone: sent(), speaker: held('channel_off')})],
		days: [{day: '2027-01-12', channel: 'phone', send: true, reason: 'first', n: 1, visits: 1}]
	}});
	const panel = section(page);
	await panel.getByText('Off: nothing is sent.', {exact: true}).waitFor();
	await until(() => panel.evaluate(el => Math.abs(el.getBoundingClientRect().top) < 140), true, 'the section is at the top');
	assert.ok(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth) <= 0, 'nothing reaches past the screen');
	await panel.getByRole('list', {name: 'Recent decisions'}).getByText('Would have notified: phone').waitFor();
});

test('an event says beside its verdict whether it notified, and links to the settings', async t => {
	const marks = {
		[ids.CONCERN]: {phone: {...sent(), mode: 'shadow', level: 'concern', at: '2027-01-12T11:25:00+00:00'}, speaker: {...held('channel_off'), mode: 'shadow', level: 'concern', at: '2027-01-12T11:25:00+00:00'}},
		[ids.NIGHT]: {phone: {...held('quiet_hours'), mode: 'live', level: 'notable', at: '2027-01-12T11:22:00+00:00'}, speaker: {...held('channel_off'), mode: 'live', level: 'notable', at: '2027-01-12T11:22:00+00:00'}}
	};
	const {page, state} = await open(t, {path: `/cameras?event=${ids.CONCERN}`, notify: {marks}});
	const event = page.locator(`[data-open-event="${ids.CONCERN}"]`);
	const mark = event.locator('.told');
	await mark.getByText('Would have notified: phone.').waitFor();
	assert.equal(await mark.getAttribute('data-notified'), 'true');
	assert.equal(await mark.getByRole('link', {name: 'Notifications are off'}).getAttribute('href'), '/cameras/settings#notifications');
	assert.ok(state.notify.asked.includes(`events?ids=${ids.CONCERN}`));

	await page.goto(`${origin}/cameras?event=${ids.NIGHT}`);
	const night = page.locator(`[data-open-event="${ids.NIGHT}"]`).locator('.told');
	await night.getByText('Not notified: quiet hours.').waitFor();
	assert.equal(await night.getAttribute('data-notified'), 'false');
	await night.getByRole('link', {name: 'Notifications are on'}).waitFor();

	// An event from before notifications were built says what the last replay decided for it.
	state.notify.marks[ids.YARD_FIRST] = {phone: {...sent(), mode: 'replay', level: 'concern', at: '2027-01-12T11:25:00+00:00'}, speaker: {...held('channel_off'), mode: 'replay', level: 'concern', at: '2027-01-12T11:25:00+00:00'}};
	await page.goto(`${origin}/cameras?event=${ids.YARD_FIRST}`);
	const replayed = page.locator(`[data-open-event="${ids.YARD_FIRST}"]`).locator('.told');
	await replayed.getByText('In the last replay: would have notified: phone.').waitFor();
	await replayed.getByRole('link', {name: 'Notification settings'}).waitFor();
	// A quiet event that simply does not notify has no line.
	state.notify.marks[ids.STREET] = {phone: {...held('below_level'), mode: 'shadow', level: 'none', at: '2027-01-12T11:25:00+00:00'}, speaker: {...held('channel_off'), mode: 'shadow', level: 'none', at: '2027-01-12T11:25:00+00:00'}};
	await page.goto(`${origin}/cameras?event=${ids.STREET}`);
	await page.locator(`[data-open-event="${ids.STREET}"]`).waitFor();
	await page.waitForTimeout(300);
	assert.equal(await page.locator('.told').count(), 0);

	// An event nothing was decided for, or an agent that cannot be asked: no mark, no error.
	await page.goto(`${origin}/cameras?event=${ids.ARRIVAL}`);
	await page.locator(`[data-open-event="${ids.ARRIVAL}"]`).getByRole('button', {name: 'Why?'}).waitFor();
	assert.equal(await page.locator('.told').count(), 0);
	state.notify.down = true;
	await page.goto(`${origin}/cameras?event=${ids.CONCERN}`);
	await page.locator(`[data-open-event="${ids.CONCERN}"]`).getByRole('button', {name: 'Why?'}).waitFor();
	assert.equal(await page.locator('.told').count(), 0);
});
