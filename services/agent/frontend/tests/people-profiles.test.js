// The People list and a profile's gallery: search, filters, selection and
// bulk actions, against an in-memory face service that records every write.
// Invented data only. Rebuild before running: the pages are loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { dashboard, event, faceService, named, origin, photo, profile, uuid } from './people-harness.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

async function open(t, path, data = {}, {width = 1366, touch = false, prepare = null} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'UTC', hasTouch: touch});
	const state = await faceService(page, data);
	prepare?.(state);
	await page.goto(origin + path);
	return {page, state};
}

const id = n => uuid(500 + n);
const button = (page, name) => page.getByRole('button', {name, exact: true});
const card = (page, key) => page.locator(`article[data-pick="${key}"]`);
const tick = (page, key) => card(page, key).locator('.pick input');
const head = page => page.locator('.selectlist .list-head');
const what = page => head(page).locator('.what');
const all = page => head(page).locator('.pick input');
const bar = page => page.getByRole('region', {name: /^Actions for the selected/});
const act = (page, name) => bar(page).getByRole('button', {name, exact: true});
const acts = page => bar(page).getByRole('button').evaluateAll(list => list.map(el => el.textContent.trim() || el.getAttribute('aria-label')));
const selected = async page => (await bar(page).count() ? Number.parseInt((await bar(page).locator('.count').innerText()).replaceAll(',', ''), 10) : 0);
const picked = page => page.locator('article[data-picked]').evaluateAll(list => list.map(el => el.dataset.pick));
const toast = (page, text) => page.locator('.toast', {hasText: text});
const dialog = page => page.getByRole('dialog');
const facts = page => dialog(page).locator('.facts li').evaluateAll(list => list.map(el => [el.children[0].textContent, el.children[1].textContent, el.classList.contains('warn')]));
const chip = (page, name) => page.locator('.chip:not(.menu)').filter({hasText: new RegExp(`^\\s*${name}\\s*[\\d,]*\\s*$`)});
const count = (page, name) => chip(page, name).locator('.n:not(.wait)').innerText();
const menu = (page, name) => page.locator('.chip.menu').filter({hasText: name});
const item = (page, name) => page.getByRole('menuitemcheckbox', {name});
const posts = (state, path) => state.writes.filter(write => write.path.endsWith(path));
const search = page => new URL(page.url()).searchParams;
const focused = page => page.evaluate(() => document.activeElement?.textContent.trim());
const overflow = page => page.locator('main').evaluate(el => el.scrollWidth - el.clientWidth);
const field = page => page.getByRole('searchbox', {name: 'Search people'});
const big = async (control, why = '') => {
	const size = await control.boundingBox();
	assert.ok(size && size.width >= 44 && size.height >= 44, `${why || (await control.getAttribute('aria-label')) || (await control.innerText())} is ${size?.width} by ${size?.height}`);
};

// --- The People list ---

// Five profiles: two residents (one without photos), a guest, one nobody
// has given a level and one that is blocked.
const directory = () => [
	profile(0, 'Resident A', 'resident', 3), profile(1, 'Resident B', 'resident', 0), profile(2, 'Guest C', 'guest', 1),
	profile(3, 'Visitor D', 'unknown', 0), profile(4, 'Visitor E', 'blocked', 2)
];

test('people: cards link to profiles, the search and the chips count what they would show, and the address survives a reload', async t => {
	const people = directory();
	const {page, state} = await open(t, '/people', {people, events: [event(1, named(people[0])), event(2)]});
	await what(page).getByText('5 people', {exact: true}).waitFor();
	const expected = {Resident: '2', Guest: '1', Blocked: '1', 'Not set': '1', 'With photos': '3', 'No photos': '2'};
	for (const [name, n] of Object.entries(expected)) assert.equal(await count(page, name), n, name);

	// One card: a link to the profile, the access level as a pill, the photos and the newest named sighting.
	assert.equal(await card(page, id(0)).getByRole('link', {name: /Resident A/}).getAttribute('href'), '/people/' + id(0));
	assert.equal(await card(page, id(0)).locator('.state').innerText(), 'Resident');
	assert.deepEqual(await page.locator('article .state').evaluateAll(list => list.map(el => [el.textContent, el.className.replace(/\s*(ui|state)\s*/g, '')])),
		[['Resident', 'ok'], ['Resident', 'ok'], ['Guest', 'warn'], ['Not set', ''], ['Blocked', 'bad']]);
	await card(page, id(0)).getByText(/^last seen \d+[smhd] ago$/).waitFor();
	await card(page, id(0)).getByText('3 reference photos').waitFor();
	await card(page, id(1)).getByText('never seen').waitFor();
	assert.ok(await card(page, id(1)).getByText('No reference photos').evaluate(el => el.classList.contains('warn')));
	await card(page, id(2)).getByText('1 reference photo', {exact: true}).waitFor();
	await card(page, id(0)).locator('img').waitFor();
	assert.equal(await card(page, id(1)).locator('.initial').innerText(), 'R');
	const seen = state.lists.map(query => new URLSearchParams(query)).filter(query => query.get('person_id') === id(0));
	assert.deepEqual(seen.map(query => [query.get('visitors_only'), query.get('limit')]), [['true', '1']]);

	// The search narrows the list as it is typed, replaces the address and counts the chips again.
	await tick(page, id(0)).check();
	assert.equal(await selected(page), 1);
	const entries = await page.evaluate(() => history.length);
	await field(page).fill('res');
	await what(page).getByText('2 of 5 people match').waitFor();
	assert.equal(search(page).get('q'), 'res');
	assert.equal(await page.evaluate(() => history.length), entries, 'no history entry for a filter');
	assert.equal(await selected(page), 0, 'a changed filter clears the selection');
	assert.deepEqual([await count(page, 'Resident'), await count(page, 'Guest'), await count(page, 'With photos'), await count(page, 'No photos')], ['2', '0', '1', '1']);
	assert.equal(await chip(page, 'Guest').getAttribute('data-zero'), '', 'a chip that would show nothing is dimmed');
	await chip(page, 'No photos').click();
	await what(page).getByText('1 of 5 people matches').waitFor();
	assert.equal(search(page).get('photos'), 'none');
	assert.deepEqual(await page.locator('article .name').allInnerTexts(), ['Resident B']);
	assert.deepEqual([await count(page, 'With photos'), await count(page, 'No photos'), await count(page, 'Resident'), await count(page, 'Not set')], ['1', '1', '1', '0'],
		'a group is counted without its own filter');

	// A reload keeps the search and the chip.
	await page.reload();
	await what(page).getByText('1 of 5 people matches').waitFor();
	assert.equal(await field(page).inputValue(), 'res');
	assert.equal(await chip(page, 'No photos').getAttribute('aria-pressed'), 'true');
	// A second chip of a group replaces the first.
	await chip(page, 'With photos').click();
	await what(page).getByText('1 of 5 people matches').waitFor();
	assert.equal(search(page).get('photos'), 'some');
	assert.equal(await chip(page, 'No photos').getAttribute('aria-pressed'), 'false');
	assert.deepEqual(await page.locator('article .name').allInnerTexts(), ['Resident A']);
	await chip(page, 'Resident').click();
	assert.equal(search(page).get('access'), 'resident');

	// Nothing matches: say so, and offer the way back.
	await field(page).fill('nobody');
	await page.getByRole('heading', {name: 'No person matches'}).waitFor();
	await page.getByText('The search and the filters look at all 5 profiles.').waitFor();
	await page.locator('.empty').getByRole('button', {name: 'Clear filters'}).click();
	await what(page).getByText('5 people', {exact: true}).waitFor();
	assert.equal(new URL(page.url()).search, '');
	assert.equal(await field(page).inputValue(), '');
	// An edited value is dropped.
	await page.goto(origin + '/people?access=owner&photos=few&q=%20guest%20');
	await what(page).getByText('1 of 5 people matches').waitFor();
	assert.equal(await chip(page, 'Guest').getAttribute('aria-pressed'), 'false');
	assert.equal(state.writes.length, 0);
});

test('people: a range gets one access level after one question; a refused profile stays selected and says why', async t => {
	const {page, state} = await open(t, '/people', {people: directory()});
	await what(page).getByText('5 people', {exact: true}).waitFor();
	assert.equal(await bar(page).count(), 0, 'no bar until something is selected');
	assert.equal(await all(page).getAttribute('aria-label'), 'Select all 5 loaded people');
	await all(page).check();
	assert.equal(await selected(page), 5);
	assert.deepEqual(await acts(page), ['Clear selection', 'Access level']);
	await all(page).uncheck();
	assert.equal(await selected(page), 0);
	// A click, then a click with Shift: everything from the first to the second.
	await tick(page, id(0)).check();
	await tick(page, id(3)).click({modifiers: ['Shift']});
	assert.deepEqual(await picked(page), [id(0), id(1), id(2), id(3)]);

	// The dialog holds the choice. Until a level is chosen it says what the selection has now.
	await act(page, 'Access level').click();
	await dialog(page).getByRole('heading', {name: 'Change the access level of 4 profiles?'}).waitFor();
	await dialog(page).getByText('Choose the level that every selected profile gets.', {exact: false}).waitFor();
	assert.deepEqual(await facts(page), [['Resident now', '2', false], ['Guest now', '1', false], ['Not set now', '1', false]]);
	assert.ok(await button(page, 'Set access level').isDisabled());
	const levels = dialog(page).getByRole('group', {name: 'New access level'});
	assert.deepEqual(await levels.getByRole('button').allInnerTexts(), ['Resident', 'Guest', 'Blocked', 'Not set']);
	await levels.getByRole('button', {name: 'Guest'}).click();
	assert.equal(await levels.getByRole('button', {name: 'Guest'}).getAttribute('aria-pressed'), 'true');
	await dialog(page).getByText('This changes the access level of these 3 profiles to Guest. Notes and photos stay as they are.').waitFor();
	assert.deepEqual(await facts(page), [['Resident to Guest', '2', false], ['Not set to Guest', '1', false], ['Already Guest, left as they are', '1', false]]);
	// Cancel and Esc send nothing and keep the selection.
	await button(page, 'Cancel').click();
	await dialog(page).waitFor({state: 'detached'});
	await act(page, 'Access level').click();
	await levels.getByRole('button', {name: 'Blocked'}).click();
	await page.keyboard.press('Escape');
	await dialog(page).waitFor({state: 'detached'});
	assert.equal(state.writes.length, 0);
	assert.equal(await selected(page), 4);

	// A level everybody has already changes nothing and cannot be sent.
	await page.keyboard.press('Escape');
	await tick(page, id(0)).check();
	await act(page, 'Access level').click();
	await levels.getByRole('button', {name: 'Resident'}).click();
	await dialog(page).getByText('This profile is Resident already. Nothing would change.').waitFor();
	assert.ok(await button(page, 'Set access level').isDisabled());
	await button(page, 'Cancel').click();
	await tick(page, id(3)).click({modifiers: ['Shift']});

	// One request for the three that change. One of them is refused.
	state.fate[id(1)] = 'unconfirmed';
	await act(page, 'Access level').click();
	assert.ok(await button(page, 'Set access level').isDisabled(), 'the dialog opens without a level');
	await levels.getByRole('button', {name: 'Guest'}).click();
	await button(page, 'Set 3 profiles to Guest').click();
	const result = toast(page, 'Set 2 of 3 profiles to Guest.');
	await result.waitFor();
	assert.equal(await result.locator('.msg').innerText(), 'Set 2 of 3 profiles to Guest. 1 not changed: could not be confirmed. ' +
		'1 skipped: already Guest. Everything that is not done stays selected.');
	assert.deepEqual(state.writes, [{path: '/people/bulk/v1/access', body: {ids: [id(0), id(1), id(3)], access_level: 'guest'}}]);
	await card(page, id(0)).locator('.state', {hasText: 'Guest'}).waitFor();
	assert.deepEqual(await page.locator('article .state').allInnerTexts(), ['Guest', 'Resident', 'Guest', 'Guest', 'Blocked']);
	assert.deepEqual(await picked(page), [id(1)], 'the refused profile is what stays selected');
	await card(page, id(1)).getByText('Could not be confirmed').waitFor();
	assert.equal(await count(page, 'Guest'), '3');

	// The toast keeps one action: who was not changed, in a dialog.
	await result.getByRole('button', {name: 'Show details'}).click();
	await dialog(page).getByRole('heading', {name: 'Set 2 of 3 profiles to Guest.'}).waitFor();
	await dialog(page).getByText('Could not be confirmed · 1').waitFor();
	assert.deepEqual(await dialog(page).locator('li').allInnerTexts(), ['Resident B']);
	await dialog(page).getByRole('button', {name: 'Close'}).click();
	await result.getByRole('button', {name: 'Dismiss'}).click();
	assert.equal(state.writes.length, 1);
});

test('people: more than a hundred profiles go a hundred at a time, and a lost reply stops the run', async t => {
	const people = Array.from({length: 130}, (_, i) => profile(i, 'Visitor ' + String(i + 1).padStart(3, '0')));
	const {page, state} = await open(t, '/people', {people});
	await what(page).getByText('130 people', {exact: true}).waitFor();
	await page.keyboard.press('Control+a');
	assert.equal(await selected(page), 130);
	await act(page, 'Access level').click();
	await dialog(page).getByRole('button', {name: 'Guest'}).click();
	assert.deepEqual(await facts(page), [['Not set to Guest', '130', false]]);
	await button(page, 'Set 130 profiles to Guest').click();
	await toast(page, 'Set 130 profiles to Guest.').waitFor();
	assert.deepEqual(posts(state, '/access').map(write => [write.body.ids.length, write.body.access_level]), [[100, 'guest'], [30, 'guest']]);
	assert.deepEqual(posts(state, '/access').flatMap(write => write.body.ids), people.map(p => p.id));
	assert.equal(await selected(page), 0);
	await what(page).getByText('130 people', {exact: true}).waitFor();
	assert.equal(await count(page, 'Guest'), '130');

	// The reply to the first request is lost: nothing more is sent, and everything stays selected.
	state.writes.length = 0;
	state.lose = () => true;
	await page.keyboard.press('Control+a');
	await act(page, 'Access level').click();
	await dialog(page).getByRole('button', {name: 'Blocked'}).click();
	await button(page, 'Set 130 profiles to Blocked').click();
	const lost = toast(page, 'Set 0 of 130 profiles to Blocked.');
	await lost.waitFor();
	assert.match(await lost.locator('.msg').innerText(), /The reply for 100 profiles was lost or could not be verified\. They may have changed\. .*30 profiles were not sent\. Everything that is not done stays selected\./);
	assert.equal(state.writes.length, 1);
	assert.equal(await selected(page), 130);
	assert.equal(await lost.getByRole('button', {name: 'Show details'}).count(), 0, 'no list of refused profiles when none was refused');
});

test('people: loading shows a skeleton, a failure says so with Try again, an empty service says what to do, and a person is added by name', async t => {
	let release;
	const {page, state} = await open(t, '/people', {}, {prepare: state => (release = state.hold('/people'))});
	const busy = page.getByRole('status', {name: 'Loading people'});
	await busy.waitFor();
	assert.equal(await busy.getAttribute('aria-busy'), 'true');
	assert.ok(await busy.locator('.sk').count() > 6);
	assert.equal(await page.locator('.chipline').count(), 0, 'no filters before there is a list');
	state.away.add('/people');
	release();
	await page.getByRole('heading', {name: 'People could not be loaded'}).waitFor();
	await page.getByText('The face service did not answer. Nothing was changed.').waitFor();
	assert.equal(await page.locator('.selectlist .pick').count(), 0);
	state.away.clear();
	await button(page, 'Try again').click();
	await page.getByRole('heading', {name: 'No people yet'}).waitFor();
	await what(page).getByText('0 people', {exact: true}).waitFor();

	// A name alone makes a profile. The toast leads to it.
	const name = page.getByRole('textbox', {name: 'Name of a new person'});
	assert.ok(await button(page, 'Add person').isDisabled());
	await name.fill('  Resident A ');
	await name.press('Enter');
	const added = toast(page, 'Added Resident A.');
	await added.waitFor();
	assert.deepEqual(state.writes, [{path: '/people', body: {name: 'Resident A'}}]);
	await what(page).getByText('1 person', {exact: true}).waitFor();
	assert.equal(await name.inputValue(), '');
	const made = state.people[0].id;
	assert.equal(await card(page, made).locator('.state').innerText(), 'Not set');
	// A name that is taken is refused in plain words, and stays in the field.
	await name.fill('resident a');
	await button(page, 'Add person').click();
	await toast(page, 'resident a was not added: a profile with this name exists already.').waitFor();
	assert.equal(await name.inputValue(), 'resident a');
	assert.equal(state.people.length, 1);
	await added.getByRole('button', {name: 'Open profile'}).click();
	await page.waitForURL(origin + '/people/' + made);
});

test('people: the keyboard reaches the search, selects and clears, and keeps out of fields and dialogs', async t => {
	const {page, state} = await open(t, '/people', {people: directory()});
	await what(page).getByText('5 people', {exact: true}).waitFor();
	// "/" goes to the search. Esc clears what was typed, then leaves the field.
	await page.keyboard.press('/');
	assert.ok(await field(page).evaluate(el => el === document.activeElement));
	await page.keyboard.type('vis/x');
	assert.equal(await field(page).inputValue(), 'vis/x', 'keys typed in the field stay in the field');
	await field(page).fill('vis');
	await what(page).getByText('2 of 5 people match').waitFor();
	await page.keyboard.press('Control+a');
	assert.equal(await selected(page), 0, 'Ctrl A in the field selects its text');
	await page.keyboard.press('Escape');
	await what(page).getByText('5 people', {exact: true}).waitFor();
	assert.equal(await field(page).inputValue(), '');
	assert.equal(search(page).get('q'), null);
	assert.ok(await field(page).evaluate(el => el === document.activeElement));
	await page.keyboard.press('Escape');
	assert.ok(await field(page).evaluate(el => el !== document.activeElement));

	// x selects the focused card, Shift x the range from the last one.
	await card(page, id(1)).focus();
	await page.keyboard.press('x');
	assert.deepEqual(await picked(page), [id(1)]);
	const height = (await card(page, id(1)).boundingBox()).height;
	await card(page, id(3)).focus();
	await page.keyboard.press('Shift+X');
	assert.deepEqual(await picked(page), [id(1), id(2), id(3)]);
	assert.equal((await card(page, id(1)).boundingBox()).height, height, 'a selected card keeps its size');
	// The same from the link inside a card.
	await card(page, id(4)).getByRole('link').focus();
	await page.keyboard.press('x');
	assert.deepEqual(await picked(page), [id(1), id(2), id(3), id(4)]);
	// Delete means nothing here: no profile is deleted from the list.
	await page.keyboard.press('Delete');
	assert.equal(await dialog(page).count(), 0);
	// Esc with the search still filled clears the selection, not the search.
	await page.keyboard.press('Escape');
	assert.equal(await selected(page), 0);
	await page.keyboard.press('Control+a');
	assert.equal(await selected(page), 5);
	assert.ok(await all(page).isChecked());

	// Under the dialog no letter fires, and "/" does not leave it.
	await act(page, 'Access level').click();
	assert.equal(await focused(page), 'Resident', 'the dialog opens on its choice');
	for (const key of ['x', '/', 'Control+a']) await page.keyboard.press(key);
	assert.equal(await dialog(page).count(), 1);
	assert.ok(await field(page).evaluate(el => el !== document.activeElement));
	await page.keyboard.press('Escape');
	await dialog(page).waitFor({state: 'detached'});
	assert.equal(await selected(page), 5);
	assert.equal(state.writes.length, 0);
});

test('people on a phone: Select first, 44 px controls, a dialog that fits, and no sideways scroll at 390 or 320 px', async t => {
	const people = [...directory(), profile(5, 'Guest with a long family name of several words', 'guest', 2)];
	const {page, state} = await open(t, '/people', {people}, {width: 390, touch: true});
	await what(page).getByText('6 people', {exact: true}).waitFor();
	assert.equal(await overflow(page), 0);
	// One row of chips that scrolls sideways.
	const line = page.locator('.chipline');
	assert.ok(await line.evaluate(el => el.scrollWidth > el.clientWidth && getComputedStyle(el).flexWrap === 'nowrap'));
	assert.equal(new Set(await line.locator('.chip').evaluateAll(list => list.map(el => Math.round(el.getBoundingClientRect().top)))).size, 1);

	// No checkboxes until selecting starts.
	assert.equal(await page.locator('.selectlist .pick').count(), 0);
	await button(page, 'Select').tap();
	assert.equal(await page.locator('.selectlist .pick').count(), 7);
	await tick(page, id(0)).tap();
	await tick(page, id(2)).tap();
	assert.equal(await selected(page), 2);
	const box = await bar(page).boundingBox();
	assert.equal(await bar(page).evaluate(el => getComputedStyle(el).position), 'fixed');
	assert.ok(box.x >= 0 && box.x + box.width <= 390 && box.y + box.height <= 844 && box.y > 700);
	assert.ok(await act(page, 'Access level').locator('span').evaluate(el => el.getBoundingClientRect().width > 40), 'the one action keeps its name');
	for (const control of [...await bar(page).getByRole('button').all(), tick(page, id(0)), all(page), button(page, 'Done'), button(page, 'Refresh'),
		button(page, 'Add person'), page.getByRole('textbox', {name: 'Name of a new person'}), page.locator('label.search'),
		...await line.locator('.chip').all(), ...await page.locator('main .sub-nav a').all(), ...await page.locator('article a.person').all()]) await big(control);
	assert.ok((await head(page).boundingBox()).height <= 64, 'the heading stays one line');
	assert.equal(await overflow(page), 0);

	// The question fits the screen; its choice and its buttons are large.
	await act(page, 'Access level').tap();
	const asked = await dialog(page).boundingBox();
	assert.ok(asked.x >= 0 && asked.x + asked.width <= 390 && asked.y >= 0 && asked.y + asked.height <= 844);
	for (const control of await dialog(page).getByRole('button').all()) await big(control);
	await dialog(page).getByRole('button', {name: 'Blocked'}).tap();
	const [cancel, confirm] = [await button(page, 'Cancel').boundingBox(), await button(page, 'Set 2 profiles to Blocked').boundingBox()];
	assert.ok(cancel.width + confirm.width > asked.width * 0.75, 'the buttons share the full width');
	assert.ok(await dialog(page).evaluate(el => el.scrollWidth <= el.clientWidth));
	await button(page, 'Cancel').tap();
	// Done ends selecting: the selection, the checkboxes and the bar go.
	await button(page, 'Done').tap();
	assert.equal(await bar(page).count(), 0);
	assert.equal(await page.locator('.selectlist .pick').count(), 0);
	assert.equal(state.writes.length, 0);

	await page.setViewportSize({width: 320, height: 700});
	assert.equal(await overflow(page), 0);
	await button(page, 'Select').tap();
	await tick(page, id(5)).tap();
	assert.equal(await overflow(page), 0);
	await act(page, 'Access level').tap();
	assert.ok(await dialog(page).evaluate(el => el.scrollWidth <= el.clientWidth));
	const narrow = await dialog(page).boundingBox();
	assert.ok(narrow.x >= 0 && narrow.x + narrow.width <= 320);
});

// --- A profile and its gallery ---

// Five reference photos: the primary from a guided capture, an upload with an
// automatic photo that was learned from it, one more automatic photo and one
// from a named camera event. Three steps of quality.
const gallery = (extra = {}) => profile(0, 'Resident A', 'resident', 0, {notes: 'Lives here', images: [
	photo(700, {is_primary: true, source: 'guided', quality_score: 0.82}),
	photo(701, {source: 'upload', quality_score: 0.74}),
	photo(702, {source: 'detection_auto', quality_score: 0.31, learned_from: uuid(701)}),
	photo(703, {source: 'detection_auto', quality_score: 0.66}),
	photo(704, {source: 'camera_event', quality_score: 0.5})
], ...extra});
const home = '/people/' + id(0);
const pic = n => uuid(n);

test('profile: the gallery chips count what they would show, the address survives a reload, and the primary photo cannot be selected', async t => {
	const {page, state} = await open(t, home, {people: [gallery()]});
	await what(page).getByText('5 reference photos', {exact: true}).waitFor();
	await page.getByRole('heading', {name: 'Resident A', level: 1}).waitFor();
	assert.equal(await page.locator('header.top .state').innerText(), 'Resident');
	await page.getByText(/^5 reference photos · created /).waitFor();
	assert.equal(await page.getByRole('link', {name: 'People', exact: true}).first().getAttribute('href'), '/people');
	// Every photo but the primary has a checkbox; the primary says what it is.
	assert.equal(await all(page).getAttribute('aria-label'), 'Select all 4 loaded reference photos');
	assert.equal(await page.locator('article .pick input').count(), 4);
	assert.equal(await card(page, pic(700)).locator('.pick').count(), 0);
	assert.equal(await card(page, pic(700)).locator('.tag').innerText(), 'Primary');
	assert.deepEqual(await card(page, pic(700)).getByRole('button').evaluateAll(list => list.map(el => el.getAttribute('aria-label') ?? el.textContent.trim())),
		['Enlarge photo, Approved capture · quality 0.82 · camera.porch · 00000000'], 'the primary has neither Set primary nor Delete');
	await card(page, pic(703)).getByText('Quality 0.66').waitFor();
	await card(page, pic(703)).getByText('camera.porch · front · daylight').waitFor();
	assert.match(await tick(page, pic(703)).getAttribute('aria-label'), /^Select photo, Automatic · quality 0\.66 · camera\.porch · 00000000$/);
	const expected = {Good: '3', Usable: '4', Low: '1'};
	for (const [name, n] of Object.entries(expected)) assert.equal(await count(page, name), n, name);

	// A flat chip: the address is replaced and the selection goes.
	await tick(page, pic(701)).check();
	assert.equal(await selected(page), 1);
	const entries = await page.evaluate(() => history.length);
	await chip(page, 'Usable').click();
	await what(page).getByText('4 of 5 reference photos match').waitFor();
	assert.equal(search(page).get('quality'), 'usable');
	assert.equal(await page.evaluate(() => history.length), entries, 'no history entry for a filter');
	assert.equal(await selected(page), 0);
	assert.equal(await all(page).getAttribute('aria-label'), 'Select all 3 loaded reference photos');
	// A menu chip: only the sources this gallery has, each with its count.
	await menu(page, 'Source').click();
	assert.deepEqual(await page.getByRole('menuitemcheckbox').evaluateAll(list => list.map(el => `${el.querySelector('.name').textContent} ${el.querySelector('.n').textContent}`)),
		['Approved capture 1', 'Approved upload 1', 'Automatic 1', 'Named camera event 1']);
	await item(page, /^Automatic/).click();
	await what(page).getByText('1 of 5 reference photos matches').waitFor();
	assert.equal(search(page).get('source'), 'detection_auto');
	assert.equal(await menu(page, 'Source').locator('b').innerText(), 'Automatic');
	await page.keyboard.press('Escape');
	assert.equal(await page.getByRole('menu').count(), 0);
	assert.ok(await menu(page, 'Source').evaluate(el => el === document.activeElement));
	assert.deepEqual([await count(page, 'Good'), await count(page, 'Usable'), await count(page, 'Low')], ['1', '1', '1'], 'a group is counted without its own filter');

	await page.reload();
	await what(page).getByText('1 of 5 reference photos matches').waitFor();
	assert.equal(await chip(page, 'Usable').getAttribute('aria-pressed'), 'true');
	assert.deepEqual(await page.locator('article').evaluateAll(list => list.map(el => el.dataset.pick)), [pic(703)]);
	// Nothing matches: say so, and offer the way back.
	await chip(page, 'Low').click();
	await what(page).getByText('1 of 5 reference photos matches').waitFor();
	await menu(page, 'Source').click();
	await item(page, /^Approved upload/).click();
	await page.getByRole('heading', {name: 'No photo matches'}).waitFor();
	await page.keyboard.press('Escape');
	await page.locator('.empty').getByRole('button', {name: 'Clear filters'}).click();
	await what(page).getByText('5 reference photos', {exact: true}).waitFor();
	assert.equal(new URL(page.url()).search, '');

	// A photo opens large, and Esc returns to it.
	const large = card(page, pic(701)).getByRole('button', {name: /^Enlarge photo/});
	await large.click();
	await dialog(page).locator('img').waitFor();
	await page.keyboard.press('Escape');
	await dialog(page).waitFor({state: 'detached'});
	assert.ok(await large.evaluate(el => el === document.activeElement));
	assert.equal(state.writes.length, 0);
});

test('profile: selected photos are deleted after one question that says what recognition rests on; a refused photo stays selected', async t => {
	const {page, state} = await open(t, home, {people: [gallery()]});
	await what(page).getByText('5 reference photos', {exact: true}).waitFor();
	assert.equal(await bar(page).count(), 0, 'no bar until something is selected');
	for (const n of [701, 703, 704]) await tick(page, pic(n)).check();
	assert.equal(await selected(page), 3);
	assert.deepEqual(await acts(page), ['Clear selection', 'Delete']);

	await act(page, 'Delete').click();
	await dialog(page).getByRole('heading', {name: 'Delete 3 reference photos of Resident A?'}).waitFor();
	await dialog(page).getByText('This removes these 3 photos and their embeddings from the index. Automatic photos that were learned from them are removed too.').waitFor();
	await dialog(page).getByText('This cannot be undone.').waitFor();
	assert.deepEqual(await facts(page), [
		['Reference photos deleted', '3 of 5', false],
		['Of them learned automatically', '1', false],
		['Recognition of Resident A then rests on', '2 photos', false]
	]);
	// Cancel has the focus: Enter, and Esc, send nothing and keep the selection.
	assert.equal(await focused(page), 'Cancel');
	await page.keyboard.press('Enter');
	await dialog(page).waitFor({state: 'detached'});
	await act(page, 'Delete').click();
	await page.keyboard.press('Escape');
	await dialog(page).waitFor({state: 'detached'});
	assert.equal(state.writes.length, 0);
	assert.equal(await selected(page), 3);

	state.fate[pic(703)] = 'protected';
	await act(page, 'Delete').click();
	await button(page, 'Delete 3 photos').click();
	const result = toast(page, 'Deleted 2 of 3 reference photos.');
	await result.waitFor();
	assert.equal(await result.locator('.msg').innerText(), 'Deleted 2 of 3 reference photos. ' +
		'1 not deleted: is the primary photo, or an automatic primary depends on it. Everything that is not done stays selected. ' +
		'1 automatic photo learned from them was removed too.');
	assert.deepEqual(state.writes, [{path: `/people/${id(0)}/images/bulk/v1/delete`, body: {ids: [pic(701), pic(703), pic(704)]}}]);
	// The refused photo is what is left selected, and it says why.
	await what(page).getByText('2 reference photos', {exact: true}).waitFor();
	assert.deepEqual(await page.locator('article').evaluateAll(list => list.map(el => el.dataset.pick)), [pic(700), pic(703)]);
	assert.deepEqual(await picked(page), [pic(703)]);
	await card(page, pic(703)).getByText('Is the primary photo, or an automatic primary depends on it').waitFor();
	await page.getByText(/^2 reference photos · created /).waitFor();

	await result.getByRole('button', {name: 'Show details'}).click();
	await dialog(page).getByRole('heading', {name: 'Deleted 2 of 3 reference photos.'}).waitFor();
	await dialog(page).getByText('Is the primary photo, or an automatic primary depends on it · 1').waitFor();
	assert.match(await dialog(page).locator('li').innerText(), /^Automatic · quality 0\.66 · camera\.porch · 00000000$/);
	await dialog(page).getByRole('button', {name: 'Close'}).click();
	await result.getByRole('button', {name: 'Dismiss'}).click();
	assert.equal(state.writes.length, 1);
});

test('profile: a gallery of more than a hundred photos goes a hundred at a time, with a warning when none would remain', async t => {
	const images = Array.from({length: 120}, (_, i) => photo(2000 + i, {source: i % 2 ? 'detection_auto' : 'upload'}));
	const {page, state} = await open(t, '/people/' + id(1), {people: [profile(1, 'Resident B', 'guest', 0, {images})]});
	await what(page).getByText('120 reference photos', {exact: true}).waitFor();
	await all(page).check();
	assert.equal(await selected(page), 120);
	await act(page, 'Delete').click();
	await dialog(page).getByRole('heading', {name: 'Delete 120 reference photos of Resident B?'}).waitFor();
	assert.deepEqual(await facts(page), [
		['Reference photos deleted', '120 of 120', false],
		['Of them learned automatically', '60', false],
		['No reference photo remains: Resident B will not be recognised', '0 photos', true]
	]);
	await button(page, 'Delete 120 photos').click();
	await toast(page, 'Deleted 120 reference photos.').waitFor();
	assert.deepEqual(posts(state, '/delete').map(write => write.body.ids.length), [100, 20]);
	assert.deepEqual(posts(state, '/delete').flatMap(write => write.body.ids), images.map(image => image.id));
	await page.getByRole('heading', {name: 'No reference photos yet'}).waitFor();
	await page.getByText('Without a photo, Resident B is not recognised.', {exact: false}).waitFor();
	assert.equal(await selected(page), 0);
	assert.equal(await page.locator('.chipline').count(), 0, 'no filters for an empty gallery');
});

test('profile: one photo is deleted through the same question, another becomes the primary, a photo is uploaded, and the level and notes are saved', async t => {
	const {page, state} = await open(t, home, {people: [gallery()]});
	await what(page).getByText('5 reference photos', {exact: true}).waitFor();
	// One photo, from its own button: the same dialog, for one.
	await card(page, pic(704)).getByRole('button', {name: /^Delete this photo, Named camera event/}).click();
	await dialog(page).getByRole('heading', {name: 'Delete 1 reference photo of Resident A?'}).waitFor();
	assert.deepEqual(await facts(page), [['Reference photos deleted', '1 of 5', false], ['Recognition of Resident A then rests on', '4 photos', false]]);
	assert.equal(await focused(page), 'Cancel');
	await page.keyboard.press('Enter');
	await dialog(page).waitFor({state: 'detached'});
	assert.equal(state.writes.length, 0);
	await card(page, pic(704)).getByRole('button', {name: /^Delete this photo/}).click();
	await button(page, 'Delete 1 photo').click();
	await toast(page, 'Deleted 1 reference photo.').waitFor();
	assert.deepEqual(state.writes, [{path: `/people/${id(0)}/images/bulk/v1/delete`, body: {ids: [pic(704)]}}]);
	await what(page).getByText('4 reference photos', {exact: true}).waitFor();

	// Another primary: the old one can be selected now, the new one cannot.
	await card(page, pic(701)).getByRole('button', {name: 'Set primary'}).click();
	await toast(page, 'Primary photo changed.').waitFor();
	assert.equal(state.writes.at(-1).path, `/people/${id(0)}/images/${pic(701)}/set-primary`);
	await card(page, pic(701)).locator('.tag', {hasText: 'Primary'}).waitFor();
	await card(page, pic(700)).hover();
	assert.equal(await card(page, pic(700)).locator('.pick').count(), 1);
	assert.equal(await card(page, pic(701)).locator('.pick').count(), 0);

	// An upload is saved at once. A photo without one clear face is refused in plain words.
	await page.getByText('Upload an existing photo').click();
	const enroll = button(page, 'Enroll image');
	assert.ok(await enroll.isDisabled());
	const file = {name: 'photo.jpg', mimeType: 'image/jpeg', buffer: Buffer.from(state.crop, 'base64')};
	await page.getByLabel('Photo to upload').setInputFiles(file);
	await enroll.click();
	await toast(page, 'Reference photo added for Resident A.').waitFor();
	await what(page).getByText('5 reference photos', {exact: true}).waitFor();
	assert.equal(state.writes.at(-1).path, `/people/${id(0)}/images`);
	state.fate.upload = 422;
	await page.getByLabel('Photo to upload').setInputFiles(file);
	await enroll.click();
	await toast(page, 'The photo was not saved: it must show one clear face.').waitFor();
	assert.equal(state.people[0].images.length, 5);

	// The access level and the notes are saved together.
	const save = button(page, 'Save');
	assert.ok(await save.isDisabled());
	const level = page.getByLabel('Access level');
	assert.deepEqual(await level.locator('option').allInnerTexts(), ['Resident', 'Guest', 'Blocked', 'Not set']);
	await level.selectOption('guest');
	await page.getByLabel('Notes').fill('Visits at weekends');
	const before = state.writes.length;
	await save.click();
	await toast(page, 'Saved. Resident A is Guest.').waitFor();
	assert.deepEqual(state.writes.at(-1), {path: '/people/' + id(0), body: {access_level: 'guest', notes: 'Visits at weekends'}, method: 'PATCH'});
	assert.equal(state.writes.length, before + 1);
	assert.equal(await page.locator('header.top .state').innerText(), 'Guest');
	assert.ok(await save.isDisabled());
	// A lost reply is a failure that says what to do, and nothing is sent again.
	state.lose = () => true;
	await level.selectOption('blocked');
	await save.click();
	await toast(page, 'The access level and notes may not have been saved').waitFor();
	assert.equal(state.writes.length, before + 2);
	assert.equal(await page.locator('header.top .state').innerText(), 'Guest');
});

test('profile: deleting the profile asks once with what goes with it; Cancel and Esc send nothing', async t => {
	const person = gallery();
	const other = profile(1, 'Resident B', 'guest', 1);
	const {page, state} = await open(t, home, {people: [person, other], events: [event(1, named(person)), event(2, named(person)), event(3, named(other)), event(4)]});
	await what(page).getByText('5 reference photos', {exact: true}).waitFor();
	const ask = button(page, 'Delete this profile');
	await ask.click();
	await dialog(page).getByRole('heading', {name: 'Delete the profile of Resident A?'}).waitFor();
	await dialog(page).getByText('The cameras will no longer recognise Resident A.', {exact: false}).waitFor();
	await dialog(page).getByText('Face events stay in Face events and lose this name. This cannot be undone.').waitFor();
	await dialog(page).getByText('Counting…').waitFor({state: 'detached'});
	assert.deepEqual(await facts(page), [['Reference photos removed', '5', false], ['Face events that lose this name', '2', true]]);
	assert.equal(new URLSearchParams(state.facets.at(-1)).get('person_id'), id(0));
	assert.equal(await focused(page), 'Cancel');
	await page.keyboard.press('Enter');
	await dialog(page).waitFor({state: 'detached'});
	assert.ok(await ask.evaluate(el => el === document.activeElement), 'the focus returns to the button');
	await ask.click();
	await page.keyboard.press('Escape');
	await dialog(page).waitFor({state: 'detached'});
	assert.equal(state.writes.length, 0);
	assert.equal(state.people.length, 2);

	// The count is a help, not a condition: without it the dialog says so.
	state.away.add('/detections/facets/v1');
	await ask.click();
	await dialog(page).getByText('Could not be counted').waitFor();
	assert.deepEqual((await facts(page))[1], ['Face events that lose this name', 'Could not be counted', true]);
	await dialog(page).getByRole('button', {name: 'Delete profile', exact: true}).click();
	await page.waitForURL(origin + '/people');
	await toast(page, 'Deleted the profile of Resident A. 5 reference photos removed.').waitFor();
	assert.deepEqual(state.writes, [{path: '/people/' + id(0), body: null, method: 'DELETE'}]);
	await what(page).getByText('1 person', {exact: true}).waitFor();
	assert.deepEqual(state.events.filter(e => e.person_id === id(0)), []);
});

test('profile: loading shows a skeleton, a failure says so with Try again, and a missing profile leads back to the list', async t => {
	let release;
	const {page, state} = await open(t, home, {people: [gallery()]}, {prepare: state => (release = state.hold(home))});
	const busy = page.getByRole('status', {name: 'Loading the profile'});
	await busy.waitFor();
	assert.equal(await busy.getAttribute('aria-busy'), 'true');
	await page.getByRole('heading', {name: 'Profile', level: 1}).waitFor();
	state.away.add(home);
	release();
	await page.getByRole('heading', {name: 'This profile could not be loaded'}).waitFor();
	await page.getByText('The face service did not answer. Nothing was changed.').waitFor();
	state.away.clear();
	await button(page, 'Try again').click();
	await what(page).getByText('5 reference photos', {exact: true}).waitFor();
	await page.getByRole('heading', {name: 'Resident A', level: 1}).waitFor();

	await page.goto(origin + '/people/' + id(77));
	await page.getByRole('heading', {name: 'No such profile'}).waitFor();
	assert.equal(await page.getByRole('link', {name: 'Back to People'}).getAttribute('href'), '/people');
	assert.equal(state.writes.length, 0);
});

test('profile: the keyboard selects photos, asks to delete them and keeps out of fields, menus and dialogs', async t => {
	const {page, state} = await open(t, home, {people: [gallery()]});
	await what(page).getByText('5 reference photos', {exact: true}).waitFor();
	// x selects the focused photo, Shift x the range from the last one.
	await card(page, pic(702)).focus();
	await page.keyboard.press('x');
	assert.deepEqual(await picked(page), [pic(702)]);
	const height = (await card(page, pic(702)).boundingBox()).height;
	await card(page, pic(704)).focus();
	await page.keyboard.press('Shift+X');
	assert.deepEqual(await picked(page), [pic(702), pic(703), pic(704)]);
	assert.equal((await card(page, pic(702)).boundingBox()).height, height, 'a selected photo keeps its size');
	// A click with Shift does the same with the mouse.
	await page.keyboard.press('Escape');
	assert.equal(await selected(page), 0);
	await tick(page, pic(701)).check();
	await tick(page, pic(703)).click({modifiers: ['Shift']});
	assert.deepEqual(await picked(page), [pic(701), pic(702), pic(703)]);
	// The primary photo is never selected.
	await card(page, pic(700)).focus();
	await page.keyboard.press('x');
	assert.equal(await selected(page), 3);
	await page.keyboard.press('Control+a');
	assert.equal(await selected(page), 4);
	assert.ok(await all(page).isChecked());

	// Delete asks about the selection. Under the dialog no letter fires.
	await page.keyboard.press('Delete');
	await dialog(page).getByRole('heading', {name: 'Delete 4 reference photos of Resident A?'}).waitFor();
	await page.keyboard.press('x');
	await page.keyboard.press('Escape');
	await dialog(page).waitFor({state: 'detached'});
	assert.equal(await selected(page), 4);
	// In a field and in a menu the keys are the field's and the menu's.
	await page.getByLabel('Notes').focus();
	for (const key of ['x', 'Delete', 'Control+a']) await page.keyboard.press(key);
	assert.equal(await dialog(page).count(), 0);
	assert.equal(await page.getByLabel('Notes').inputValue(), 'Lives herex');
	await page.keyboard.press('Escape');
	assert.equal(await selected(page), 4, 'Esc in a field leaves the selection');
	await menu(page, 'Source').click();
	await item(page, /^Automatic/).waitFor();
	for (const key of ['x', 'Delete']) await page.keyboard.press(key);
	assert.equal(await dialog(page).count(), 0);
	await page.keyboard.press('Escape');
	assert.equal(await selected(page), 4, 'Esc closes the menu first');
	await card(page, pic(701)).focus();
	await page.keyboard.press('Escape');
	assert.equal(await selected(page), 0);

	// With nothing selected, Delete asks about the focused photo; the primary cannot go.
	await card(page, pic(703)).focus();
	await page.keyboard.press('Delete');
	await dialog(page).getByRole('heading', {name: 'Delete 1 reference photo of Resident A?'}).waitFor();
	await page.keyboard.press('Escape');
	await card(page, pic(700)).focus();
	await page.keyboard.press('Delete');
	await toast(page, 'The primary photo cannot be deleted. Make another photo the primary first.').waitFor();
	assert.equal(await dialog(page).count(), 0);
	assert.equal(state.writes.length, 0);
});

test('profile on a phone: Select first, 44 px controls, a question that fits, and no sideways scroll at 390 or 320 px', async t => {
	const {page, state} = await open(t, home, {people: [gallery({name: 'Resident with a long family name of several words'})]}, {width: 390, touch: true});
	await what(page).getByText('5 reference photos', {exact: true}).waitFor();
	await page.getByText('Reference coverage', {exact: true}).waitFor();
	assert.equal(await overflow(page), 0);
	const line = page.locator('.chipline');
	assert.equal(new Set(await line.locator('.chip').evaluateAll(list => list.map(el => Math.round(el.getBoundingClientRect().top)))).size, 1, 'one row of chips');
	assert.equal(await line.evaluate(el => getComputedStyle(el).flexWrap), 'nowrap');
	// A menu opens as a sheet from the bottom of the screen.
	await menu(page, 'Source').tap();
	const sheet = await page.getByRole('menu').boundingBox();
	assert.ok(sheet.x >= 0 && sheet.x + sheet.width <= 390 && sheet.y + sheet.height > 800 && sheet.y + sheet.height <= 844);
	await page.keyboard.press('Escape');

	// No checkboxes until selecting starts.
	assert.equal(await page.locator('.selectlist .pick').count(), 0);
	await button(page, 'Select').tap();
	assert.equal(await page.locator('.selectlist .pick').count(), 5);
	await tick(page, pic(701)).tap();
	await tick(page, pic(702)).tap();
	assert.equal(await selected(page), 2);
	const box = await bar(page).boundingBox();
	assert.equal(await bar(page).evaluate(el => getComputedStyle(el).position), 'fixed');
	assert.ok(box.x >= 0 && box.x + box.width <= 390 && box.y + box.height <= 844 && box.y > 700);
	for (const control of [...await bar(page).getByRole('button').all(), tick(page, pic(701)), all(page), button(page, 'Done'), button(page, 'Refresh'),
		page.getByRole('link', {name: 'People', exact: true}).first(), page.getByLabel('Access level'), page.getByLabel('Notes'), button(page, 'Save'),
		button(page, 'Guide a new photo'), page.locator('details.upload summary'), button(page, 'Delete this profile'),
		...await card(page, pic(701)).locator('.acts').getByRole('button').all(),
		...await line.locator('.chip').all(), ...await page.locator('main .sub-nav a').all()]) await big(control);
	assert.ok((await head(page).boundingBox()).height <= 64, 'the heading stays one line');
	assert.equal(await overflow(page), 0);

	// The question fits the screen and its buttons share the full width.
	await act(page, 'Delete').tap();
	await dialog(page).getByRole('heading', {name: /^Delete 2 reference photos of Resident with/}).waitFor();
	const asked = await dialog(page).boundingBox();
	assert.ok(asked.x >= 0 && asked.x + asked.width <= 390 && asked.y >= 0 && asked.y + asked.height <= 844);
	const [cancel, confirm] = [await button(page, 'Cancel').boundingBox(), await button(page, 'Delete 2 photos').boundingBox()];
	assert.ok(cancel.height >= 44 && confirm.height >= 44 && cancel.width + confirm.width > asked.width * 0.75);
	assert.ok(await dialog(page).evaluate(el => el.scrollWidth <= el.clientWidth));
	await button(page, 'Cancel').tap();
	await button(page, 'Done').tap();
	assert.equal(await bar(page).count(), 0);
	await button(page, 'Delete this profile').tap();
	const wide = await dialog(page).boundingBox();
	assert.ok(wide.x >= 0 && wide.x + wide.width <= 390);
	assert.ok(await dialog(page).evaluate(el => el.scrollWidth <= el.clientWidth));
	await button(page, 'Cancel').tap();
	assert.equal(state.writes.length, 0);

	await page.setViewportSize({width: 320, height: 700});
	assert.equal(await overflow(page), 0);
	await page.getByText('Upload an existing photo').tap();
	assert.equal(await overflow(page), 0);
	for (const control of [button(page, 'Enroll image'), ...await card(page, pic(701)).locator('.acts').getByRole('button').all()]) await big(control);
});

// --- The single-face dialogs ---

const fits = async (page, width) => {
	const box = await dialog(page).locator('.ui').first().boundingBox();
	assert.ok(box.x >= 0 && box.x + box.width <= width + 0.5, `the dialog spans ${box.x} to ${box.x + box.width} of ${width}`);
};
const order = page => dialog(page).locator('.buttons button').evaluateAll(list => list.map(el => [el.textContent.trim(), el.classList.contains('primary')]));

/** The single-face routes the dialogs read: one preview, one visit's appearances, the home cameras and one guided still.
 *  `sent` collects whatever would label, ignore or save; a still that is asked for or thrown away is counted in `stills`. */
async function single(page, state, sent, stills = []) {
	await page.route('**/face/detections/*/review/v2', route => {
		if (route.request().method() !== 'GET') { sent.push(route.request().url()); return route.abort(); }
		const key = new URL(route.request().url()).pathname.split('/').at(-3);
		return route.fulfill({json: {id: key, revision: 0, review_state: 'auto', person_id: null, person_name: null, actions: ['label', 'dismiss'],
			undo: null, crop_jpeg: state.crop, evidence_id: 'a1'.repeat(32), embedding_contributed: false}});
	});
	await page.route('**/face/detections/*/related/v1*', route => {
		if (route.request().method() !== 'GET') { sent.push(route.request().url()); return route.abort(); }
		return route.fulfill({json: {token: uuid(2), items: [2, 31, 32].map((n, i) => ({id: uuid(n), camera: 'camera.porch',
			captured_at: '2026-01-05T10:0' + i + ':00.000Z', review_state: 'auto', revision: 0, evidence_id: 'a1'.repeat(32), crop_jpeg: state.crop}))}});
	});
	await page.route('**/face/cameras', route => route.fulfill({json: [{camera_entity: 'camera.porch', camera_exists: true}, {camera_entity: 'camera.drive', camera_exists: true}]}));
	await page.route('**/face/people/*/gallery/v1', route => {
		if (route.request().method() === 'GET') return route.fallback();
		const body = route.request().postDataJSON();
		if (!['capture', 'discard'].includes(body.action)) { sent.push(body.action); return route.abort(); }
		stills.push(body.action);
		return route.fulfill({json: {person_id: id(0), action: body.action, camera: body.camera, sample_id: body.sample_id,
			conditions: {angle: 'front', lighting: 'day', outdoor: true, hat: false}, crop_jpeg: state.crop, proof: 'a1'.repeat(32), ttl_seconds: 60}});
	});
}

test('dialogs: one face and its related appearances are reviewed on the shared sheet, the safe button first, and nothing is sent before the last step', async t => {
	const people = [profile(0, 'Resident A', 'resident', 1)];
	const events = [event(1), event(2, {appearances: 3, group_revision: 'a1'.repeat(32)})];
	const {page, state} = await open(t, '/people/unknowns', {people, events});
	const sent = [];
	await single(page, state, sent);

	// One face: the sheet, a field and buttons of the shared kind, and Back before the button that saves.
	await button(page, 'Review face').first().click();
	const label = page.getByRole('combobox', {name: 'Label this face'});
	await label.selectOption('new');
	assert.equal(await dialog(page).locator('section.ui.sheet').count(), 1);
	const name = dialog(page).getByLabel('New person name');
	assert.ok(await name.evaluate(el => el.classList.contains('field') && el.offsetHeight >= 44 && parseFloat(getComputedStyle(el).fontSize) >= 16));
	assert.ok(await dialog(page).getByRole('button').evaluateAll(list => list.every(el => el.classList.contains('btn'))));
	assert.ok(await button(page, 'Review label').isDisabled());
	// A key that acts on the list behind does nothing under the dialog.
	await dialog(page).getByRole('heading').focus();
	await page.keyboard.press('x');
	await page.keyboard.press('Control+a');
	assert.equal(await selected(page), 0);
	await label.selectOption(id(0));
	await button(page, 'Review label').click();
	await dialog(page).getByText('Label this face as').waitFor();
	assert.deepEqual(await order(page), [['Back', false], ['Save label', true]]);
	await button(page, 'Back').click();
	await button(page, 'Close').click();
	assert.equal(await dialog(page).count(), 0);

	// The appearances of one visit: each is a named checkbox, only the face itself is in at first, and a chosen row is marked.
	await button(page, 'Related appearances').click();
	assert.equal(await dialog(page).locator('section.ui.sheet').count(), 1);
	const boxes = dialog(page).getByRole('checkbox');
	await dialog(page).getByText('1 selected · 2 excluded').waitFor();
	assert.equal(await boxes.count(), 3);
	assert.match(await boxes.first().getAttribute('aria-label'), /^camera\.porch, .+, 00000000$/);
	assert.equal(await dialog(page).locator('.pick input').count(), 3);
	await boxes.nth(2).focus();
	await page.keyboard.press('Space');
	await dialog(page).getByText('2 selected · 1 excluded').waitFor();
	assert.equal(await dialog(page).locator('.item[data-picked]').count(), 2);
	assert.equal(await selected(page), 0);
	assert.deepEqual(await order(page), [['Ignore selected', false], ['Label selected', true]]);
	assert.ok(await button(page, 'Label selected').isDisabled());
	await button(page, 'Ignore selected').click();
	assert.deepEqual(await order(page), [['Back', false], ['Confirm changes', true]]);
	await button(page, 'Back').click();
	await page.keyboard.press('Escape');
	assert.equal(await dialog(page).count(), 0);
	assert.deepEqual(sent, []);
	assert.deepEqual(state.writes, []);
});

test('dialogs: the guide to a new photo and the enlarged photo use the shared sheet and buttons, and a still is only saved with consent', async t => {
	const {page, state} = await open(t, home, {people: [gallery()]});
	const sent = [], stills = [];
	await single(page, state, sent, stills);

	// Coverage is one panel of the page, with the guide as its main button.
	const coverage = page.getByRole('region', {name: 'Reference coverage'});
	assert.ok(await coverage.evaluate(el => el.classList.contains('panel')));
	await coverage.getByRole('button', {name: 'Guide a new photo'}).click();
	assert.equal(await dialog(page).locator('section.ui.sheet').count(), 1);
	assert.deepEqual(await order(page), [['Cancel', false], ['Capture one photo', true]]);
	assert.ok(await button(page, 'Capture one photo').isDisabled());
	assert.deepEqual(stills, []);
	await dialog(page).getByRole('combobox', {name: 'Home camera'}).selectOption('camera.porch');
	await button(page, 'Capture one photo').click();
	const consent = dialog(page).getByLabel(/I have permission to save/);
	await consent.waitFor();
	assert.deepEqual(await order(page), [['Discard photo', false], ['Add reference photo', true]]);
	assert.ok(await button(page, 'Add reference photo').isDisabled());
	await consent.check();
	assert.ok(await button(page, 'Add reference photo').isEnabled());
	await button(page, 'Discard photo').click();
	assert.equal(await dialog(page).count(), 0);
	// The still that was not saved is thrown away, and nothing else was asked of the service.
	for (let waited = 0; stills.length < 2 && waited < 40; waited++) await page.waitForTimeout(50);
	assert.deepEqual(stills, ['capture', 'discard']);
	assert.deepEqual(sent, []);

	// A photo at full size: one Close button, and Esc.
	await card(page, pic(701)).getByRole('button', {name: /^Enlarge photo/}).click();
	const close = dialog(page).getByRole('button', {name: 'Close'});
	assert.ok(await close.evaluate(el => el.classList.contains('btn')));
	await big(close);
	await page.keyboard.press('Delete');
	assert.equal(await page.getByRole('dialog').count(), 1);
	await page.keyboard.press('Escape');
	assert.equal(await dialog(page).count(), 0);
	assert.deepEqual(state.writes, []);
});

test('dialogs on a phone: each fits 390 and 320 px with 44 px controls', async t => {
	const people = [gallery()];
	const events = [event(1), event(2, {appearances: 3, group_revision: 'a1'.repeat(32)})];
	const {page, state} = await open(t, '/people/unknowns', {people, events}, {width: 390, touch: true});
	await single(page, state, []);
	for (const width of [390, 320]) {
		await page.setViewportSize({width, height: 760});
		await page.goto(origin + '/people/unknowns');
		await button(page, 'Review face').first().tap();
		await page.getByRole('combobox', {name: 'Label this face'}).selectOption('new');
		await fits(page, width);
		for (const control of [...await dialog(page).getByRole('button').all(), dialog(page).getByLabel('New person name')]) await big(control, 'review ' + width);
		await button(page, 'Close').tap();

		await button(page, 'Related appearances').tap();
		await dialog(page).getByText('1 selected · 2 excluded').waitFor();
		await fits(page, width);
		for (const control of [...await dialog(page).getByRole('button').all(), ...await dialog(page).locator('.pick').all()]) await big(control, 'related ' + width);
		await dialog(page).locator('.pick').nth(1).tap();
		await dialog(page).getByText('2 selected · 1 excluded').waitFor();
		await button(page, 'Close').tap();

		await page.goto(origin + home);
		await button(page, 'Guide a new photo').tap();
		await dialog(page).getByRole('combobox', {name: 'Home camera'}).selectOption('camera.porch');
		await fits(page, width);
		for (const control of await dialog(page).getByRole('button').all()) await big(control, 'guide ' + width);
		await button(page, 'Capture one photo').tap();
		await dialog(page).getByLabel(/I have permission to save/).waitFor();
		await fits(page, width);
		for (const control of await dialog(page).getByRole('button').all()) await big(control, 'still ' + width);
		assert.ok((await dialog(page).locator('label.check').boundingBox()).height >= 44);
		await button(page, 'Discard photo').tap();
		assert.equal(await overflow(page), 0);
	}
	assert.deepEqual(state.writes, []);
});
