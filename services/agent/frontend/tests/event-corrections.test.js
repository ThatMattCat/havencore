// The owner's corrections in the event view, against the in-memory camera
// worker: "It should have been" after "Wrong", "Yes, NAME" and "Not NAME" on
// a person, "Not a cat" with what it was on an animal, each with its
// reversal and its refusals, by keyboard and on a phone. Invented data only
// (fixtures-event-view.js). Rebuild before running: the pages are loaded
// from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { cameraService, dashboard, origin, poll, until } from './cameras-harness.js';
import { accepted } from './corrections-harness.js';
import { at } from './fixtures-cameras.js';
import { ids, service } from './fixtures-event-view.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

const button = (scope, name) => scope.getByRole('button', {name, exact: true});
const toast = (page, text) => page.locator('.toast').getByText(text).last();
const view = (page, id) => page.locator(`[data-open-event="${id}"]`);
const card = (event, id) => event.locator(`[data-subject="${id}"]`);
const heading = scope => scope.getByRole('heading', {level: 4}).innerText().then(text => text.replace(/\s+/g, ' ').trim());
const writes = (state, path) => state.writes.filter(write => write.path === path).map(write => [write.method, write.body]);
const find = (state, id) => state.events.find(event => event.id === id);
const pressed = async (scope, name) => (await button(scope, name).getAttribute('aria-pressed')) === 'true';
const BUSY = {status: 409, detail: 'This event is being analysed again. Try again when it is done.'};

// Everything of a form is inside it: nothing is laid over what follows.
async function holds(form, parts, where) {
	const box = await form.boundingBox();
	for (const part of parts) {
		const inner = await part.boundingBox();
		assert.ok(inner.x >= box.x - 1 && inner.y >= box.y - 1 && inner.x + inner.width <= box.x + box.width + 1 && inner.y + inner.height <= box.y + box.height + 1,
			`${where}: ${JSON.stringify(inner)} is inside ${JSON.stringify(box)}`);
	}
}

// One event, opened by its address, on a worker that stores corrections.
async function open(t, id, {width = 1366, height = 900, prepare, options = {}} = {}) {
	const {page} = await dashboard(browser, t, width, {timezoneId: 'Asia/Tokyo', viewport: {width, height}, ...options});
	const state = await cameraService(page, service());
	Object.assign(state.health, accepted());
	prepare?.(state);
	await page.goto(`${origin}/cameras?event=${id}`);
	await view(page, id).waitFor();
	return {page, state, event: view(page, id)};
}

test('after "Wrong" the owner says what it should have been: the event shows that level as theirs, with the verdict\'s own beside it', async t => {
	const {page, state, event} = await open(t, ids.TALL);
	const path = `events/${ids.TALL}/feedback`;
	const badge = event.locator('.headline .verdict');
	assert.equal(await badge.getAttribute('data-level'), 'notable');
	assert.equal(await event.getByText('It should have been').count(), 0, 'nothing to say before "Wrong"');

	await button(event, 'Wrong').click();
	const group = event.getByRole('group', {name: 'It should have been'});
	await group.waitFor();
	assert.deepEqual(await group.getByRole('button').allInnerTexts(), ['No concern', 'Concern'], 'the levels the verdict did not give');
	await button(group, 'No concern').click();
	await toast(page, 'Noted: it should have been No concern. This event now shows your answer.').waitFor();
	assert.deepEqual(writes(state, path).at(-1), ['PUT', {right: false, note: '', should: 'none'}]);
	const yours = event.locator('[data-owner-level]');
	assert.equal(await yours.innerText(), 'You said: No concern. The model said: Notable.');
	assert.equal(await badge.getAttribute('data-level'), 'none', 'the headline shows the owner\'s level');
	await event.locator('.headline').getByText('Your answer', {exact: true}).waitFor();
	assert.equal(await pressed(group, 'No concern'), true);
	// What the model decided is still said as the model's.
	await event.getByText(/^Judged by the chat model at /).waitFor();
	await event.getByText(/The chat model is told about it when it judges a similar event\./).waitFor();
	assert.equal(await event.getByRole('link', {name: 'write a household note'}).getAttribute('href'), '/cameras/settings');
	// The stored verdict is not touched.
	assert.equal(find(state, ids.TALL).verdict.level, 'notable');

	// A note saved afterwards keeps the level, and so does "Wrong" from the keyboard.
	const note = page.getByLabel('Note on this verdict');
	await note.fill('The neighbour, as every afternoon');
	await note.press('Enter');
	await toast(page, 'Note saved.').waitFor();
	assert.deepEqual(writes(state, path).at(-1), ['PUT', {right: false, note: 'The neighbour, as every afternoon', should: 'none'}]);
	const sent = writes(state, path).length;
	await event.locator('h2').focus();
	await page.keyboard.press('w');
	await until(() => writes(state, path).length, sent + 1);
	assert.deepEqual(writes(state, path).at(-1), ['PUT', {right: false, note: 'The neighbour, as every afternoon', should: 'none'}]);
	await event.locator('[data-owner-level="none"]').waitFor();

	// "Why?" says whose level it is, and "Judge again" leaves the owner's answer alone.
	await button(event, 'Why?').click();
	await event.getByText('You said: No concern. The model said: Notable. Yours is the one this event shows.').waitFor();
	await event.getByText(/Your answer stays: only the verdict beside it is replaced\./).waitFor();
	await button(event, 'Judge again').click();
	await toast(page, 'Judged again.').waitFor();
	assert.equal(await yours.innerText(), 'You said: No concern. The model said: Notable.');
	assert.equal(find(state, ids.TALL).feedback.should, 'none');

	// Another level replaces it; the same one pressed again, or the button, takes it back.
	await button(group, 'Concern').click();
	await event.locator('[data-owner-level="concern"]').waitFor();
	assert.equal(await yours.innerText(), 'You said: Concern. The model said: Notable.');
	await button(group, 'Concern').click();
	await toast(page, 'Your correction was removed.').waitFor();
	assert.deepEqual(writes(state, path).at(-1), ['PUT', {right: false, note: 'The neighbour, as every afternoon'}]);
	await yours.waitFor({state: 'detached'});
	assert.equal(await badge.getAttribute('data-level'), 'notable');
	await event.getByText('You said wrong').waitFor();
	await button(group, 'No concern').click();
	await yours.waitFor();
	await button(event, 'Remove my correction').click();
	await yours.waitFor({state: 'detached'});
	assert.equal(await button(event, 'Remove my correction').count(), 0);
	assert.equal(await page.getByLabel('Note on this verdict').inputValue(), 'The neighbour, as every afternoon', '"wrong" and the note stay');

	// "Right" after all drops the level; "Remove my answer" removes everything.
	await button(group, 'No concern').click();
	await yours.waitFor();
	await button(event, 'Right').click();
	await event.getByText('You said right').waitFor();
	assert.deepEqual(writes(state, path).at(-1), ['PUT', {right: true, note: 'The neighbour, as every afternoon'}]);
	assert.equal(await yours.count(), 0);
	assert.equal(await event.getByText('It should have been').count(), 0);
});

test('a level the worker refuses is said and nothing changes, and an event the model gave no verdict for can still be given one', async t => {
	const {page, state, event} = await open(t, ids.TALL);
	const key = `PUT events/${ids.TALL}/feedback`;
	await button(event, 'Wrong').click();
	state.refuse[key] = BUSY;
	await button(event.getByRole('group', {name: 'It should have been'}), 'Concern').click();
	await toast(page, `Could not save: ${BUSY.detail}`).waitFor();
	assert.equal(await event.locator('[data-owner-level]').count(), 0);
	assert.equal(await event.locator('.headline .verdict').getAttribute('data-level'), 'notable');
	assert.equal(find(state, ids.TALL).feedback.should, undefined);
	delete state.refuse[key];

	// No verdict: nothing to call right or wrong, but the owner can say what it is.
	await page.goto(`${origin}/cameras?event=${ids.NO_VERDICT}`);
	const none = view(page, ids.NO_VERDICT);
	await none.getByText('The chat model gave no verdict').waitFor();
	assert.equal(await button(none, 'Wrong').count(), 0);
	const group = none.getByRole('group', {name: 'It should be'});
	assert.deepEqual(await group.getByRole('button').allInnerTexts(), ['No concern', 'Notable', 'Concern']);
	await button(group, 'Notable').click();
	assert.equal(await none.locator('[data-owner-level="notable"]').innerText(), 'You said: Notable. There was no verdict.');
	assert.deepEqual(writes(state, `events/${ids.NO_VERDICT}/feedback`).at(-1), ['PUT', {right: false, note: '', should: 'notable'}]);
	assert.equal(await none.locator('.headline .verdict').getAttribute('data-level'), 'notable');
	await button(none, 'Judge again').waitFor();
	await button(none, 'Remove my answer').click();
	await toast(page, 'Your answer was removed.').waitFor();
	assert.equal(await none.locator('[data-owner-level]').count(), 0);
	assert.deepEqual(writes(state, `events/${ids.NO_VERDICT}/feedback`).at(-1), ['PUT', {right: null, note: ''}]);
});

test('"Yes, NAME" and "Not NAME" correct who a person is on this event, enrol nobody, and can be removed', async t => {
	const {page, state, event} = await open(t, ids.YARD_NEXT);
	const path = `events/${ids.YARD_NEXT}/subjects/s1/identity`;
	const person = card(event, 's1');
	assert.equal(await heading(person), 'Probably Resident A Carried over');
	await person.getByText('Your word is kept with this event and never teaches recognition. To teach it, use “Who is this?”.').waitFor();

	// A carried name the owner confirms: the subject is that person, by the owner's word.
	await button(person, 'Yes, Resident A').click();
	await toast(page, 'Noted: this is Resident A. The event is being judged again.').waitFor();
	assert.deepEqual(writes(state, path), [['POST', {confirm: true}]]);
	assert.equal(await heading(person), 'Resident A Named by you');
	await person.getByText('Named by you. No face matched in this event.').waitFor();
	const said = person.locator('[data-corrected="identity"]');
	assert.equal(await said.locator('p').innerText(), 'You said this is Resident A. The analysis carried the name Resident A over from the event at 17:42.');
	for (const name of ['Yes, Resident A', 'Not Resident A']) assert.equal(await button(person, name).count(), 0, 'one correction at a time');
	await person.getByText(/never teaches recognition/).waitFor();
	// A newer verdict, which the worker makes a few seconds later, is shown without a reload.
	Object.assign(find(state, ids.YARD_NEXT).verdict, {reason: 'Resident A, named by the owner, walked the dog in the back yard.', at: at(ids.YARD_NEXT, 4 * 3600000)});
	await poll(page);
	await event.getByRole('heading', {level: 2, name: 'Resident A, named by the owner, walked the dog in the back yard.'}).waitFor();

	await button(said, 'Remove my correction').click();
	await toast(page, 'Your correction was removed. The event is being judged again.').waitFor();
	assert.deepEqual(writes(state, path).at(-1), ['DELETE', null]);
	assert.equal(await heading(person), 'Probably Resident A Carried over');
	assert.equal(await said.count(), 0);

	// "Not NAME": the name is no longer carried onto this person.
	await button(person, 'Not Resident A').click();
	await toast(page, 'Noted: this is not Resident A. The event is being judged again.').waitFor();
	assert.deepEqual(writes(state, path).at(-1), ['POST', {name: null}]);
	assert.equal(await heading(person), 'Person No usable face Corrected by you');
	assert.equal(await said.locator('p').innerText(), 'You said this is not Resident A. The analysis carried the name Resident A over from the event at 17:42.');
	assert.equal(find(state, ids.YARD_NEXT).analysis.subjects[0].carried, undefined);
	// It is on the event when it opens again.
	await page.reload();
	await said.waitFor();
	await button(said, 'Remove my correction').click();
	await button(person, 'Not Resident A').waitFor();

	// A face that was recognised: "Not NAME" leaves an unknown person, who can still be named with "Who is this?".
	await page.goto(`${origin}/cameras?event=${ids.YARD_FIRST}`);
	const first = card(view(page, ids.YARD_FIRST), 's1');
	assert.equal(await heading(first), 'Resident A Recognised');
	await button(first, 'Yes, Resident A').waitFor();
	await button(first, 'Not Resident A').click();
	await toast(page, 'Noted: this is not Resident A. The event is being judged again.').waitFor();
	assert.equal(await heading(first), 'Unknown person Unknown Corrected by you');
	assert.equal(await first.locator('[data-corrected="identity"] p').innerText(), 'You said this is not Resident A. The analysis recognised Resident A by face.');
	await button(first, 'Who is this?').waitFor();
	await button(first, 'Remove my correction').click();
	await first.getByText('Recognised by face in this event.').waitFor();
	await button(first, 'Yes, Resident A').click();
	assert.equal(await first.locator('[data-corrected="identity"] p').innerText(), 'You said this is Resident A. The analysis recognised them by face too.');
	assert.equal(await heading(first), 'Resident A Recognised Corrected by you');

	// Nothing was enrolled and nobody was created.
	assert.deepEqual(state.writes.filter(write => /enrol|face\/people/.test(write.path)), []);
	// The corrected cards show no score, and nothing of the worker's internals.
	assert.doesNotMatch(await first.locator('[data-corrected]').innerText(), /\d\.\d|Clear|Fluent/);
});

test('"Not a dog" asks what it was: an animal of the worker\'s list, not an animal, or nothing; the card follows and it can be removed', async t => {
	const {page, state, event} = await open(t, ids.YARD_NEXT);
	const path = `events/${ids.YARD_NEXT}/subjects/s2/species`;
	const dog = card(event, 's2');
	assert.equal(await heading(dog), 'Dog');

	// By keyboard: the button opens the choice and puts the focus in it; Esc closes only that.
	await button(dog, 'Not a dog').focus();
	await page.keyboard.press('Enter');
	const choice = dog.getByLabel('Not a dog. What was it?');
	await choice.waitFor();
	assert.equal(await choice.evaluate(el => el === document.activeElement), true, 'the focus is in the choice');
	await holds(dog.locator('form'), [choice, button(dog, 'Save'), button(dog, 'Cancel')], 'the choice');
	const options = await choice.locator('option').allInnerTexts();
	assert.equal(options[0], 'I do not know');
	assert.equal(options.at(-1), 'Not an animal');
	assert.ok(options.includes('Raccoon') && !options.includes('Dog'), 'the worker\'s animals, without the one it is not');
	await page.keyboard.press('Escape');
	await choice.waitFor({state: 'detached'});
	await event.waitFor();
	assert.deepEqual(state.writes, [], 'nothing is sent before Save');
	assert.equal(await button(dog, 'Not a dog').evaluate(el => el === document.activeElement), true, 'the focus is back on the button that opened it');
	// The same from its buttons: the open choice has the keys, as a menu has (lib/ui/keys.js),
	// so Esc closes the choice and not the event, and w is not "Wrong".
	await page.keyboard.press('Enter');
	await choice.waitFor();
	await button(dog, 'Cancel').focus();
	await page.keyboard.press('w');
	await page.keyboard.press('Escape');
	await choice.waitFor({state: 'detached'});
	await event.waitFor();
	assert.equal(new URL(page.url()).searchParams.get('event'), ids.YARD_NEXT, 'the event stays open');
	assert.deepEqual(state.writes, [], 'and no answer was sent');

	// r is a letter in the choice, not "Right".
	await button(dog, 'Not a dog').click();
	await choice.press('r');
	assert.equal(await choice.inputValue(), 'raccoon');
	await page.keyboard.press('Tab');
	assert.equal(await button(dog, 'Save').evaluate(el => el === document.activeElement), true);
	await page.keyboard.press('Enter');
	await toast(page, 'Noted: this is a raccoon, not a dog. The event is being judged again.').waitFor();
	assert.deepEqual(state.writes.map(write => [write.method, write.path, write.body]), [['PUT', path, {wrong: true, species: 'raccoon'}]]);
	assert.equal(await heading(dog), 'Raccoon Corrected by you');
	await dog.getByText('A raccoon, named by you.').waitFor();
	const said = dog.locator('[data-corrected="species"]');
	assert.equal(await said.locator('p').innerText(), 'You said this is a raccoon, not a dog. The analysis said dog.');
	assert.equal(await button(dog, 'Not a raccoon').count(), 0, 'one correction at a time');
	assert.doesNotMatch(await said.innerText(), /\d\.\d|Clear|Fluent/);

	await button(said, 'Remove my correction').click();
	await toast(page, 'Your correction was removed. The event is being judged again.').waitFor();
	assert.deepEqual(state.writes.at(-1).method, 'DELETE');
	assert.equal(await heading(dog), 'Dog');
	await dog.getByText(/Almost certainly a dog/).waitFor();

	// Only "not a dog": the species is not settled.
	await button(dog, 'Not a dog').click();
	await button(dog, 'Save').click();
	await toast(page, 'Noted: this is not a dog. The event is being judged again.').waitFor();
	assert.deepEqual(state.writes.at(-1).body, {wrong: true});
	assert.equal(await heading(dog), 'Animal Corrected by you');
	assert.equal(await said.locator('p').innerText(), 'You said this is not a dog. The analysis said dog.');
	await dog.getByText('The species is not settled.').waitFor();
	await button(said, 'Remove my correction').click();
	await button(dog, 'Not a dog').waitFor();

	// Not an animal at all: the card says so and keeps the way back.
	await button(dog, 'Not a dog').click();
	await choice.selectOption('none');
	await button(dog, 'Save').click();
	await toast(page, 'Noted: this is not an animal. The event is being judged again.').waitFor();
	assert.deepEqual(state.writes.at(-1).body, {wrong: true, species: 'none'});
	assert.equal(await heading(dog), 'Not an animal Corrected by you');
	assert.equal(await said.locator('p').innerText(), 'You said this is not an animal. The analysis said dog.');
	assert.equal(find(state, ids.YARD_NEXT).analysis.subjects[1].label, 'object');
	await button(said, 'Remove my correction').click();
	await button(dog, 'Not a dog').waitFor();
	assert.equal(await heading(dog), 'Dog');
	assert.equal(find(state, ids.YARD_NEXT).analysis.subjects[1].label, 'animal');

	// Cancel sends nothing.
	const sent = state.writes.length;
	await button(dog, 'Not a dog').click();
	await button(dog, 'Cancel').click();
	await button(dog, 'Not a dog').waitFor();
	assert.equal(state.writes.length, sent);
});

test('an animal with no species named is said by picking one, and the detector\'s guess can be called wrong', async t => {
	const {page, state, event} = await open(t, ids.TALL, {prepare: state => {
		find(state, ids.TALL).analysis.subjects[1].species = {name: null, sure: 'low', source: 'model', votes: {}, samples: 2};
	}});
	const animal = card(event, 's2');
	await animal.getByText('The species is not settled.').waitFor();
	await button(animal, 'Say what it is').click();
	const choice = animal.getByLabel('What is it?');
	assert.equal(await button(animal, 'Save').isDisabled(), true, 'there is nothing to call wrong, so one must be picked');
	await choice.selectOption('fox');
	await button(animal, 'Save').click();
	await toast(page, 'Noted: this is a fox. The event is being judged again.').waitFor();
	assert.deepEqual(state.writes.at(-1).body, {species: 'fox'});
	assert.equal(await animal.locator('[data-corrected="species"] p').innerText(), 'You said this is a fox. The analysis had not settled the species.');

	// The detector's guess, where the species was not settled, is what "Not a ..." is about.
	await page.goto(`${origin}/cameras?event=${ids.WRONG}`);
	const cat = card(view(page, ids.WRONG), 's1');
	await button(cat, 'Not a cat').click();
	await button(cat, 'Save').click();
	await toast(page, 'Noted: this is not a cat.').waitFor();
	assert.equal(await cat.locator('[data-corrected="species"] p').innerText(), 'You said this is not a cat. The analysis said cat.');
});

test('a correction the worker refuses is said in its words and the card stays as it was', async t => {
	const {page, state, event} = await open(t, ids.YARD_NEXT);
	const person = card(event, 's1'), dog = card(event, 's2');
	const who = `events/${ids.YARD_NEXT}/subjects/s1/identity`, kind = `events/${ids.YARD_NEXT}/subjects/s2/species`;

	state.refuse[`POST ${who}`] = BUSY;
	await button(person, 'Not Resident A').click();
	await toast(page, `Not corrected: ${BUSY.detail}`).waitFor();
	assert.equal(await heading(person), 'Probably Resident A Carried over');
	assert.equal(await person.locator('[data-corrected]').count(), 0);
	await button(person, 'Not Resident A').waitFor();
	delete state.refuse[`POST ${who}`];

	// The choice stays open with what was picked, to try again.
	state.refuse[`PUT ${kind}`] = {status: 422, detail: 'species must be one of the listed animals, or "none" for not an animal'};
	await button(dog, 'Not a dog').click();
	const choice = dog.getByLabel('Not a dog. What was it?');
	await choice.selectOption('coyote');
	await button(dog, 'Save').click();
	await toast(page, 'Not corrected: species must be one of the listed animals, or "none" for not an animal').waitFor();
	assert.equal(await choice.inputValue(), 'coyote');
	assert.equal(await heading(dog), 'Dog');
	delete state.refuse[`PUT ${kind}`];
	await button(dog, 'Save').click();
	await dog.locator('[data-corrected="species"]').waitFor();

	// A removal that is refused leaves the correction.
	state.refuse[`DELETE ${kind}`] = BUSY;
	await button(dog, 'Remove my correction').click();
	await toast(page, `Not removed: ${BUSY.detail}`).waitFor();
	assert.equal(await heading(dog), 'Coyote Corrected by you');
	delete state.refuse[`DELETE ${kind}`];

	// With the level said by the owner, a correction does not start another verdict.
	await button(event, 'Wrong').click();
	await button(event.getByRole('group', {name: 'It should have been'}), 'Notable').click();
	await event.locator('[data-owner-level="notable"]').waitFor();
	await button(person, 'Yes, Resident A').click();
	await toast(page, 'Noted: this is Resident A.').waitFor();
	assert.equal(await page.locator('.toast').getByText('Noted: this is Resident A. The event is being judged again.').count(), 0);
	await event.locator('[data-owner-level="notable"]').waitFor();
});

test('a correction that fits no subject after another analysis is kept on the event, where it can be removed', async t => {
	const {page, state, event} = await open(t, ids.YARD_NEXT, {prepare: state => {
		find(state, ids.YARD_NEXT).corrections = [
			{what: 'identity', subject: 's7', said: 'not', name: 'Resident A', source: 'carried', at: at(ids.YARD_NEXT, 900000), unattached: true},
			{what: 'species', subject: 's8', species: 'raccoon', not: 'cat', at: at(ids.YARD_NEXT, 960000), unattached: true}
		];
	}});
	const adrift = event.getByRole('list', {name: 'Corrections without a subject'}).getByRole('listitem');
	assert.deepEqual(await adrift.locator('b').allInnerTexts(), ['You said this is not Resident A.', 'You said this is a raccoon, not a cat.']);
	await adrift.first().getByText(/The event was analysed again and this no longer fits one subject, so it is kept here and changes nothing\./).waitFor();
	// The subjects say what the analysis found.
	assert.equal(await heading(card(event, 's1')), 'Probably Resident A Carried over');
	assert.equal(await event.locator('[data-corrected]').count(), 0);

	await button(adrift.first(), 'Remove my correction').click();
	await toast(page, 'Your correction was removed. The event is being judged again.').waitFor();
	assert.deepEqual(state.writes.map(write => [write.method, write.path]), [['DELETE', `events/${ids.YARD_NEXT}/subjects/s7/identity`]]);
	assert.deepEqual(await adrift.locator('b').allInnerTexts(), ['You said this is a raccoon, not a cat.']);
	await button(adrift.first(), 'Remove my correction').click();
	await event.getByRole('list', {name: 'Corrections without a subject'}).waitFor({state: 'detached'});
});

test('on a phone every correction fits the screen and is a 44 px target', async t => {
	const {page, state, event} = await open(t, ids.YARD_NEXT, {width: 390, height: 844, options: {hasTouch: true}});
	const fits = async (what) => assert.equal(await page.evaluate(() => { const main = document.querySelector('main'); return main.scrollWidth > main.clientWidth; }), false, `nothing is wider than the phone: ${what}`);
	const tall = async (locator, name) => {
		await locator.scrollIntoViewIfNeeded();
		const box = await locator.boundingBox();
		assert.ok(box && box.height >= 44 && box.x >= 0 && box.x + box.width <= 390, `${name} is a 44 px target on the screen (${JSON.stringify(box)})`);
	};
	const person = card(event, 's1'), dog = card(event, 's2');
	await fits('the event');
	for (const name of ['Yes, Resident A', 'Not Resident A']) await tall(button(person, name), name);
	await tall(button(dog, 'Not a dog'), 'Not a dog');

	// What it should have been.
	await button(event, 'Wrong').tap();
	const group = event.getByRole('group', {name: 'It should have been'});
	for (const name of ['Notable', 'Concern']) await tall(button(group, name), name);
	await button(group, 'Concern').tap();
	await event.locator('[data-owner-level="concern"]').waitFor();
	await tall(button(event, 'Remove my correction'), 'Remove my correction');
	await fits('the level said');
	const yours = await event.locator('[data-owner-level]').boundingBox();
	assert.ok(yours.x >= 0 && yours.x + yours.width <= 390, 'the owner\'s level is on the screen');

	// Who it is.
	await button(person, 'Not Resident A').tap();
	await person.locator('[data-corrected="identity"]').waitFor();
	await tall(button(person, 'Remove my correction'), 'Remove my correction on the person');
	await fits('the person corrected');

	// What it is.
	await button(dog, 'Not a dog').tap();
	const choice = dog.getByLabel('Not a dog. What was it?');
	await tall(choice, 'the choice');
	for (const name of ['Save', 'Cancel']) await tall(button(dog, name), name);
	await fits('the choice open');
	await holds(dog.locator('form'), [choice, button(dog, 'Save'), button(dog, 'Cancel')], 'the choice on a phone');
	await choice.selectOption('opossum');
	await button(dog, 'Save').tap();
	await dog.locator('[data-corrected="species"]').waitFor();
	await tall(button(dog, 'Remove my correction'), 'Remove my correction on the animal');
	await fits('the animal corrected');
	assert.deepEqual(state.writes.map(write => [write.method, write.path.split('/').slice(2).join('/'), write.body]), [
		['PUT', 'feedback', {right: false, note: ''}],
		['PUT', 'feedback', {right: false, note: '', should: 'concern'}],
		['POST', 'subjects/s1/identity', {name: null}],
		['PUT', 'subjects/s2/species', {wrong: true, species: 'opossum'}]
	]);
});
