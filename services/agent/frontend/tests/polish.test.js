// The checks of step 14, kept: every Cameras and People page on the invented
// services, wide and on a phone, and on a tablet for what a finger needs.
//
// - axe-core finds nothing serious or critical (contrast, names, roles).
// - Nothing scrolls sideways.
// - Every text size is a step of the type scale.
// - No stream is called by its old name ("Clear", "Fluent").
// - On a touch screen every control is 44 px, at 768 px as at 390, in the
//   open event as on the list.
// - The same of each page while its service has not answered yet.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { chromium } from 'playwright';
import { cameraService, dashboard, ids, notifyDefaults, origin } from './cameras-harness.js';
import { accepted } from './corrections-harness.js';
import { sound as heardState } from './fixtures-cameras.js';
import { faceService, profile } from './people-harness.js';

const axe = readFileSync(createRequire(import.meta.url).resolve('axe-core/axe.min.js'), 'utf8');
// The proposal's scale; 22 is the page title under 640 px, 16 an empty state's heading and a phone's fields.
const SCALE = [27, 22, 20, 17, 16, 15, 14, 13, 12.5, 12, 11, 10.5];

let browser;
before(async () => { browser = await chromium.launch(); });
after(() => browser?.close());

const faces = () => ({
	people: [profile(0, 'Resident A', 'resident', 6), profile(1, 'Resident B', 'guest', 0), profile(2, 'Guest C', 'unknown', 1)]
});
const rows = page => page.locator('[data-stop]').first().waitFor();
// The open event with its cards.
async function opened(page) {
	const event = page.locator('[data-open-event]');
	await event.waitFor();
	await event.locator('.subject, article').first().waitFor();
	return event;
}
const cards = page => page.locator('.selectlist article').first().waitFor();
// On a touch screen the boxes come with Select.
const select = async (page, touch) => { if (touch) await page.getByRole('button', {name: 'Select', exact: true}).click(); };

/** Each page, and each state of it that shows other parts: [name, path, how to get there]. */
// A household that has turned notifications on. Invented, like everything here.
function notifying() {
	const row = (send, reason, extra = {}) => ({send, reason, note: null, devices: send ? ['Pixel'] : [], text: send ? 'A person stood at the door.' : null, previous_level: null, more: 0, delivery: null, ...extra});
	const entry = (id, event, level, phone, speaker, extra = {}) => ({id, event, visit: event, camera: event?.slice(16) ?? null, level, mode: 'live', at: '2027-01-12T11:25:00+00:00', gone: false, channels: {phone, speaker}, ...extra});
	const settings = notifyDefaults();
	Object.assign(settings, {enabled: true, revision: 4, cameras: {yard: false}});
	Object.assign(settings.phone, {levels: ['concern', 'notable']});
	Object.assign(settings.speaker, {enabled: true, targets: ['Kitchen', 'Old speaker'], volume: 40});
	return {notify: {
		settings,
		phones: [{label: 'Pixel', cameras: ['porch', 'yard'], push: true}, {label: 'Old phone', cameras: ['porch'], push: false}],
		hintsReady: false, worker: 'unreachable',
		decisions: [
			entry('e1', ids.CONCERN, 'concern', row(true, 'escalation', {previous_level: 'notable', more: 3}), row(true, 'first', {devices: ['Kitchen'], text: 'A concern at the Back yard camera: a person.', delivery: [{target: 'Kitchen', played: false, via: null, error: 'display is busy'}]})),
			entry('e2', ids.NIGHT, 'notable', row(false, 'quiet_hours'), row(false, 'below_level')),
			entry('e3', ids.NO_VERDICT, null, row(false, 'no_verdict'), row(false, 'no_verdict')),
			entry('e4', ids.YARD_FIRST, 'concern', row(false, 'visit_told'), row(false, 'rate_limit'), {gone: true}),
			entry('e5', null, null, row(true, 'test', {text: 'This is a test notification from HavenCore. No camera event happened.'}), undefined, {mode: 'test'})
		],
		days: [
			{day: '2027-01-12', channel: 'phone', send: true, reason: 'first', n: 2, visits: 2},
			{day: '2027-01-12', channel: 'phone', send: false, reason: 'quiet_hours', n: 3, visits: 3},
			{day: '2027-01-12', channel: 'phone', send: false, reason: 'visit_told', n: 1, visits: 1},
			{day: '2027-01-12', channel: 'phone', send: false, reason: 'below_level', n: 38, visits: 38},
			{day: '2027-01-12', channel: 'speaker', send: true, reason: 'first', n: 1, visits: 1},
			{day: '2027-01-11', channel: 'phone', send: false, reason: 'missed', n: 2, visits: 2}
		],
		marks: {[ids.CONCERN]: {phone: {...row(true, 'first'), mode: 'live', level: 'concern', at: '2027-01-12T11:25:00+00:00'}, speaker: {...row(false, 'quiet_hours'), mode: 'live', level: 'concern', at: '2027-01-12T11:25:00+00:00'}}},
		replay: {
			ran_at: '2027-01-12T14:10:00+00:00', days: 7, events: 41, visits: 37, levels: {none: 36, notable: 3, concern: 2}, settings_revision: 4,
			channels: {phone: {would_send: 4, visits_told: 3, not_sent: {below_level: 34, visit_told: 1, quiet_hours: 2}, recipients: ['Pixel']},
				speaker: {would_send: 1, visits_told: 1, not_sent: {below_level: 39, quiet_hours: 1}, recipients: ['Kitchen']}},
			per_day: []
		}
	}};
}

const pages = [
	['Events', '/cameras', rows],
	['Events with a selection', '/cameras', async (page, touch) => {
		await rows(page);
		await select(page, touch);
		await page.locator('li.row .pick input').first().check();
		await page.locator('.bulkbar').waitFor();
	}],
	['Events with a filter menu open', '/cameras', async page => {
		await rows(page);
		await page.locator('.chip.menu').first().click();
		await page.getByRole('menu').waitFor();
	}],
	['an open event', `/cameras?event=${ids.NIGHT}`, opened],
	['an open event, answered "Wrong", with "Why?" open', `/cameras?event=${ids.NIGHT}`, async page => {
		const event = await opened(page);
		await event.getByRole('button', {name: 'Wrong', exact: true}).click();
		await event.getByRole('group', {name: 'It should have been'}).waitFor();
		await event.getByRole('button', {name: 'Why?'}).click();
		await event.locator('#verdict-why').waitFor();
	}],
	['an open event with the owner\'s level and its actions open', `/cameras?event=${ids.NIGHT}`, async page => {
		const event = await opened(page);
		await event.getByRole('button', {name: 'Wrong', exact: true}).click();
		await event.getByRole('group', {name: 'It should have been'}).getByRole('button').first().click();
		await event.locator('[data-owner-level]').waitFor();
		await event.getByRole('button', {name: 'More actions'}).click();
		await page.getByRole('menu').waitFor();
	}],
	['an open event with a name to confirm and the species choice open', `/cameras?event=${ids.YARD_NEXT}`, async page => {
		const event = await opened(page);
		await event.getByRole('button', {name: /^Yes, /}).first().waitFor();
		await event.getByRole('button', {name: /^Not an? (?!this)/}).last().click();
		await event.locator('form.species select').waitFor();
		await event.locator('details.more-info > summary, details > summary').last().click();
	}],
	['Live', '/cameras/live', page => page.getByRole('img').first().waitFor()],
	['Zones with a shape chosen', '/cameras/zones', async page => {
		await page.locator('.stage img').waitFor();
		await page.locator('.shape .swatch').first().click();
	}],
	['Zones with a line chosen and every kind explained', '/cameras/zones', async page => {
		await page.locator('.stage img').waitFor();
		await page.locator('.shape.line select').selectOption('doorway');
		await page.locator('.shape.line .swatch').click();
		await page.locator('.means').getByText(/is a “Doorway” line/).waitFor();
		await page.getByText('What each kind means').click();
		await page.locator('.kinds dd[data-kind="passage"] q').first().waitFor();
	}],
	['Zones from an event', `/cameras/zones?cam=porch&from=${ids.NIGHT}`, async page => {
		await page.locator('.stage img').waitFor();
		await page.locator('.banner').waitFor();
	}],
	['Zones with none drawn', '/cameras/zones?cam=yard', page => page.locator('.empty').waitFor()],
	['Settings', '/cameras/settings', async page => {
		await page.getByRole('button', {name: 'Save notes'}).waitFor();
		await page.getByRole('heading', {name: 'Storage'}).waitFor();
		await page.getByRole('button', {name: 'Save settings'}).waitFor();
	}],
	// Notifications turned on, with a speaker chosen, phones, decisions of every kind and a replay.
	['Settings with notifications on', '/cameras/settings#notifications', async page => {
		const panel = page.getByRole('region', {name: 'Notifications', exact: true});
		await panel.getByText('On: events are sent as set below.', {exact: true}).waitFor();
		await panel.getByRole('list', {name: 'Recent decisions'}).getByRole('listitem').nth(3).waitFor();
		await panel.getByRole('list', {name: 'What the last replay found'}).waitFor();
		await panel.getByRole('table').waitFor();
	}, notifying],
	['An event with its notification mark', `/cameras?event=${ids.CONCERN}`, async page => {
		await page.locator('.told').getByText('Notified: phone').waitFor();
		await page.locator('[data-player] video').waitFor();
	}, notifying],
	['Audio Test', '/cameras/audio-test', async page => {
		await page.locator('[data-capture]').nth(5).waitFor();
		await page.getByRole('table', {name: 'Tally'}).waitFor();
	}],
	// A camera paused with a problem, one without a sound track, the model missing, a filter that matches nothing.
	['Audio Test with its problems and a filter that matches nothing', '/cameras/audio-test?class=scream', async page => {
		await page.getByRole('heading', {name: 'No capture matches these filters'}).waitFor();
		await page.getByText('No sound track', {exact: true}).waitFor();
	}, () => ({sound: {...structuredClone(heardState), model: {loaded: false, path: '/models/yamnet.onnx', error: 'FileNotFoundError: /models/yamnet.onnx'}, cameras: [
		{...heardState.cameras[0], state: 'paused', paused_until: '2027-01-12T06:45:00.000-08:00', errors: 2, last_error: {at: '2027-01-12T06:14:02.000-08:00', error: 'capture: no key frame was held'}},
		{id: 'yard', name: 'Back yard', state: 'no_audio', audio: false}
	]}})],
	['Audio Test with the sound test off', '/cameras/audio-test', page => page.getByRole('heading', {name: 'The sound test is off'}).waitFor(),
		() => ({sound: {...structuredClone(heardState), enabled: false, cameras: heardState.cameras.map(({id, name}) => ({id, name, state: 'off', audio: null}))}, captures: []})],
	['Audio Test with nothing captured yet', '/cameras/audio-test', page => page.getByRole('heading', {name: 'Nothing captured yet'}).waitFor(), () => ({captures: []})],
	['Audio Test, the question before deleting every capture', '/cameras/audio-test', async page => {
		await page.locator('[data-capture]').first().waitFor();
		await page.getByRole('button', {name: 'Delete all', exact: true}).click();
		await page.getByRole('dialog').waitFor();
	}],
	['People', '/people', cards],
	['People with a selection', '/people', async (page, touch) => {
		await cards(page);
		await select(page, touch);
		await page.locator('.selectlist .list-head .pick input').check();
		await page.locator('.bulkbar').waitFor();
	}],
	['a profile', `/people/${faces().people[0].id}`, async page => {
		await page.locator('.selectlist').waitFor();
		await page.getByText(/^Missing views · /).waitFor();
	}],
	['a profile, the question before a delete', `/people/${faces().people[0].id}`, async (page, touch) => {
		await cards(page);
		await select(page, touch);
		await page.locator('.selectlist .list-head .pick input').check();
		await page.locator('.bulkbar').getByRole('button', {name: 'Delete'}).click();
		await page.getByRole('dialog').waitFor();
	}]
];

// Runs in the page. What is measured is the open dialog, or the page's <main>,
// the open event included.
const measure = ([scale, touch]) => {
	const visible = el => {
		const box = el.getBoundingClientRect(), style = getComputedStyle(el);
		return box.width > 0 && box.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
	};
	const name = el => {
		const words = node => (typeof node?.className === 'string' ? node.className.trim().split(/\s+/).filter(c => !/^svelte-|^s-/.test(c)).slice(0, 3) : []);
		return `${el.parentElement?.tagName.toLowerCase()}${words(el.parentElement).map(c => '.' + c).join('')} > ${el.tagName.toLowerCase()}${words(el).map(c => '.' + c).join('')}`;
	};
	const root = document.querySelector('dialog[open]') ?? document.querySelector('main');
	const out = {sizes: [], words: [], small: []};

	const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
	while (walker.nextNode()) {
		const text = walker.currentNode.nodeValue.trim(), el = walker.currentNode.parentElement;
		if (!text || !el || !visible(el)) continue;
		if (/\bFluent\b|\bClear (analysed|connected|file|stream|event|video|picture|recording)/.test(text)) out.words.push(text.slice(0, 60));
		// A monogram is as large as its circle.
		if (el.closest('.avatar')) continue;
		const size = Math.round(parseFloat(getComputedStyle(el).fontSize) * 100) / 100;
		if (!scale.includes(size)) out.sizes.push(`${size}px ${name(el)}`);
	}

	if (touch) {
		const controls = 'button, a[href], input, select, textarea, summary, [role=button], [role=menuitemcheckbox], [role=slider], [tabindex]:not([tabindex="-1"])';
		for (const el of root.querySelectorAll(controls)) {
			if (!visible(el) || el.disabled) continue;
			// A link in a sentence is as tall as its line. A tick of the day strip stands for an
			// event that is also a row of the list. A search field is its whole 44 px label.
			if ((el.matches('a') && getComputedStyle(el).display === 'inline') || el.matches('.lane a.tick') || el.matches('label.search input')) continue;
			// A checkbox or radio is as large as its label.
			let box = (el.matches('input[type=checkbox], input[type=radio]') && el.closest('label') || el).getBoundingClientRect();
			let {width, height} = box;
			// A control may reach past its own box with ::after (a name that is a link, a small button).
			const reach = getComputedStyle(el, '::after');
			if (reach.content !== 'none' && reach.position === 'absolute') {
				const past = side => Math.max(0, -(parseFloat(reach[side]) || 0));
				width += past('left') + past('right');
				height += past('top') + past('bottom');
			}
			if (width < 43.5 || height < 43.5) out.small.push(`${name(el)} ${Math.round(width)}x${Math.round(height)}`);
		}
	}
	return {sizes: [...new Set(out.sizes)], words: [...new Set(out.words)], small: [...new Set(out.small)]};
};

const frames = page => page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
const sheet = (_, width, touch) => dashboard(browser, {after() {}}, width, {hasTouch: touch, viewport: {width, height: width >= 1440 ? 1000 : 844}, timezoneId: 'UTC'});

// Every page is gone through before a finding fails the test, so one run says all there is to fix.
const findings = [];
async function noted(run) {
	try {
		await run();
	} catch (error) {
		if (error?.code !== 'ERR_ASSERTION') throw error;
		findings.push(`${error.message.split('\n')[0]} ${JSON.stringify(error.actual)}`);
	}
}
function report() {
	const found = findings.splice(0);
	assert.deepEqual(found, [], `${found.length} finding${found.length === 1 ? '' : 's'}`);
}

async function check(t, width, touch, each) {
	for (const [name, path, ready, change] of pages) {
		const {page} = await sheet(null, width, touch);
		try {
			// A worker that stores the owner's corrections, as the deployed one does.
			Object.assign((await cameraService(page, change?.())).health, accepted());
			await faceService(page, faces());
			await page.goto(origin + path);
			await ready(page, touch);
			await frames(page);
			await each(page, `${name} at ${width} px`);
		} finally {
			await page.close();
		}
	}
	report();
}

/** Each page as it is before the camera worker and the face service have answered anything. */
async function waiting(t, width, touch, each) {
	for (const path of [...new Set(pages.map(([, path]) => path))]) {
		const {page} = await sheet(null, width, touch);
		let release;
		const held = new Promise(done => { release = done; });
		try {
			await cameraService(page);
			await faceService(page, faces());
			await page.route(/\/api\/(camera-events|face)\//, async route => { await held; await route.fallback().catch(() => {}); });
			await page.goto(origin + path);
			await page.locator('main [aria-busy="true"]').first().waitFor({state: 'attached'});
			await frames(page);
			await each(page, `${path} while it loads, at ${width} px`);
		} finally {
			release();
			await page.close();
		}
	}
	report();
}

async function standards(page, where) {
	const over = await page.evaluate(() => Math.max(document.documentElement.scrollWidth - innerWidth, document.querySelector('main').scrollWidth - document.querySelector('main').clientWidth));
	await noted(() => assert.ok(over <= 0, `${where}: scrolls sideways by ${over} px`));
	await page.evaluate(axe);
	const found = await page.evaluate(() => window.axe.run(document, {resultTypes: ['violations']}));
	const serious = found.violations.filter(v => v.impact === 'serious' || v.impact === 'critical')
		.map(v => `${v.id}: ${v.nodes.length} × ${v.nodes[0].target.join(' ').replace(/\.svelte-\w+/g, '')}`);
	await noted(() => assert.deepEqual(serious, [], `${where}: axe`));
	const {sizes, words} = await page.evaluate(measure, [SCALE, false]);
	await noted(() => assert.deepEqual(sizes, [], `${where}: text sizes off the scale`));
	await noted(() => assert.deepEqual(words, [], `${where}: a stream by its old name`));
}

test('wide (1440 px): no serious accessibility finding, no sideways scroll, every size on the type scale, on every Cameras and People page', async t => {
	await check(t, 1440, false, standards);
});

test('on a phone (390 px, touch): the same, and every control is 44 px', async t => {
	await check(t, 390, true, async (page, where) => {
		await standards(page, where);
		const {small} = await page.evaluate(measure, [SCALE, true]);
		await noted(() => assert.deepEqual(small, [], `${where}: controls under 44 px`));
	});
});

test('while a page waits for its service, wide and on a phone: nothing serious, no sideways scroll, sizes on the scale', async t => {
	await waiting(t, 1440, false, standards);
	await waiting(t, 390, true, standards);
});

test('on a tablet (768 px, touch) every control is 44 px too, and nothing scrolls sideways', async t => {
	await check(t, 768, true, async (page, where) => {
		const over = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
		await noted(() => assert.ok(over <= 0, `${where}: scrolls sideways by ${over} px`));
		const {small} = await page.evaluate(measure, [SCALE, true]);
		await noted(() => assert.deepEqual(small, [], `${where}: controls under 44 px`));
	});
});
