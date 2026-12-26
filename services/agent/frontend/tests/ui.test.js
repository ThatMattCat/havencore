// The shared parts of src/lib/ui, on their reference page. Invented data
// only. Rebuild before running: the page is loaded from build/.
import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { dashboard, origin } from './cameras-harness.js';

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

const button = (page, name) => page.getByRole('button', {name, exact: true});
const look = (locator, ...props) => locator.evaluate((el, props) => {
	const style = getComputedStyle(el);
	return Object.fromEntries(props.map(prop => [prop, style[prop]]));
}, props);
const rows = page => page.locator('.list .row');
const toast = (page, text) => page.locator('.toast').filter({hasText: text});

async function open(t, width, options) {
	const {page} = await dashboard(browser, t, width, options);
	await page.goto(origin + '/system/ui');
	await page.getByRole('heading', {name: 'Shared parts'}).waitFor();
	return page;
}

test('buttons, badges and chips follow the one shared definition', async t => {
	const page = await open(t);
	assert.deepEqual(await look(button(page, 'Cancel'), 'height', 'borderTopLeftRadius', 'backgroundColor', 'fontSize'),
		{height: '36px', borderTopLeftRadius: '10px', backgroundColor: 'rgb(32, 36, 53)', fontSize: '13px'});
	assert.deepEqual(await look(button(page, 'Small'), 'height', 'borderTopLeftRadius'), {height: '30px', borderTopLeftRadius: '9px'});
	assert.equal((await look(button(page, 'Save notes'), 'backgroundColor')).backgroundColor, 'rgb(105, 85, 217)');
	assert.equal((await look(button(page, 'Delete 12 events'), 'backgroundColor')).backgroundColor, 'rgb(185, 55, 79)');
	assert.equal((await look(button(page, 'Remove'), 'color')).color, 'rgb(255, 168, 175)');
	assert.equal((await look(button(page, 'Clear filters'), 'borderTopColor')).borderTopColor, 'rgba(0, 0, 0, 0)');
	await button(page, 'Follow').click();
	await page.locator('h1').hover();
	assert.deepEqual(await look(button(page, 'Following'), 'backgroundColor', 'borderTopColor'),
		{backgroundColor: 'rgb(41, 37, 64)', borderTopColor: 'rgb(102, 83, 153)'});
	// Keyboard focus always shows the global ring.
	await page.keyboard.press('Tab');
	const ring = await page.evaluate(() => { const s = getComputedStyle(document.activeElement); return s.outlineStyle + ' ' + s.outlineWidth; });
	assert.equal(ring, 'solid 2px');
	// Concern is the only solid badge, and every level is a word.
	const badges = page.locator('.verdict');
	assert.deepEqual(await badges.evaluateAll(list => list.slice(0, 4).map(el => el.textContent)), ['Concern', 'Notable', 'No concern', 'No verdict']);
	assert.equal((await look(badges.first(), 'backgroundColor')).backgroundColor, 'rgb(255, 147, 157)');
	assert.deepEqual(await look(badges.nth(1), 'height', 'borderTopLeftRadius'), {height: '22px', borderTopLeftRadius: '8px'});
	assert.deepEqual(await page.locator('.who').evaluateAll(list => list.map(el => el.dataset.who + ':' + el.textContent.trim())), [
		'recognised:Resident A', 'carried:Resident A, carried over', 'unknown:Unknown', 'noface:No usable face', 'unchecked:Not checked', 'recognised:Recognised']);
	assert.equal(await page.locator('.who svg').count(), 6, 'every identity chip has an icon');
});

test('filter chips count, combine, open a menu by keyboard and clear', async t => {
	const page = await open(t);
	const chip = name => page.locator('.chip').filter({hasText: new RegExp('^\\s*' + name)});
	assert.equal(await rows(page).count(), 8);
	assert.equal(await chip('No concern').locator('.n').textContent(), '5');
	await chip('Notable').click();
	await chip('Concern').click();
	assert.equal(await chip('Notable').getAttribute('aria-pressed'), 'true');
	assert.equal(await rows(page).count(), 2);
	// The other group's counts follow; an option with nothing is dimmed, not removed.
	assert.equal(await chip('Vehicle').locator('.n').textContent(), '1');
	assert.equal(await chip('Person').getAttribute('data-zero'), '');
	assert.equal(await chip('No concern').locator('.n').textContent(), '5', 'a group does not narrow its own counts');
	// The menu chip by keyboard.
	const camera = page.getByRole('button', {name: /^Camera/});
	await camera.focus();
	await page.keyboard.press('Enter');
	const menu = page.getByRole('menu', {name: 'Camera'});
	await menu.waitFor();
	assert.equal(await camera.getAttribute('aria-expanded'), 'true');
	await page.waitForFunction(() => document.activeElement?.getAttribute('role') === 'menuitemcheckbox');
	await page.keyboard.press('ArrowDown');
	assert.equal(await page.evaluate(() => document.activeElement.textContent.trim()), 'Back yard0');
	assert.equal(await page.getByRole('menuitemcheckbox', {name: /Back yard/}).getAttribute('data-zero'), '');
	await page.keyboard.press('ArrowDown');
	assert.equal(await page.evaluate(() => document.activeElement.textContent.trim()), 'Front porch2', 'the arrow keys wrap');
	await page.keyboard.press('Space');
	assert.equal(await page.getByRole('menuitemcheckbox', {name: /Front porch/}).getAttribute('aria-checked'), 'true');
	await page.keyboard.press('Escape');
	await menu.waitFor({state: 'detached'});
	assert.ok(await camera.evaluate(el => el === document.activeElement), 'focus returns to the chip');
	assert.match(await camera.textContent(), /Camera\s*Front porch/);
	assert.equal(await camera.getAttribute('aria-pressed'), 'true');
	assert.equal(await rows(page).count(), 2);
	await button(page, 'Clear filters').last().click();
	assert.equal(await rows(page).count(), 8);
	// One lead chip holds the page's saved combination.
	await chip('Worth a look').click();
	assert.equal(await rows(page).count(), 3);
});

test('selection: all loaded, a range, all that match, and the bulk bar', async t => {
	const page = await open(t);
	const all = page.getByLabel('Select all 8 loaded sample events');
	const bar = page.getByRole('region', {name: 'Actions for the selected sample events'});
	assert.equal(await bar.count(), 0);
	await page.getByLabel('Select Sample event 2').check();
	await bar.getByText('1 selected').waitFor();
	assert.ok(await all.evaluate(el => el.indeterminate), 'mixed while some are selected');
	await page.getByLabel('Select Sample event 5').click({modifiers: ['Shift']});
	await bar.getByRole('status').getByText('4 selected').waitFor();
	assert.equal(await rows(page).locator('xpath=self::*[@data-picked]').count(), 4);
	assert.deepEqual(await bar.getByRole('button').evaluateAll(list => list.map(el => el.textContent.trim() || el.getAttribute('aria-label'))),
		['Clear selection', 'Judge again', 'Right', 'Delete'], 'at most three actions, the destructive one last');
	await all.check();
	await page.getByText('All 8 loaded sample events are selected.').waitFor();
	await button(page, 'Select all 1,298 that match').click();
	await page.getByText(/The first 8 of 1,298 matching sample events are selected/).waitFor();
	// Esc with a filter menu open closes the menu, also while the focus is still on its chip,
	// and leaves the selection. The next Esc, from the chip, clears it.
	const camera = page.getByRole('button', {name: /^Camera/});
	const menu = page.getByRole('menu', {name: 'Camera'});
	await camera.click();
	await menu.waitFor();
	await camera.focus();
	await page.keyboard.press('Escape');
	await menu.waitFor({state: 'detached'});
	await page.getByText(/The first 8 of 1,298 matching sample events are selected/).waitFor();
	assert.ok(await camera.evaluate(el => el === document.activeElement), 'focus stays on the chip');
	await page.keyboard.press('Escape');
	await bar.waitFor({state: 'detached'});
	// Esc clears from a checkbox too, where the focus is after a click.
	await page.getByLabel('Select Sample event 2').check();
	await bar.getByText('1 selected').waitFor();
	assert.ok(await page.getByLabel('Select Sample event 2').evaluate(el => el === document.activeElement));
	await page.keyboard.press('Escape');
	await bar.waitFor({state: 'detached'});
	// Changing a filter clears the selection.
	await page.getByLabel('Select Sample event 3').check();
	await page.locator('.chip').filter({hasText: /^\s*Notable/}).click();
	await bar.waitFor({state: 'detached'});
});

test('a destructive action asks once, with Cancel focused, and its toast can undo', async t => {
	const page = await open(t);
	await page.getByLabel('Select Sample event 3').check();
	await page.getByLabel('Select Sample event 4').check();
	await button(page, 'Delete').click();
	const dialog = page.getByRole('dialog', {name: 'Delete 2 sample events?'});
	await dialog.waitFor();
	assert.equal(await page.evaluate(() => document.activeElement.textContent.trim()), 'Cancel');
	assert.deepEqual(await dialog.locator('.facts li').evaluateAll(list => list.map(el => [el.className, el.textContent.trim().replace(/\s+/g, ' ')])),
		[['', 'No concern1'], ['warn', 'Notable or concern1']]);
	assert.equal((await look(button(dialog, 'Delete 2 events'), 'backgroundColor')).backgroundColor, 'rgb(185, 55, 79)');
	assert.ok((await dialog.locator('section').boundingBox()).width <= 470);
	await page.keyboard.press('Escape');
	await dialog.waitFor({state: 'detached'});
	assert.equal(await rows(page).count(), 8, 'Esc cancels');
	assert.ok(await button(page, 'Delete').evaluate(el => el === document.activeElement), 'focus returns to the opener');
	await button(page, 'Delete').click();
	await button(dialog, 'Delete 2 events').click();
	assert.equal(await rows(page).count(), 6);
	await toast(page, '2 sample events removed').waitFor();
	await button(toast(page, '2 sample events removed'), 'Undo').click();
	assert.equal(await rows(page).count(), 8);
	// Ctrl Z answers the newest Undo.
	await page.getByLabel('Select Sample event 1').check();
	await button(page, 'Delete').click();
	await button(page.getByRole('dialog'), 'Delete 1 event').click();
	assert.equal(await rows(page).count(), 7);
	await page.locator('h1').click();
	await page.keyboard.press('Control+z');
	assert.equal(await rows(page).count(), 8);
	assert.equal(await page.locator('.toast').count(), 0);
});

test('toasts: a result leaves, a hovered one waits, a failure stays, progress ends in a result', async t => {
	const {page} = await dashboard(browser, t);
	await page.clock.install();
	await page.goto(origin + '/system/ui');
	await button(page, 'Show a result').click();
	const saved = toast(page, 'Notes saved.');
	await saved.waitFor();
	assert.equal(await saved.getAttribute('role'), 'status');
	await page.clock.runFor(6500);
	assert.equal(await saved.count(), 1);
	await saved.hover();
	await page.clock.runFor(20000);
	assert.equal(await saved.count(), 1, 'the clock stops while it is hovered');
	await page.locator('h1').hover();
	await page.clock.runFor(7100);
	assert.equal(await saved.count(), 0);

	const scroll = () => page.evaluate(() => document.querySelector('main').scrollHeight);
	const before = await scroll();
	await button(page, 'Show a failure').click();
	const failed = toast(page, 'Not deleted: the share is unavailable.');
	await page.clock.runFor(60000);
	assert.equal(await failed.count(), 1, 'a failure stays until dismissed');
	// A toast that stays must not keep a control covered: the page gains its height at the end,
	// so the last thing on the page can be scrolled clear of it. A result that leaves adds nothing.
	const stack = await page.locator('.ui.toasts').evaluate(el => el.getBoundingClientRect().height);
	assert.equal(await scroll(), before + Math.round(stack) + 12);
	const clear = await page.evaluate(() => {
		const main = document.querySelector('main');
		main.scrollTop = main.scrollHeight;
		const last = [...main.querySelectorAll('button, a, input')].filter(el => el.getBoundingClientRect().height).at(-1);
		return last.getBoundingClientRect().bottom <= document.querySelector('.ui.toasts').getBoundingClientRect().top;
	});
	assert.ok(clear, 'the last control is above the toast when the page is scrolled to its end');
	await button(failed, 'Dismiss').click();
	assert.equal(await scroll(), before, 'and the room goes with the toast');
	await button(page, 'Show a failure').click();
	await button(page, 'Show progress').click();
	const meter = page.getByRole('progressbar');
	await meter.waitFor();
	await page.clock.runFor(600);
	assert.equal(await meter.getAttribute('aria-valuenow'), '16');
	await button(toast(page, /Judging 16 of 40/), 'Stop').waitFor();
	await page.clock.runFor(1000);
	await toast(page, '40 sample events judged again. 2 skipped: the share is unavailable.').waitFor();
	// At most three: the oldest leaves first.
	await button(page, 'Show a result').click();
	await button(page, 'Show a result').click();
	assert.equal(await page.locator('.toast').count(), 3);
	assert.equal(await failed.count(), 0);
	await button(page.locator('.toast').first(), 'Dismiss').click();
	assert.equal(await page.locator('.toast').count(), 2);
});

test('on a phone the targets are 44 px, the menu is a sheet and the bulk bar floats', async t => {
	const page = await open(t, 390, {hasTouch: true});
	for (const name of ['Cancel', 'Small', 'Sample icon button']) {
		const box = await button(page, name).boundingBox();
		assert.ok(box.height >= 44 && box.width >= 44, name + ' ' + JSON.stringify(box));
	}
	assert.equal((await look(page.locator('.chip').first(), 'height')).height, '44px');
	const pick = await page.locator('.list .row .pick').first().boundingBox();
	assert.ok(pick.width >= 44 && pick.height >= 44);
	await page.locator('.list .row .pick').first().click();
	const bar = page.getByRole('region', {name: 'Actions for the selected sample events'});
	await page.waitForTimeout(100);
	const placed = await bar.evaluate(el => ({position: getComputedStyle(el).position, bottom: innerHeight - el.getBoundingClientRect().bottom, fits: el.scrollWidth <= el.clientWidth + 1}));
	assert.deepEqual(placed, {position: 'fixed', bottom: 10, fits: true});
	// Secondary actions show icons only, and keep their names.
	assert.ok((await button(bar, 'Judge again').boundingBox()).width <= 60);
	await page.getByRole('button', {name: /^Camera/}).click();
	await page.waitForTimeout(100);
	const sheet = await page.getByRole('menu', {name: 'Camera'}).evaluate(el => ({position: getComputedStyle(el).position, bottom: innerHeight - el.getBoundingClientRect().bottom}));
	assert.deepEqual(sheet, {position: 'fixed', bottom: 8});
	assert.equal((await page.getByRole('menuitemcheckbox').first().boundingBox()).height, 48);
	await page.keyboard.press('Escape');
	await button(bar, 'Delete').click();
	const dialog = page.getByRole('dialog');
	assert.ok(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth + 1));
	const [cancel, confirm] = await Promise.all(['Cancel', 'Delete 1 event'].map(name => button(dialog, name).boundingBox()));
	assert.ok(cancel.height >= 44 && confirm.height >= 44 && cancel.width > 100, 'full-width dialog buttons');
	assert.ok(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth + 1));
});

test('settings rows and meters: a symbol, a title, the state at the end, and a bar as full as its value', async t => {
	const page = await open(t);
	const rows = page.getByRole('list', {name: 'Sample rows'}).getByRole('listitem');
	assert.equal(await rows.count(), 3);
	const [row, tile, end] = [await rows.first().boundingBox(), await rows.first().locator('.sym').boundingBox(), await rows.first().locator('.end').boundingBox()];
	assert.deepEqual([tile.width, tile.height], [38, 38]);
	assert.ok(end.x + end.width > row.x + row.width - 2, 'the state and the actions are at the end of the row');
	assert.equal((await look(rows.nth(1), 'borderTopStyle')).borderTopStyle, 'solid', 'a line between rows');
	const share = page.getByRole('meter', {name: 'Sample share used'});
	assert.deepEqual([await share.getAttribute('aria-valuenow'), await share.getAttribute('aria-valuemax'), await share.getAttribute('aria-valuetext')], ['61', '1800', '61 GB of 1,800 GB']);
	const part = meter => meter.evaluate(el => el.firstElementChild.getBoundingClientRect().width / el.getBoundingClientRect().width);
	assert.ok(Math.abs(await part(share) - 61 / 1800) < 0.01);
	const buffer = page.getByRole('meter', {name: 'Sample buffer used'});
	assert.ok(Math.abs(await part(buffer) - 46 / 50) < 0.01);
	// Nearly full is amber, not only longer.
	assert.notEqual((await look(buffer.locator('i'), 'backgroundColor')).backgroundColor, (await look(share.locator('i'), 'backgroundColor')).backgroundColor);
	// On a phone the row wraps and the actions are 44 px.
	const phone = await open(t, 390);
	const narrow = phone.getByRole('list', {name: 'Sample rows'}).getByRole('listitem').first();
	assert.ok((await narrow.getByRole('button', {name: 'Stop watching'}).boundingBox()).height >= 44);
	assert.equal(await phone.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
});
