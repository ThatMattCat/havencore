// Takes the pictures of the dashboard that the README shows, from the
// production build in `build/` and the invented household of world.js. Run
// it here after `npm run build`:
//
//     npm run shots               every picture, into docs/images
//     npm run shots -- cameras    only the pictures whose name has "cameras"
//     SHOTS_DIR=/tmp/x npm run shots    somewhere else, to look first
//
// The browser is answered from memory (tests/cameras-harness.js and
// tests/people-harness.js with the demo data) and never reaches a HavenCore
// instance, a camera or the network.
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { cameraService, origin, settled } from '../cameras-harness.js';
import { accepted } from '../corrections-harness.js';
import { faceService } from '../people-harness.js';
import { draw, sized } from './scenes.js';
import { fixtures, chat, stillFigures } from './pages.js';
import { faces, faceScene, people, photoScene } from './people.js';
import { smaller } from './png.js';
import { studio } from './studio.js';
import { CAMERAS, NOW, TIMEZONE, events, figuresAt, ids, lightOf, liveFigures, service, stillOf } from './world.js';

const here = dirname(fileURLToPath(import.meta.url));
const OUT = resolve(process.env.SHOTS_DIR ?? join(here, '../../../../../docs/images'));
const only = process.argv.slice(2);
const byId = new Map(events.map((event) => [event.id, event]));

let browser, make;

/** A clip, whole or the part a player asked for. Seeking needs Range answers. */
function video(route, clip) {
	const range = /bytes=(\d+)-(\d*)/.exec(route.request().headers().range ?? '');
	const headers = { 'content-type': 'video/webm', 'accept-ranges': 'bytes' };
	if (!range) return route.fulfill({ status: 200, headers, body: clip });
	const start = +range[1], end = range[2] ? Math.min(+range[2], clip.length - 1) : clip.length - 1;
	return route.fulfill({ status: 206, headers: { ...headers, 'content-range': `bytes ${start}-${end}/${clip.length}` }, body: clip.subarray(start, end + 1) });
}

/**
 * A page of the dashboard with the demo household behind it.
 * @param {{ width?: number, height?: number, scale?: number, busy?: boolean, touch?: boolean, compact?: boolean }} [how]
 *   `busy`: the side gate is recording, for the Live view. `compact`: the sidebar as a rail of icons.
 */
async function open({ width = 1740, height = 1000, scale = 1, busy = false, touch = false, compact = false } = {}) {
	const context = await browser.newContext({
		viewport: { width, height }, deviceScaleFactor: scale, reducedMotion: 'reduce', timezoneId: TIMEZONE, locale: 'en-US',
		...(touch ? { hasTouch: true, isMobile: true } : {})
	});
	// This browser is called "Office browser", and may have its sidebar folded.
	await context.addInitScript((folded) => {
		localStorage.setItem('haven.device_name', 'Office browser');
		if (folded) localStorage.setItem('haven.compact', '1');
	}, compact);
	const page = await context.newPage();
	await page.clock.setFixedTime(NOW);
	page.on('pageerror', (error) => console.error('  page error:', error.message));
	await page.routeWebSocket('**', (socket) => chat(socket));
	await page.route('**/*', async (route) => {
		const request = route.request();
		const { origin: host, pathname } = new URL(request.url());
		if (host !== origin) return route.abort();
		if (pathname === '/demo/blank') return route.fulfill({ contentType: 'text/html', body: '<!doctype html>' });
		// A Home Assistant camera's still, under Stills and locations and in Chat: the garden at dusk.
		if (/^\/api\/cameras\/[^/]+\/snapshot$/.test(pathname)) {
			const crop = [0.2, 0.2, 0.867, 0.95];
			return route.fulfill({ contentType: 'image/jpeg', body: await make.picture('still', 'garden', { light: 'dusk', actors: stillFigures(), crop, width: 1280 }) });
		}
		if (pathname.startsWith('/api/')) {
			const key = pathname.slice(4);
			if (!(key in fixtures)) console.error('  no demo answer for', request.method(), pathname);
			return route.fulfill({ json: fixtures[key] ?? {} });
		}
		const asset = pathname.startsWith('/_app/') || ['/mark.svg', '/haven.webp'].includes(pathname);
		return route.fulfill({ path: 'build' + (asset ? pathname : '/index.html') });
	});
	const state = await cameraService(page, service({ busy }));
	Object.assign(state.health, accepted());
	// The face service, and its pictures: a face event's snapshot and a profile's reference photo.
	await page.goto(origin + '/demo/blank');
	const face = await faceService(page, { events: faces, people });
	await page.route(origin + '/api/face/**', async (route) => {
		const { pathname } = new URL(route.request().url());
		const [, kind, id] = /^\/api\/face\/(detections|face_images)\/([^/]+)\/(?:snapshot|bytes)$/.exec(pathname) ?? [];
		const scene = kind === 'detections' ? faceScene(id) : kind ? photoScene(id) : null;
		if (!scene) return route.fallback();
		return route.fulfill({ contentType: 'image/jpeg', body: await make.picture(`${kind} ${id}`, scene.camera, scene) });
	});
	// The worker's pictures and clips: after cameraService(), so these answer first.
	await page.route(origin + '/api/camera-events/**', async (route) => {
		const url = new URL(route.request().url());
		const path = url.pathname.slice('/api/camera-events/'.length);
		if (path === 'live.jpg') {
			const camera = url.searchParams.get('camera');
			if (!CAMERAS[camera]) return route.fallback();
			const etag = `"${camera}-demo"`;
			if (route.request().headers()['if-none-match'] === etag) return route.fulfill({ status: 304, headers: { etag } });
			const body = await make.picture(`live ${camera} ${busy}`, camera, { light: 'dusk', actors: liveFigures(camera, busy), width: 1536 });
			return route.fulfill({ headers: { etag, 'cache-control': 'no-store', 'x-frame-age-ms': '400', 'content-type': 'image/jpeg' }, body });
		}
		const [, id, file] = /^events\/([^/]+)\/(.+)$/.exec(path) ?? [];
		const event = byId.get(id) ?? state.events.find((item) => item.id === id);
		if (!event || !/\.(jpg|mp4)$/.test(file)) return route.fallback();
		if (file.endsWith('.mp4')) return video(route, await make.clip(event));
		const light = lightOf(id);
		const still = stillOf(id);
		const face = /^faces\/(.+)\.jpg$/.exec(file)?.[1];
		if (face) {
			const found = event.analysis.tracks.flatMap((track) => track.faces ?? []).find((item) => item.file === face);
			const [W, H] = [CAMERAS[event.camera].video[0], CAMERAS[event.camera].video[1]];
			const [x0, y0, x1, y1] = found.box;
			const side = (y1 - y0) * H * 1.7, cx = ((x0 + x1) / 2) * W, cy = ((y0 + y1) / 2) * H;
			const crop = [(cx - side / 2) / W, (cy - side / 2) / H, (cx + side / 2) / W, (cy + side / 2) / H];
			return route.fulfill({ contentType: 'image/jpeg', body: await make.picture(`face ${id} ${face}`, event.camera, { light, actors: figuresAt(event, found.t), crop, width: 240 }) });
		}
		const actors = figuresAt(event, still.t);
		if (url.searchParams.get('kind') === 'subject') {
			const size = url.searchParams.get('size') === '2' ? 2 : 1;
			const body = still.crop
				? await make.picture(`small ${id} ${size}`, event.camera, { light, actors, crop: still.crop, width: 320 * size })
				: await make.picture(`wide ${id} ${size}`, event.camera, { light, actors, width: 480 * size });
			return route.fulfill({ contentType: 'image/jpeg', headers: { 'cache-control': 'max-age=31536000, immutable' }, body });
		}
		return route.fulfill({ contentType: 'image/jpeg', body: await make.picture(`first ${id}`, event.camera, { light, actors, width: 1536 }) });
	});
	return { page, state, face, context };
}

/** Wait until the page is quiet: fonts in, and every picture on the screen loaded. */
async function quiet(page, ms = 350) {
	await page.evaluate(() => document.fonts.ready);
	await page.waitForFunction(() => [...document.images].every((img) => {
		const box = img.getBoundingClientRect();
		const seen = box.width > 0 && box.bottom > 0 && box.top < innerHeight;
		return !seen || (img.complete && img.naturalWidth > 0);
	}), null, { timeout: 60000 });
	await page.waitForTimeout(ms);
}

/** Put the open event's player at `seconds` of its clip, paused. */
async function seek(page, seconds) {
	await page.locator('video').first().waitFor({ timeout: 120000 });
	await page.waitForFunction(() => document.querySelector('video').readyState >= 2, null, { timeout: 120000 });
	await page.evaluate((t) => new Promise((done) => {
		const video = document.querySelector('video');
		video.pause();
		video.addEventListener('seeked', () => done(), { once: true });
		video.currentTime = t;
	}), seconds);
	await page.waitForTimeout(300);
}

async function save(page, name, options = {}) {
	const png = smaller(await page.screenshot({ type: 'png', ...options }));
	mkdirSync(OUT, { recursive: true });
	writeFileSync(join(OUT, name + '.png'), png);
	console.log(`${name}.png  ${Math.round(png.length / 1024)} KB`);
}

// --- The pictures -----------------------------------------------------------------

const shots = {
	// The Events list beside an open event: a parcel left at the door at dusk.
	async cameras() {
		const { page, context } = await open({ width: 1740, height: 1040 });
		await page.goto(`${origin}/cameras?event=${ids.DELIVERY}`);
		await settled(page);
		await seek(page, 20);
		await quiet(page);
		await save(page, 'cameras');
		await context.close();
	},

	// An open event with the list put away: the visit chain, "Why?", the whole 8:3 picture and the subject cards.
	async 'camera-event'() {
		const { page, context } = await open({ width: 1500, height: 1570 });
		await page.goto(`${origin}/cameras?event=${ids.VISIT_2}`);
		await settled(page);
		await seek(page, 21);
		await page.keyboard.press('t');
		await page.keyboard.press('z');
		await page.getByRole('button', { name: 'Why?' }).click();
		await quiet(page);
		await save(page, 'camera-event');
		await context.close();
	},

	// Several events selected, with the bar of actions under the list.
	async 'cameras-select'() {
		const { page, context } = await open({ width: 1500, height: 940 });
		await page.goto(`${origin}/cameras?has=person`);
		await settled(page);
		const rows = page.locator('[data-event]');
		for (const n of [0, 1, 2, 4]) await rows.nth(n).locator('xpath=..').locator('input[type=checkbox]').check();
		await page.locator('.list .pane-scroll').evaluate((pane) => pane.scrollTo(0, 0));
		await quiet(page);
		await save(page, 'cameras-select');
		await context.close();
	},

	// Live: all three cameras, one of them recording.
	async 'cameras-live'() {
		const { page, context } = await open({ width: 1500, height: 1080, busy: true });
		await page.goto(`${origin}/cameras/live`);
		await page.locator('main h1').waitFor();
		await quiet(page, 900);
		await save(page, 'cameras-live');
		await context.close();
	},

	// The Zones editor on the front porch camera.
	async 'cameras-zones'() {
		const { page, context } = await open({ width: 1740, height: 860 });
		await page.goto(`${origin}/cameras/zones?cam=porch`);
		await page.locator('main h1').waitFor();
		await page.locator('li.shape[data-shape=a2lawn00] button.swatch').click();
		await quiet(page, 900);
		await save(page, 'cameras-zones');
		await context.close();
	},

	// Settings: the watched cameras, the household notes, storage and Recently deleted.
	async 'cameras-settings'() {
		const { page, state, context } = await open({ width: 1500, height: 1560 });
		for (const event of events.filter((item) => item.verdict?.by === 'rule:street').slice(0, 3)) state.bin(event.id);
		await page.goto(`${origin}/cameras/settings`);
		await page.locator('main h1').waitFor();
		await quiet(page, 900);
		await save(page, 'cameras-settings');
		await context.close();
	},

	// The list and an open event on a phone.
	async 'cameras-mobile'() {
		const { page, context } = await open({ width: 412, height: 870, scale: 2, touch: true });
		await page.goto(`${origin}/cameras`);
		await settled(page);
		await quiet(page);
		await save(page, 'cameras-mobile');
		await page.goto(`${origin}/cameras?event=${ids.CAT}`);
		await settled(page);
		await seek(page, 17);
		await quiet(page);
		await save(page, 'camera-event-mobile');
		await context.close();
	},

	// People: the face events, three of them selected.
	async 'people-face-events'() {
		const { page, context } = await open({ width: 1500, height: 1000 });
		await page.goto(`${origin}/people/detections`);
		await page.locator('main h1').waitFor();
		await page.getByRole('checkbox', { name: /^Select Unmatched face/ }).first().waitFor();
		for (const n of [0, 1, 2]) await page.getByRole('checkbox', { name: /^Select Unmatched face/ }).nth(n).check();
		await page.locator('main').evaluate((main) => main.scrollTo(0, 0));
		await quiet(page);
		await save(page, 'people-face-events');
		await context.close();
	},

	// The rest of the dashboard, as the README shows it.
	async dashboard() {
		const { page, context } = await open({ width: 1740, height: 941 });
		await page.goto(origin + '/');
		await page.locator('main h1').waitFor();
		await quiet(page, 900);
		await save(page, 'dashboard');
		await context.close();
	},
	async 'dashboard-mobile'() {
		const { page, context } = await open({ width: 412, height: 870, scale: 2, touch: true });
		await page.goto(origin + '/');
		await page.locator('main h1').waitFor();
		await quiet(page, 900);
		await save(page, 'dashboard-mobile');
		await context.close();
	},
	async 'chat-live'() {
		const { page, context } = await open({ width: 1176, height: 870, scale: 1.5, compact: true });
		await page.goto(origin + '/chat');
		const field = page.getByPlaceholder(/Message/);
		for (const [question, answer] of [['What’s on the garden path right now?', 'ginger cat'], ['Are the garden lights on?', 'garden lights are on']]) {
			await field.fill(question);
			await field.press('Enter');
			await page.getByText(answer).first().waitFor();
		}
		await page.getByText('Calling').first().click();
		await page.locator('details.timing summary').last().click();
		await page.mouse.move(600, 20);
		await quiet(page);
		await save(page, 'chat-live');
		await context.close();
	},
	async playgrounds() {
		const { page, context } = await open({ width: 1340, height: 826, compact: true });
		await page.goto(origin + '/playgrounds');
		await page.locator('main h1').waitFor();
		await quiet(page, 900);
		await save(page, 'playgrounds');
		await context.close();
	},
	async devices() {
		const { page, context } = await open({ width: 1380, height: 1015 });
		await page.goto(origin + '/devices');
		await page.locator('main h1').waitFor();
		await page.getByRole('button', { name: /Lights/ }).first().click();
		await quiet(page);
		await save(page, 'devices');
		await context.close();
	},
	async autonomy() {
		const { page, context } = await open({ width: 1496, height: 1082 });
		await page.goto(origin + '/autonomy');
		await page.locator('main h1').waitFor();
		await page.locator('textarea').first().fill('Dinner is ready. See you on the deck in five minutes.');
		await page.mouse.move(700, 20);
		await quiet(page);
		await save(page, 'autonomy');
		await context.close();
	},
	async history() {
		const { page, context } = await open({ width: 1128, height: 824, compact: true });
		await page.goto(origin + '/history');
		await page.locator('main h1').waitFor();
		await page.getByText('Kitchen display').first().click();
		await page.getByText('Could we use the herbs').waitFor();
		await quiet(page);
		await save(page, 'history');
		await context.close();
	},
	async memory() {
		const { page, context } = await open({ width: 1216, height: 868, compact: true });
		await page.goto(origin + '/memory');
		await page.locator('main h1').waitFor();
		await quiet(page, 900);
		await save(page, 'memory');
		await context.close();
	},
	async metrics() {
		const { page, context } = await open({ width: 1248, height: 869, compact: true });
		await page.goto(origin + '/metrics');
		await page.locator('main h1').waitFor();
		await quiet(page, 900);
		await save(page, 'metrics');
		await context.close();
	},
	async system() {
		const { page, context } = await open({ width: 1544, height: 940 });
		await page.goto(origin + '/system');
		await page.locator('main h1').waitFor();
		await quiet(page, 900);
		await save(page, 'system');
		await context.close();
	}
};

browser = await chromium.launch();
make = await studio(browser);
try {
	for (const [name, shot] of Object.entries(shots)) {
		if (only.length && !only.some((word) => name.includes(word))) continue;
		await shot();
	}
} finally {
	await browser.close();
}
