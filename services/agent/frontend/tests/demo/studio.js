// Makes the demo household's pictures and clips from the drawings of
// scenes.js: a JPEG is a screenshot of the SVG in a page of its own, a clip
// is those screenshots five times a second, encoded to WebM by the ffmpeg
// that `npx playwright install chromium` puts beside the browser. Nothing is
// read from a camera, a HavenCore instance or the network.
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { chromium } from 'playwright';
import { draw, figures, sized } from './scenes.js';
import { CAMERAS, figuresAt, lightOf } from './world.js';

const FPS = 5;

/** The ffmpeg to encode with: $FFMPEG, the one Playwright installed, or the one on the PATH. */
function encoder() {
	if (process.env.FFMPEG) return process.env.FFMPEG;
	for (let dir = dirname(chromium.executablePath()), i = 0; i < 6; dir = dirname(dir), i += 1) {
		const found = existsSync(dir) ? readdirSync(dir).filter((name) => name.startsWith('ffmpeg')).sort().at(-1) : null;
		if (!found) continue;
		const file = readdirSync(join(dir, found)).find((name) => name.startsWith('ffmpeg'));
		if (file) return join(dir, found, file);
	}
	if (spawnSync('ffmpeg', ['-version']).status === 0) return 'ffmpeg';
	throw new Error('No ffmpeg: run `npx playwright install chromium`, or set FFMPEG to one that encodes VP8.');
}

export async function studio(browser) {
	const page = await browser.newPage({ deviceScaleFactor: 1 });
	const made = new Map();
	// One drawing at a time: the pictures of a page are asked for together, and they share this one page.
	let line = Promise.resolve();
	const inTurn = (work) => {
		const turn = line.then(work);
		line = turn.catch(() => {});
		return turn;
	};

	/** An SVG document as a JPEG of that size. The same `key` is drawn once. */
	const jpeg = (key, svg, [width, height]) => inTurn(async () => {
		if (!made.has(key)) {
			await page.setViewportSize({ width, height });
			await page.setContent(`<body style="margin:0;background:#000;overflow:hidden">${svg}</body>`);
			made.set(key, await page.screenshot({ type: 'jpeg', quality: 90 }));
		}
		return made.get(key);
	});

	/** One picture of a camera: its view in that light with these figures, whole or a part of it. */
	const picture = (key, camera, { light, actors, crop, width }) => jpeg(key, draw(camera, { light, actors, crop, width }), sized(camera, width, crop));

	/** An event's clip as WebM, drawn frame by frame from its cast. */
	const clip = (event) => inTurn(() => film(event));
	async function film(event) {
		const key = 'clip ' + event.id;
		if (made.has(key)) return made.get(key);
		const [width, height] = CAMERAS[event.camera].clip;
		const light = lightOf(event.id);
		await page.setViewportSize({ width, height });
		await page.setContent(`<body style="margin:0;background:#000;overflow:hidden">${draw(event.camera, { light, width })}</body>`);
		// Into a file, so that ffmpeg can go back and write where the key frames are: the player seeks by them.
		const folder = mkdtempSync(join(tmpdir(), 'havencore-demo-'));
		const file = join(folder, 'clip.webm');
		const ffmpeg = spawn(encoder(), ['-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', 'pipe:0', '-y', '-an',
			'-r', String(FPS), '-c:v', 'vp8', '-qmin', '4', '-qmax', '30', '-crf', '8', '-b:v', '3M', '-g', String(FPS), '-threads', '4', file], { stdio: ['pipe', 'ignore', 'inherit'] });
		const done = new Promise((resolve, reject) => ffmpeg.on('close', (code) => (code ? reject(new Error('ffmpeg failed: ' + code)) : resolve())));
		for (let t = 0; t <= event.duration_ms; t += 1000 / FPS) {
			const drawn = figures(event.camera, figuresAt(event, t));
			await page.evaluate(({ behind, front }) => {
				document.getElementById('behind').innerHTML = behind;
				document.getElementById('front').innerHTML = front;
			}, drawn);
			const frame = await page.screenshot({ type: 'jpeg', quality: 92 });
			if (!ffmpeg.stdin.write(frame)) await new Promise((resolve) => ffmpeg.stdin.once('drain', resolve));
		}
		ffmpeg.stdin.end();
		await done;
		made.set(key, readFileSync(file));
		rmSync(folder, { recursive: true });
		return made.get(key);
	}

	return { jpeg, picture, clip, close: () => page.close() };
}
