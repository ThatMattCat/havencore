// One camera's newest picture, asked for politely: one request at a time,
// each with the last picture's ETag, so a picture that did not change costs
// a 304 without a body. Live starts this only while a camera is on screen
// and the tab is in front, and stops it otherwise.
import { media } from './api.js';

const EVERY = 1000;
const SLOWEST = 5000;

/**
 * Follow a camera's picture until the returned function is called.
 * @param {string} camera
 * @param {{ etag: string, url: string }} memo  The caller's, kept between
 *   runs: the picture on screen and its ETag, so that coming back on screen
 *   asks only for a newer one. The caller revokes `url` when it is done.
 * @param {(told: { src?: string, age?: number | null, issue: '' | 'none' | 'failed' | 'unreachable' }) => void} tell
 *   `src` with a new picture, `age` (ms, the camera's own) with every answer,
 *   `issue` when no picture came: none yet, an error, or no answer at all.
 * @param {number} [every]
 */
export function follow(camera, memo, tell, every = EVERY) {
	const stop = new AbortController();
	let timer;
	let misses = 0;
	const ageOf = (res) => {
		const age = Number(res.headers.get('x-frame-age-ms'));
		return Number.isFinite(age) && res.headers.has('x-frame-age-ms') ? age : null;
	};

	async function once() {
		const began = Date.now();
		try {
			const res = await fetch(media.newest(camera), {
				headers: memo.etag ? { 'If-None-Match': memo.etag } : {}, cache: 'no-store', signal: stop.signal
			});
			if (res.status === 200) {
				const blob = await res.blob();
				if (stop.signal.aborted) return;
				const old = memo.url;
				memo.url = URL.createObjectURL(blob);
				memo.etag = res.headers.get('etag') ?? '';
				tell({ src: memo.url, age: ageOf(res), issue: '' });
				// The page shows the new one by now.
				if (old) setTimeout(() => URL.revokeObjectURL(old), 2000);
				misses = 0;
			} else if (res.status === 304) {
				tell({ age: ageOf(res), issue: '' });
				misses = 0;
			} else {
				tell({ issue: res.status === 503 ? 'none' : 'failed' });
				misses += 1;
			}
		} catch {
			if (stop.signal.aborted) return;
			tell({ issue: 'unreachable' });
			misses += 1;
		}
		// Slower while nothing comes, so a camera that is away is not hammered.
		const wait = Math.min(SLOWEST, every * (1 + misses));
		if (!stop.signal.aborted) timer = setTimeout(once, Math.max(150, wait - (Date.now() - began)));
	}

	once();
	return () => {
		stop.abort();
		clearTimeout(timer);
	};
}
