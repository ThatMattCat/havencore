// The panoramic player's arithmetic: a viewport onto a very wide picture,
// following a subject, the corner picture, zoom, and the lanes under the
// scrub bar. No framework and no DOM, so tests can use it.
//
// Words used here:
//   picture   the whole frame, in its own coordinates 0..1 across and down
//   viewport  the box on screen the picture is seen through, in CSS pixels
//   view      { vw, vh, sw, sh }: the viewport's size and the picture's size
//             as scaled for it. The picture can be larger than the viewport.
//   pan       { px, py }: where the picture's top left corner is, relative to
//             the viewport's. Negative when the picture is moved left or up.
// A point of the picture is on screen at px + x * sw, py + y * sh. The video
// element and the overlay both use exactly that, which keeps them aligned.
import { boxAt } from './overlay.js';
import { headingOf } from './subjects.js';

export const ZOOM_MIN = 1;
export const ZOOM_MAX = 4;
export const SPEEDS = [1, 2, 4, 0.5];
export const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

/** Width over height of an event's picture: 32:9 for the front, 8:3 for the back yards. */
export function ratioOf(event) {
	const [w, h] = event?.video?.size ?? event?.analysis?.size ?? [];
	return w > 0 && h > 0 ? w / h : 32 / 9;
}

/** "32:9", "8:3", or the plain ratio for another shape. */
export const shapeWords = (ratio) =>
	Math.abs(ratio - 32 / 9) < 0.03 ? '32:9' : Math.abs(ratio - 8 / 3) < 0.03 ? '8:3' : `${ratio.toFixed(2)}:1`;

/**
 * How tall the viewport may be.
 * @param {{ width: number, room?: number, narrow?: boolean, full?: boolean }} space
 *   `room` is what the pane has left under the viewport's top edge, after the
 *   controls and the head of the first subject card. In full screen it is
 *   the screen minus the controls, and is used as it is.
 */
export function tallness({ width, room = 360, narrow = false, full = false }) {
	if (full) return Math.max(120, room);
	if (narrow) return clamp(width * 0.62, 200, 340);
	return clamp(room, 210, 600);
}

/**
 * The view for a viewport `vw` wide and at most `tall` high.
 * "whole" shows the entire picture; "fill" fills the height and shows a
 * window onto it. `zoom` enlarges either. In full screen the viewport keeps
 * the whole height and a smaller picture is centred in it.
 */
export function frame({ vw, tall, ratio, mode = 'fill', zoom = 1, full = false }) {
	if (!(vw > 0) || !(tall > 0)) return { vw: 0, vh: 0, sw: 0, sh: 0 };
	if (mode === 'whole') {
		const fit = Math.min(vw / ratio, tall);
		return { vw, vh: full ? tall : fit, sw: fit * zoom * ratio, sh: fit * zoom };
	}
	const sh = Math.max(tall, vw / ratio) * zoom;
	return { vw, vh: tall, sw: sh * ratio, sh };
}

/** Whether the picture is larger than the viewport, so that it can be moved. */
export const pans = (view) => view.sw > view.vw + 1 || view.sh > view.vh + 1;

/** Keep the picture over the viewport: no gap at an edge, centred where it is smaller. */
export function clampPan(view, px, py) {
	return {
		px: view.sw <= view.vw ? (view.vw - view.sw) / 2 : clamp(px, view.vw - view.sw, 0),
		py: view.sh <= view.vh ? (view.vh - view.sh) / 2 : clamp(py, view.vh - view.sh, 0)
	};
}

/** The pan that puts the middle of a box `[left, top, right, bottom]` in the middle of the viewport. */
export function aim(view, box) {
	return clampPan(view, view.vw / 2 - ((box[0] + box[2]) / 2) * view.sw, view.vh / 2 - ((box[1] + box[3]) / 2) * view.sh);
}

/** One step from a pan towards another. `k` is 1 for no easing (reduced motion, a jump). */
export function ease(view, from, to, k = 0.14) {
	const px = from.px + (to.px - from.px) * k, py = from.py + (to.py - from.py) * k;
	// Close enough: land, so that a still subject stops the picture.
	return clampPan(view, Math.abs(to.px - px) < 0.5 ? to.px : px, Math.abs(to.py - py) < 0.5 ? to.py : py);
}

/** The pan after the view changed size, keeping the picture's point under (cx, cy) where it was. */
export function zoomAbout(before, pan, after, cx = before.vw / 2, cy = before.vh / 2) {
	if (!before.sw || !before.sh) return clampPan(after, 0, 0);
	const fx = (cx - pan.px) / before.sw, fy = (cy - pan.py) / before.sh;
	return clampPan(after, cx - fx * after.sw, cy - fy * after.sh);
}

/** The pan after the viewport changed size (a resize, a turned phone, full screen): what was in the middle stays in the middle. */
export function recentre(before, pan, after) {
	if (!before.sw || !before.sh) return clampPan(after, 0, 0);
	const fx = (before.vw / 2 - pan.px) / before.sw, fy = (before.vh / 2 - pan.py) / before.sh;
	return clampPan(after, after.vw / 2 - fx * after.sw, after.vh / 2 - fy * after.sh);
}

/** A zoom within its limits, in quarter steps. */
export const snapZoom = (zoom) => clamp(Math.round(zoom * 4) / 4, ZOOM_MIN, ZOOM_MAX);

/** "1×", "2.5×". */
export const zoomWords = (zoom) => `${Number(zoom.toFixed(2))}×`;

/** The viewport as a part of the corner picture: fractions of its width and height. */
export function windowOf(view, pan) {
	if (!view.sw || !view.sh) return { left: 0, top: 0, width: 1, height: 1 };
	const width = Math.min(1, view.vw / view.sw), height = Math.min(1, view.vh / view.sh);
	return { left: clamp(-pan.px / view.sw, 0, 1 - width), top: clamp(-pan.py / view.sh, 0, 1 - height), width, height };
}

/**
 * Where the corner picture sits: at the bottom left, or at the top left
 * while the followed subject is under it at the bottom. It comes back down
 * only once the subject is well clear, so that it does not flicker at the
 * edge. The numbers are the corner picture's own (PanoramaPlayer's .navi:
 * 40% of the viewport and at most 230 px wide, 10 px from the edges).
 * @param {{ vw: number, vh: number, sw: number, sh: number }} view
 * @param {{ px: number, py: number }} pan
 * @param {number[] | null} box  The followed subject's box in the picture (0..1), or null.
 * @param {number} ratio  The picture's width over its height.
 * @param {'bottom' | 'top'} [now]  Where it is.
 * @returns {'bottom' | 'top'}
 */
export function cornerFor(view, pan, box, ratio, now = 'bottom') {
	if (!box || !view.vw) return 'bottom';
	const width = Math.min(view.vw * 0.4, 230), height = width / ratio, edge = 10;
	const reach = now === 'top' ? 36 : 6;
	const left = pan.px + box[0] * view.sw, right = pan.px + box[2] * view.sw, top = pan.py + box[1] * view.sh, bottom = pan.py + box[3] * view.sh;
	const under = (y) => left < edge + width + reach && right > edge - reach && top < y + height + reach && bottom > y - reach;
	if (!under(view.vh - edge - height)) return 'bottom';
	// Under both corners (a subject as tall as the picture): stay where it is usual.
	return under(edge) && now !== 'top' ? 'bottom' : 'top';
}

/** The pan that centres the viewport on a point of the corner picture (fractions of it). */
export const panTo = (view, fx, fy) => clampPan(view, view.vw / 2 - fx * view.sw, view.vh / 2 - fy * view.sh);

/** A point of the picture (0..1) on screen, in the viewport's pixels. */
export const toScreen = (view, pan, x, y) => [pan.px + x * view.sw, pan.py + y * view.sh];

/** A point of the viewport in the picture's coordinates (0..1 inside it). */
export const toPicture = (view, pan, sx, sy) => [(sx - pan.px) / view.sw, (sy - pan.py) / view.sh];

// --- Time -------------------------------------------------------------------
// The analysis counts milliseconds from the start of the recording. The
// played clip may start `offset` milliseconds into that.

/** The analysis' milliseconds for a moment of the clip (its seconds). */
export const momentOf = (seconds, offset = 0) => seconds * 1000 + offset;

/** The clip's seconds for a moment of the analysis, never before its start. */
export const secondsOf = (t, offset = 0) => Math.max(0, (t - offset) / 1000);

/** "0:34", "12:05": minutes and seconds into the clip. */
export function clock(seconds) {
	const whole = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0));
	return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
}

/** The speed after this one, round the list. */
export const nextSpeed = (speed) => SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length] ?? 1;

// --- Subjects in time ---------------------------------------------------------

/** A subject's pieces in time: `[from, to]` in the analysis' milliseconds, one per track with points. */
export const piecesOf = (subject) =>
	(subject.rows ?? []).filter((row) => row.points?.length).map((row) => [row.points[0].t, row.points.at(-1).t]);

/** The subject's box at a moment, or null while it is not seen. */
export function boxOf(subject, t) {
	for (const row of subject.rows ?? []) {
		const box = row.points?.length ? boxAt(row.points, t) : null;
		if (box) return box;
	}
	return null;
}

/**
 * Where the subject is, or was last, or will first be, so that "Follow"
 * always has something to aim at.
 */
export function boxNear(subject, t) {
	const seen = boxOf(subject, t);
	if (seen) return seen;
	let before = null, after = null;
	for (const row of subject.rows ?? []) {
		for (const point of row.points ?? []) {
			if (point.t <= t) { if (!before || point.t > before.t) before = point; }
			else if (!after || point.t < after.t) after = point;
		}
	}
	return (before ?? after)?.box ?? null;
}

/**
 * The lanes under the scrub bar: for each subject a bar where it is in view
 * and a dotted gap between two joined pieces, as fractions of the clip.
 * @param {any[]} subjects
 * @param {{ offset?: number, length: number }} clip  `length` in seconds.
 */
export function lanesOf(subjects, { offset = 0, length }) {
	const total = Math.max(0.001, length) * 1000;
	const at = (t) => clamp((t - offset) / total, 0, 1);
	return subjects.map((subject) => {
		const pieces = piecesOf(subject);
		return {
			id: subject.id,
			kind: subject.label,
			title: headingOf(subject),
			start: pieces[0]?.[0],
			bars: pieces.map(([from, to]) => ({ from: at(from), to: Math.max(at(to), at(from) + 0.004) })),
			gaps: pieces.slice(1).map(([from], i) => ({ from: at(pieces[i][1]), to: at(from) })).filter((gap) => gap.to > gap.from)
		};
	}).filter((lane) => lane.bars.length);
}
