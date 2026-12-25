// Boxes, paths and zones over an event's video, for one moment. Pure: it
// draws what it is given on the canvas it is given.
import { titleOf } from './subjects.js';
import { drawZones } from './zones.js';

export const COLORS = { person: '#ff5d5d', vehicle: '#59aeff', animal: '#63d76b' };
const LIVE = '#ffd24d';

/** A track's box at a moment, between the two analysed samples around it. */
export function boxAt(points, t) {
	let before = null, after = null;
	for (const p of points) {
		if (p.t <= t) before = p;
		else { after = p; break; }
	}
	if (before && after && after.t - before.t <= 1000) {
		const k = (t - before.t) / (after.t - before.t);
		return before.box.map((v, i) => v + (after.box[i] - v) * k);
	}
	if (before && t - before.t <= 400) return before.box;
	return null;
}

function rect(ctx, w, h, box, color, text, dashed) {
	const [x, y, u, v] = box;
	ctx.strokeStyle = color;
	ctx.setLineDash(dashed ? [6, 4] : []);
	ctx.strokeRect(x * w, y * h, (u - x) * w, (v - y) * h);
	if (text) {
		const tw = ctx.measureText(text).width + 8;
		ctx.fillStyle = color;
		ctx.fillRect(x * w, Math.max(0, y * h - 18), tw, 18);
		ctx.fillStyle = '#10121c';
		ctx.fillText(text, x * w + 4, Math.max(13, y * h - 5));
	}
}

/**
 * Draw the overlay for the moment `t` (the analysis' milliseconds).
 * @param {CanvasRenderingContext2D} ctx
 * @param {number} w  Width in CSS pixels. The caller scales the context for the screen's density.
 * @param {number} h
 * @param {number} t
 * @param {{ subjects?: any[], zones?: any, samples?: any[], show: { boxes?: boolean, paths?: boolean, zones?: boolean, live?: boolean } }} what
 */
export function drawOverlay(ctx, w, h, t, { subjects = [], zones = null, samples = [], show }) {
	ctx.clearRect(0, 0, w, h);
	if (show.zones && zones) drawZones(ctx, zones, w, h);
	ctx.font = '600 13px system-ui';
	ctx.lineWidth = 2;
	if (show.boxes) {
		for (const subject of subjects) {
			const color = COLORS[subject.label] ?? '#fff';
			const foot = (p) => [((p.box[0] + p.box[2]) / 2) * w, p.box[3] * h];
			let last = null;
			for (const track of subject.rows) {
				if (!track.points?.length) continue;
				if (show.paths && track.points[0].t <= t) {
					ctx.strokeStyle = color;
					ctx.globalAlpha = 0.7;
					if (last) {
						// Not seen between two joined pieces: a dashed bridge.
						ctx.setLineDash([3, 7]);
						ctx.beginPath();
						ctx.moveTo(...foot(last));
						ctx.lineTo(...foot(track.points[0]));
						ctx.stroke();
					}
					ctx.setLineDash([]);
					ctx.beginPath();
					let started = false;
					for (const p of track.points) {
						if (p.t > t) break;
						started ? ctx.lineTo(...foot(p)) : ctx.moveTo(...foot(p));
						started = true;
					}
					ctx.stroke();
					ctx.globalAlpha = 1;
				}
				last = track.points.at(-1);
				const box = boxAt(track.points, t);
				if (box) rect(ctx, w, h, box, color, titleOf(subject));
			}
		}
	}
	if (show.live) {
		let best = null;
		for (const s of samples) {
			if (!best || Math.abs(s.t - t) < Math.abs(best.t - t)) best = s;
		}
		if (best && Math.abs(best.t - t) <= 300) {
			for (const b of best.boxes) rect(ctx, w, h, b.box, LIVE, `fluent ${b.label}`, true);
		}
	}
}
