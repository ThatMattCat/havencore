// Boxes, paths and zones over an event's video, for one moment. Pure: it
// draws what it is given on the canvas it is given.
//
// The canvas covers the viewport. The picture under it may be larger and
// moved (see player.js): a point of the picture is drawn at
// pan.px + x * view.sw, pan.py + y * view.sh, the same arithmetic that places
// the video. Lines and text keep one size on screen at any zoom.
import { headingOf } from './subjects.js';
import { drawZones } from './zones.js';

// The kinds' colours: the dashboard's --kind-person, --kind-vehicle, --kind-animal.
export const COLORS = { person: '#997dff', vehicle: '#78baff', animal: '#57dcb0' };
const STILL = '#aab1c9';
const LIVE = '#ffd24d';
const INK = '#10121c';
const SHADE = '#05060ab3';
const FONT = '600 12px "DM Sans Variable", system-ui, sans-serif';

// The worker keeps one track going while its subject is seen again within
// this long (services/camera live_post.py LOST_MS), so two samples of one
// track can be this far apart and still be one unbroken sighting.
const SEEN_WITHIN = 1500;

/** A track's box at a moment, between the two analysed samples around it. */
export function boxAt(points, t) {
	let before = null, after = null;
	for (const p of points) {
		if (p.t <= t) before = p;
		else { after = p; break; }
	}
	if (before && after && after.t - before.t <= SEEN_WITHIN) {
		const k = (t - before.t) / (after.t - before.t);
		return before.box.map((v, i) => v + (after.box[i] - v) * k);
	}
	if (before && t - before.t <= 400) return before.box;
	return null;
}

function rounded(ctx, x, y, w, h, r) {
	ctx.beginPath();
	if (ctx.roundRect) ctx.roundRect(x, y, w, h, r);
	else ctx.rect(x, y, w, h);
}

/**
 * Draw the overlay for the moment `t` (the analysis' milliseconds).
 * @param {CanvasRenderingContext2D} ctx
 * @param {number} w  The viewport's width in CSS pixels. The caller scales the context for the screen's density.
 * @param {number} h
 * @param {number} t
 * @param {object} what
 * @param {any[]} [what.subjects]  Each with `rows`. Still ones and those in an ignore area are drawn only when asked for.
 * @param {any} [what.zones]
 * @param {any[]} [what.samples]  The live detector's boxes.
 * @param {{ boxes?: boolean, paths?: boolean, zones?: boolean, still?: boolean, ignored?: boolean, live?: boolean }} what.show
 * @param {{ sw: number, sh: number } | null} [what.view]  The picture's size on screen. Without it the picture fills the canvas.
 * @param {{ px: number, py: number } | null} [what.pan]
 * @param {string} [what.chosen]  The subject that is followed.
 * @param {string} [what.lit]  The subject under the pointer or the focus.
 */
export function drawOverlay(ctx, w, h, t, { subjects = [], zones = null, samples = [], show, view = null, pan = null, chosen = '', lit = '' }) {
	const sw = view?.sw || w, sh = view?.sh || h;
	const px = pan?.px ?? 0, py = pan?.py ?? 0;
	const X = (x) => px + x * sw, Y = (y) => py + y * sh;
	const foot = (p) => [X((p.box[0] + p.box[2]) / 2), Y(p.box[3])];

	ctx.clearRect(0, 0, w, h);
	if (show.zones && zones) {
		ctx.save();
		ctx.translate(px, py);
		drawZones(ctx, zones, sw, sh);
		ctx.restore();
	}
	ctx.font = FONT;
	ctx.lineJoin = ctx.lineCap = 'round';

	const drawn = subjects.filter((s) => (s.static ? show.still : s.ignored ? show.ignored : true));
	const strong = (s) => s.id === chosen || s.id === lit;

	if (show.paths) {
		for (const subject of drawn) {
			if (subject.static) continue;
			const color = COLORS[subject.label] ?? '#fff';
			ctx.strokeStyle = color;
			ctx.lineWidth = strong(subject) ? 2.5 : 1.75;
			let last = null;
			for (const track of subject.rows) {
				if (!track.points?.length) continue;
				if (track.points[0].t <= t) {
					if (last) {
						// Not seen between two joined pieces: a dotted bridge.
						ctx.globalAlpha = 0.85;
						ctx.setLineDash([2, 6]);
						ctx.beginPath();
						ctx.moveTo(...foot(last));
						ctx.lineTo(...foot(track.points[0]));
						ctx.stroke();
					}
					ctx.globalAlpha = strong(subject) ? 0.95 : 0.6;
					ctx.setLineDash([]);
					ctx.beginPath();
					let started = false;
					for (const p of track.points) {
						if (p.t > t) break;
						started ? ctx.lineTo(...foot(p)) : ctx.moveTo(...foot(p));
						started = true;
					}
					ctx.stroke();
				}
				last = track.points.at(-1);
			}
		}
		ctx.globalAlpha = 1;
		ctx.setLineDash([]);
	}

	const labels = [];
	const box = (b, color, text, { dashed = false, bold = false, glow = false } = {}) => {
		const x = X(b[0]), y = Y(b[1]), bw = (b[2] - b[0]) * sw, bh = (b[3] - b[1]) * sh;
		ctx.setLineDash(dashed ? [5, 4] : []);
		// A dark line under the coloured one, for daylight pictures.
		ctx.strokeStyle = SHADE;
		ctx.lineWidth = (bold ? 2.5 : 1.75) + 2;
		rounded(ctx, x, y, bw, bh, 3);
		ctx.stroke();
		if (bold) {
			ctx.globalAlpha = 0.1;
			ctx.fillStyle = color;
			ctx.fill();
			ctx.globalAlpha = 1;
		}
		if (glow) { ctx.shadowColor = color; ctx.shadowBlur = 10; }
		ctx.strokeStyle = color;
		ctx.lineWidth = bold ? 2.5 : 1.75;
		ctx.stroke();
		ctx.shadowBlur = 0;
		if (text) labels.push({ x, y, bh, text, color });
	};

	for (const subject of drawn) {
		const quiet = subject.static || subject.ignored;
		if (!quiet && !show.boxes) continue;
		for (const track of subject.rows) {
			const at = track.points?.length ? boxAt(track.points, t) : null;
			if (!at) continue;
			if (quiet) box(at, STILL, `${headingOf(subject)}, ${subject.static ? 'still' : 'ignored'}`, { dashed: true });
			else box(at, COLORS[subject.label] ?? '#fff', headingOf(subject), { bold: strong(subject), glow: subject.id === lit });
			break;
		}
	}

	if (show.live) {
		let best = null;
		for (const s of samples) {
			if (!best || Math.abs(s.t - t) < Math.abs(best.t - t)) best = s;
		}
		if (best && Math.abs(best.t - t) <= 300) {
			for (const b of best.boxes) box(b.box, LIVE, `live ${b.label}`, { dashed: true });
		}
	}

	// Labels last, above every line: over the box, under it where there is no room, never off the viewport.
	ctx.setLineDash([]);
	ctx.textAlign = 'left';
	ctx.textBaseline = 'middle';
	for (const { x, y, bh, text, color } of labels) {
		const tw = ctx.measureText(text).width + 12;
		const lx = Math.min(Math.max(2, x - 1), Math.max(2, w - tw - 2));
		const ly = y > 24 ? y - 22 : Math.min(h - 21, y + bh + 3);
		ctx.fillStyle = color;
		rounded(ctx, lx, ly, tw, 19, 5);
		ctx.fill();
		ctx.fillStyle = INK;
		ctx.fillText(text, lx + 6, ly + 10);
	}
}
