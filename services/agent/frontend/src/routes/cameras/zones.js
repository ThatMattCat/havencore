// Shapes drawn on a camera's picture: colours, words and the faint overlay.
// Points are relative to the picture (0..1), so one shape fits every size.

export const KINDS = ['property', 'street', 'driveway', 'door', 'other', 'ignore'];
export const KIND_COLORS = {
	property: '#63d76b',
	street: '#59aeff',
	driveway: '#ffb86b',
	door: '#ff7ad9',
	other: '#d7d9e0',
	ignore: '#9aa0b4'
};
export const LINE_COLOR = '#ffe14d';

// The most telling tag of an event, for its row in the list.
const TAG_WORDS = {
	at_door: 'at the door',
	on_property: 'on the property',
	on_driveway: 'on the driveway',
	crossed_onto: 'crossed onto the property',
	crossed_off: 'left the property',
	on_street: 'on the street',
	in_other: 'in a marked area'
};
export const tagWords = (zones) => TAG_WORDS[zones?.tags?.[0]] ?? '';

// A short tick from the middle of a line segment towards the line's inside,
// in pixels. Right and left are as seen walking from a to b in the picture.
export function insideMark(a, b, inside, w, h, length = 14) {
	const ax = a[0] * w, ay = a[1] * h, bx = b[0] * w, by = b[1] * h;
	const dx = bx - ax, dy = by - ay;
	const size = Math.hypot(dx, dy) || 1;
	const sign = inside === 'right' ? 1 : -1;
	const mx = (ax + bx) / 2, my = (ay + by) / 2;
	return [mx, my, mx + (sign * -dy * length) / size, my + (sign * dx * length) / size];
}

export function centre(points) {
	return [
		points.reduce((sum, p) => sum + p[0], 0) / points.length,
		points.reduce((sum, p) => sum + p[1], 0) / points.length
	];
}

// Faint areas and lines over a video. Nothing is hidden by them.
export function drawZones(ctx, shapes, w, h) {
	ctx.save();
	ctx.font = '600 11px system-ui';
	ctx.lineWidth = 1.5;
	const trace = (points, close) => {
		ctx.beginPath();
		points.forEach((p, i) => (i ? ctx.lineTo(p[0] * w, p[1] * h) : ctx.moveTo(p[0] * w, p[1] * h)));
		if (close) ctx.closePath();
	};
	for (const area of shapes.areas ?? []) {
		const color = KIND_COLORS[area.kind] ?? '#fff';
		trace(area.points, true);
		ctx.setLineDash(area.kind === 'ignore' ? [4, 4] : []);
		ctx.globalAlpha = 0.07;
		ctx.fillStyle = color;
		ctx.fill();
		ctx.globalAlpha = 0.5;
		ctx.strokeStyle = color;
		ctx.stroke();
		const [x, y] = centre(area.points);
		ctx.globalAlpha = 0.75;
		ctx.fillStyle = color;
		ctx.textAlign = 'center';
		ctx.fillText(area.name, x * w, y * h);
	}
	ctx.setLineDash([]);
	for (const line of shapes.lines ?? []) {
		trace(line.points, false);
		ctx.globalAlpha = 0.6;
		ctx.strokeStyle = LINE_COLOR;
		ctx.stroke();
		ctx.beginPath();
		for (let i = 0; i + 1 < line.points.length; i++) {
			const [x0, y0, x1, y1] = insideMark(line.points[i], line.points[i + 1], line.inside, w, h, 9);
			ctx.moveTo(x0, y0);
			ctx.lineTo(x1, y1);
		}
		ctx.stroke();
		ctx.globalAlpha = 0.75;
		ctx.fillStyle = LINE_COLOR;
		ctx.textAlign = 'left';
		ctx.fillText(line.name, line.points[0][0] * w + 4, line.points[0][1] * h - 5);
	}
	ctx.restore();
}
