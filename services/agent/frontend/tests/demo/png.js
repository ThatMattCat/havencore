// Makes a screenshot's PNG smaller without changing a pixel: the alpha
// channel goes when every pixel is opaque, each row gets the filter that
// leaves the smallest numbers, and the result is deflated as hard as zlib
// can. Chromium writes its screenshots for speed, so this saves about a third.
import { deflateSync, inflateSync } from 'node:zlib';

const SIGNATURE = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

const TABLE = new Int32Array(256).map((_, n) => {
	let c = n;
	for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
	return c;
});
function crc(buffer) {
	let c = -1;
	for (const byte of buffer) c = TABLE[(c ^ byte) & 0xff] ^ (c >>> 8);
	return (c ^ -1) >>> 0;
}
function chunk(type, data) {
	const out = Buffer.alloc(12 + data.length);
	out.writeUInt32BE(data.length, 0);
	out.write(type, 4, 'latin1');
	data.copy(out, 8);
	out.writeUInt32BE(crc(out.subarray(4, 8 + data.length)), 8 + data.length);
	return out;
}
const paeth = (a, b, c) => {
	const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
	return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
};

/**
 * The same picture as a smaller PNG. Anything but an 8-bit RGB or RGBA
 * picture without interlacing is returned as it came.
 * @param {Buffer} png
 */
export function smaller(png) {
	if (!png.subarray(0, 8).equals(SIGNATURE)) return png;
	let width, height, depth, colour, interlace;
	const data = [];
	for (let at = 8; at < png.length;) {
		const length = png.readUInt32BE(at), type = png.toString('latin1', at + 4, at + 8), body = png.subarray(at + 8, at + 8 + length);
		if (type === 'IHDR') [width, height, depth, colour, interlace] = [body.readUInt32BE(0), body.readUInt32BE(4), body[8], body[9], body[12]];
		if (type === 'IDAT') data.push(body);
		at += 12 + length;
	}
	if (depth !== 8 || interlace || (colour !== 2 && colour !== 6)) return png;
	const from = colour === 6 ? 4 : 3;
	const raw = inflateSync(Buffer.concat(data));
	const stride = width * from;
	// Undo the filters: `pixels` is the picture, row after row.
	const pixels = Buffer.alloc(stride * height);
	for (let y = 0; y < height; y += 1) {
		const filter = raw[y * (stride + 1)], line = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
		const out = pixels.subarray(y * stride, (y + 1) * stride), up = y ? pixels.subarray((y - 1) * stride, y * stride) : null;
		for (let x = 0; x < stride; x += 1) {
			const a = x >= from ? out[x - from] : 0, b = up ? up[x] : 0, c = up && x >= from ? up[x - from] : 0;
			out[x] = (line[x] + (filter === 1 ? a : filter === 2 ? b : filter === 3 ? (a + b) >> 1 : filter === 4 ? paeth(a, b, c) : 0)) & 0xff;
		}
	}
	let opaque = from === 4;
	for (let i = 3; opaque && i < pixels.length; i += 4) opaque = pixels[i] === 255;
	const to = opaque ? 3 : from;
	let rgb = pixels;
	if (to !== from) {
		rgb = Buffer.alloc(width * height * 3);
		for (let i = 0, o = 0; i < pixels.length; i += 4, o += 3) pixels.copy(rgb, o, i, i + 3);
	}
	// Filter every row five ways and keep the one with the smallest sum.
	const row = width * to;
	const filtered = Buffer.alloc((row + 1) * height);
	const tries = [0, 1, 2, 3, 4].map(() => Buffer.alloc(row));
	for (let y = 0; y < height; y += 1) {
		const line = rgb.subarray(y * row, (y + 1) * row), up = y ? rgb.subarray((y - 1) * row, y * row) : null;
		const sums = [0, 0, 0, 0, 0];
		for (let x = 0; x < row; x += 1) {
			const a = x >= to ? line[x - to] : 0, b = up ? up[x] : 0, c = up && x >= to ? up[x - to] : 0, v = line[x];
			const values = [v, v - a, v - b, v - ((a + b) >> 1), v - paeth(a, b, c)];
			for (let f = 0; f < 5; f += 1) {
				const byte = values[f] & 0xff;
				tries[f][x] = byte;
				sums[f] += byte < 128 ? byte : 256 - byte;
			}
		}
		const best = sums.indexOf(Math.min(...sums));
		filtered[y * (row + 1)] = best;
		tries[best].copy(filtered, y * (row + 1) + 1);
	}
	const header = Buffer.alloc(13);
	header.writeUInt32BE(width, 0);
	header.writeUInt32BE(height, 4);
	header.set([8, to === 3 ? 2 : 6, 0, 0, 0], 8);
	const out = Buffer.concat([SIGNATURE, chunk('IHDR', header), chunk('IDAT', deflateSync(filtered, { level: 9, memLevel: 9 })), chunk('IEND', Buffer.alloc(0))]);
	return out.length < png.length ? out : png;
}
