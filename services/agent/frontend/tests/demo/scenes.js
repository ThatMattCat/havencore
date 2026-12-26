// The demo cameras' pictures, drawn as SVG. Nothing here is a photograph:
// three invented views (a front porch, a garden and a side gate) in a flat
// illustrated style, in daylight, at dusk and as a night picture in grey,
// with simple figures placed by the same boxes the demo events report. So a
// box, a path or a zone drawn by the dashboard sits on what is drawn here.
//
// A picture is `draw(camera, {light, actors, crop})`. An actor is
// `{kind, box, look, phase, facing, carry}` with `box` as [x0, y0, x1, y1]
// in parts of the whole picture, like the worker's boxes.

export const CAMERAS = {
	porch: { size: [3200, 900], horizon: 0.19, grow: 0.62 },
	garden: { size: [2400, 900], horizon: 0.2, grow: 0.6 },
	gate: { size: [2400, 900], horizon: 0.2, grow: 0.6 }
};

const PALETTES = {
	day: {
		sky: ['#8fc4ee', '#dcefff'], far: '#7fa6c9', far2: '#a9c6df', pine: '#2f5d55', pine2: '#3d7566',
		street: '#6f7686', mark: '#e8e6da', walk: '#c9c7c2', joint: '#a9a7a3', lawn: ['#79b869', '#4f9c55'], stripe: '#ffffff10',
		drive: '#b9b7b6', path: '#d0c8bb', stone: '#b5ab9b', wood: '#b07a4f', wood2: '#8a5a38', wall: '#b9794b', wall2: '#9a6038',
		leaf: '#3f8a4f', leaf2: '#2f6e41', trunk: '#6b4a34', flower: '#9b7be8', rock: '#9ea3ad', water: ['#8cc3e6', '#b9dcf2'],
		window: '#cfe6f5', lamp: '#f2efe6', glow: 0, shade: '#00000030', gravel: '#c7bfae', fence: '#a8794f', fence2: '#8a6040', bin: ['#3f7a55', '#3f5f8c']
	},
	dusk: {
		sky: ['#2a2a63', '#f2a58c'], far: '#3a3470', far2: '#5b4a8c', pine: '#141a3a', pine2: '#1b2449',
		street: '#33375a', mark: '#a9a6c9', walk: '#6d6a94', joint: '#514e77', lawn: ['#3d5f63', '#24424d'], stripe: '#ffffff08',
		drive: '#5c5a82', path: '#7d789f', stone: '#615c86', wood: '#8a5a48', wood2: '#5f3d38', wall: '#8a5544', wall2: '#653c36',
		leaf: '#254a52', leaf2: '#18343f', trunk: '#2c2238', flower: '#a88cf0', rock: '#5d5f80', water: ['#6f5fa8', '#f0a892'],
		window: '#ffc66b', lamp: '#ffd98a', glow: 1, shade: '#00000040', gravel: '#77729a', fence: '#6d4a44', fence2: '#4d3236', bin: ['#2c4f4c', '#2f3f6c']
	}
};
// A night picture is the daylight drawing through a grey filter, as an
// infrared camera shows it.
PALETTES.night = { ...PALETTES.day, glow: 1, window: '#ffffff', lamp: '#ffffff' };

const r = (n) => Math.round(n * 10) / 10;
const pts = (list) => list.map(([x, y]) => `${r(x)},${r(y)}`).join(' ');

function pine(x, base, h, fill) {
	const w = h * 0.42;
	let out = `<rect x="${r(x - h * 0.03)}" y="${r(base - h * 0.2)}" width="${r(h * 0.06)}" height="${r(h * 0.2)}" fill="${fill}"/>`;
	for (let i = 0; i < 4; i += 1) {
		const top = base - h + (h * 0.8 * i) / 4;
		const half = (w / 2) * (0.45 + i * 0.19);
		out += `<polygon points="${pts([[x, top], [x + half, top + h * 0.34], [x - half, top + h * 0.34]])}" fill="${fill}"/>`;
	}
	return out;
}
const pines = (from, to, base, h, fill, step, seed = 3) => {
	let out = '';
	let s = seed;
	for (let x = from; x < to; x += step * (0.7 + ((s = (s * 73 + 11) % 101) / 101) * 0.6)) out += pine(x, base + (s % 7) - 3, h * (0.7 + (s % 13) / 22), fill);
	return out;
};

function bush(x, y, w, p, flowers = 0) {
	let out = '';
	const blobs = [[-0.32, -0.25, 0.3], [0, -0.42, 0.36], [0.3, -0.24, 0.3], [-0.12, -0.14, 0.3], [0.16, -0.12, 0.28]];
	blobs.forEach(([dx, dy, rad], i) => (out += `<circle cx="${r(x + dx * w)}" cy="${r(y + dy * w)}" r="${r(rad * w)}" fill="${i % 2 ? p.leaf : p.leaf2}"/>`));
	for (let i = 0; i < flowers; i += 1) {
		const a = i * 2.4;
		out += `<circle cx="${r(x + Math.cos(a) * w * 0.34 * ((i % 3) / 3 + 0.4))}" cy="${r(y - w * 0.28 + Math.sin(a) * w * 0.2)}" r="${r(w * 0.045)}" fill="${p.flower}"/>`;
	}
	return out;
}

function fern(x, y, size, p) {
	let out = '';
	for (let i = -3; i <= 3; i += 1) {
		const a = -Math.PI / 2 + i * 0.34;
		const ex = x + Math.cos(a) * size, ey = y + Math.sin(a) * size * 0.8;
		out += `<path d="M${r(x)} ${r(y)} Q${r((x + ex) / 2)} ${r(ey - size * 0.25)} ${r(ex)} ${r(ey + size * 0.1)}" stroke="${i % 2 ? p.leaf : p.leaf2}" stroke-width="${r(size * 0.13)}" stroke-linecap="round" fill="none"/>`;
	}
	return out;
}

function lamp(x, y, h, p) {
	const glow = p.glow ? `<ellipse cx="${r(x)}" cy="${r(y)}" rx="${r(h * 1.5)}" ry="${r(h * 0.5)}" fill="url(#pool)"/><circle cx="${r(x)}" cy="${r(y - h)}" r="${r(h * 0.9)}" fill="url(#halo)"/>` : '';
	return `${glow}<rect x="${r(x - h * 0.05)}" y="${r(y - h * 0.86)}" width="${r(h * 0.1)}" height="${r(h * 0.86)}" fill="#20222e"/>
		<rect x="${r(x - h * 0.16)}" y="${r(y - h * 1.1)}" width="${r(h * 0.32)}" height="${r(h * 0.28)}" rx="${r(h * 0.05)}" fill="${p.glow ? p.lamp : '#e9e6dc'}"/>
		<rect x="${r(x - h * 0.2)}" y="${r(y - h * 1.16)}" width="${r(h * 0.4)}" height="${r(h * 0.08)}" rx="${r(h * 0.03)}" fill="#20222e"/>`;
}

const rock = (x, y, w, p) => `<ellipse cx="${r(x)}" cy="${r(y)}" rx="${r(w)}" ry="${r(w * 0.55)}" fill="${p.rock}"/><ellipse cx="${r(x - w * 0.2)}" cy="${r(y - w * 0.18)}" rx="${r(w * 0.5)}" ry="${r(w * 0.22)}" fill="#ffffff22"/>`;

function planks(poly, lines, p) {
	let out = `<polygon points="${pts(poly)}" fill="${p.wood}"/>`;
	for (const [a, b] of lines) out += `<line x1="${r(a[0])}" y1="${r(a[1])}" x2="${r(b[0])}" y2="${r(b[1])}" stroke="${p.wood2}" stroke-width="3"/>`;
	return out;
}

function shingles(poly, p, rows = 14) {
	const ys = poly.map((q) => q[1]);
	const top = Math.min(...ys), bottom = Math.max(...ys);
	let out = `<polygon points="${pts(poly)}" fill="${p.wall}"/><g clip-path="url(#wallclip)">`;
	const xs = poly.map((q) => q[0]);
	const left = Math.min(...xs), right = Math.max(...xs);
	for (let i = 1; i < rows; i += 1) {
		const y = top + ((bottom - top) * i) / rows;
		out += `<line x1="${left}" y1="${r(y)}" x2="${right}" y2="${r(y)}" stroke="${p.wall2}" stroke-width="4"/>`;
		for (let x = left + (i % 2) * 22; x < right; x += 44) out += `<line x1="${x}" y1="${r(y)}" x2="${x}" y2="${r(y + (bottom - top) / rows)}" stroke="${p.wall2}" stroke-width="2" opacity=".6"/>`;
	}
	return `<clipPath id="wallclip"><polygon points="${pts(poly)}"/></clipPath>${out}</g>`;
}

// --- The three views ------------------------------------------------------

function porch(p) {
	const W = 3200;
	let s = `<rect width="${W}" height="230" fill="url(#sky)"/>`;
	s += `<path d="M0 190 Q400 120 800 170 T1700 150 T2500 175 T3200 140 V230 H0Z" fill="${p.far2}"/>`;
	s += `<path d="M0 205 Q500 160 1000 196 T2100 180 T3200 190 V230 H0Z" fill="${p.far}"/>`;
	s += pines(40, W, 222, 120, p.pine, 150, 5);
	// Two houses across the street, as plain shapes.
	for (const [x, w] of [[620, 260], [2250, 300]]) {
		s += `<polygon points="${pts([[x, 222], [x, 150], [x + w / 2, 100], [x + w, 150], [x + w, 222]])}" fill="${p.pine2}"/>`;
		s += `<rect x="${x + w * 0.2}" y="165" width="${w * 0.16}" height="30" fill="${p.window}" opacity="${p.glow ? 0.9 : 0.5}"/><rect x="${x + w * 0.62}" y="165" width="${w * 0.16}" height="30" fill="${p.window}" opacity="${p.glow ? 0.7 : 0.5}"/>`;
	}
	s += `<rect y="218" width="${W}" height="14" fill="${p.leaf2}"/>`;
	s += `<rect y="230" width="${W}" height="104" fill="${p.street}"/>`;
	for (let x = 60; x < W; x += 260) s += `<rect x="${x}" y="278" width="120" height="6" fill="${p.mark}" opacity=".7"/>`;
	s += `<rect y="330" width="${W}" height="40" fill="${p.walk}"/><rect y="330" width="${W}" height="5" fill="${p.joint}"/>`;
	for (let x = 0; x < W; x += 160) s += `<line x1="${x}" y1="335" x2="${x - 8}" y2="370" stroke="${p.joint}" stroke-width="3"/>`;
	s += `<rect y="368" width="${W}" height="532" fill="url(#lawn)"/>`;
	for (let i = 0; i < 9; i += 1) s += `<polygon points="${pts([[i * 400 - 200, 368], [i * 400, 368], [i * 620 - 900, 900], [i * 620 - 1210, 900]])}" fill="${p.stripe}"/>`;
	// The driveway on the right.
	s += `<polygon points="${pts([[2050, 368], [2880, 368], [3110, 900], [1930, 900]])}" fill="${p.drive}"/>`;
	for (const y of [470, 610, 770]) s += `<line x1="${2050 - (y - 368) * 0.226}" y1="${y}" x2="${2880 + (y - 368) * 0.432}" y2="${y}" stroke="${p.joint}" stroke-width="3" opacity=".7"/>`;
	s += `<line x1="2465" y1="368" x2="2520" y2="900" stroke="${p.joint}" stroke-width="3" opacity=".7"/>`;
	// The path from the pavement to the porch steps.
	s += `<path d="M1040 368 C1010 520 760 640 600 900 L860 900 C960 700 1150 560 1160 368Z" fill="${p.path}"/>`;
	for (const [a, b, c, d] of [[1034, 420, 1158, 420], [1005, 490, 1146, 490], [950, 570, 1112, 570], [870, 660, 1056, 660], [770, 760, 975, 760], [680, 850, 900, 850]])
		s += `<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${p.stone}" stroke-width="5"/>`;
	// Bushes at the right edge, a letterbox at the kerb.
	for (const [x, y, w] of [[3150, 470, 120], [3170, 640, 150], [3190, 830, 180]]) s += bush(x, y, w, p, 5);
	s += `<rect x="1958" y="318" width="8" height="52" fill="#20222e"/><rect x="1940" y="300" width="46" height="26" rx="6" fill="${p.wood2}"/>`;
	// Beds beside the path and the porch.
	s += bush(1250, 440, 90, p, 6) + bush(940, 410, 70, p, 4) + bush(1330, 470, 60, p, 0);
	s += bush(500, 730, 120, p, 7) + fern(690, 720, 80, p) + fern(1010, 880, 110, p) + bush(1120, 900, 130, p, 8);
	for (const [x, y, h] of [[1190, 470, 44], [1130, 640, 60], [960, 860, 84]]) s += lamp(x, y, h, p);
	// The porch: a wooden deck with a rail and two steps.
	s += planks([[0, 700], [470, 700], [560, 900], [0, 900]], [[[0, 750], [492, 750]], [[0, 810], [520, 810]], [[0, 870], [546, 870]]], p);
	s += `<polygon points="${pts([[470, 700], [600, 716], [700, 900], [560, 900]])}" fill="${p.wood2}"/><polygon points="${pts([[486, 730], [612, 746], [640, 800], [512, 786]])}" fill="${p.wood}"/>`;
	s += `<rect x="150" y="780" width="210" height="70" rx="8" fill="#3b3550" opacity=".7"/>`;
	for (const x of [20, 150, 280, 410]) s += `<rect x="${x}" y="${610 + x * 0.02}" width="16" height="${96 - x * 0.02}" fill="${p.wood2}"/>`;
	s += `<polygon points="${pts([[0, 596], [450, 606], [450, 624], [0, 616]])}" fill="${p.wood2}"/>`;
	if (p.glow) s += `<ellipse cx="240" cy="820" rx="420" ry="150" fill="url(#pool)"/>`;
	return s;
}

function garden(p) {
	const W = 2400;
	let s = `<rect width="${W}" height="300" fill="url(#sky)"/>`;
	s += `<path d="M0 200 Q300 110 640 170 T1300 140 T2000 180 T2400 130 V300 H0Z" fill="${p.far2}"/>`;
	s += `<path d="M0 232 Q420 170 900 216 T1800 196 T2400 214 V300 H0Z" fill="${p.far}"/>`;
	s += `<rect y="240" width="${W}" height="62" fill="url(#water)"/>`;
	for (const [x, w] of [[700, 300], [1100, 420], [1650, 260]]) s += `<rect x="${x}" y="${262 + (x % 3) * 9}" width="${w}" height="3" fill="#ffffff" opacity=".35"/>`;
	s += pines(330, 780, 304, 250, p.pine, 120, 7) + pines(1750, W + 60, 306, 290, p.pine, 130, 4);
	s += pines(760, 1760, 300, 70, p.pine2, 170, 9);
	s += `<rect y="296" width="${W}" height="604" fill="url(#lawn)"/>`;
	for (let i = 0; i < 7; i += 1) s += `<polygon points="${pts([[i * 420 - 100, 296], [i * 420 + 110, 296], [i * 640 - 700, 900], [i * 640 - 1050, 900]])}" fill="${p.stripe}"/>`;
	// The stone path, from the steps at the bottom to the trees at the back.
	s += `<path d="M700 900 C760 720 1180 640 1250 500 C1290 410 1420 350 1500 300 L1580 300 C1530 370 1440 430 1420 520 C1380 700 1160 760 1120 900Z" fill="${p.path}"/>`;
	for (const [a, b, c, d] of [[1488, 326, 1560, 326], [1408, 380, 1500, 380], [1330, 440, 1440, 440], [1268, 510, 1420, 510], [1190, 590, 1404, 590], [1040, 670, 1330, 670], [870, 750, 1210, 750], [760, 830, 1150, 830]])
		s += `<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${p.stone}" stroke-width="6"/>`;
	for (const [a, b, c, d] of [[1460, 326, 1420, 380], [1380, 440, 1350, 510], [1300, 510, 1260, 590], [1200, 590, 1130, 670], [1060, 670, 980, 750], [1040, 750, 960, 830], [900, 830, 860, 900]])
		s += `<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${p.stone}" stroke-width="5"/>`;
	// Beds, boulders and lights.
	s += rock(1560, 470, 70, p) + rock(1010, 560, 54, p) + rock(1500, 760, 90, p);
	s += bush(1700, 440, 130, p, 7) + bush(1900, 520, 110, p, 0) + bush(880, 470, 100, p, 6);
	s += fern(1620, 800, 130, p) + fern(600, 640, 110, p) + bush(520, 760, 150, p, 9) + fern(390, 880, 140, p);
	s += bush(1660, 900, 150, p, 10) + fern(2060, 700, 120, p);
	for (const [x, y, h] of [[1230, 450, 40], [1470, 610, 62], [690, 800, 90]]) s += lamp(x, y, h, p);
	// The corner of the house on the left, with a lit window.
	s += shingles([[0, 0], [330, 0], [250, 760], [0, 860]], p, 18);
	s += `<polygon points="${pts([[70, 120], [250, 110], [236, 380], [70, 400]])}" fill="${p.wall2}"/><polygon points="${pts([[86, 136], [236, 128], [224, 366], [86, 384]])}" fill="${p.window}" opacity="${p.glow ? 0.95 : 0.6}"/>`;
	s += `<line x1="160" y1="132" x2="156" y2="375" stroke="${p.wall2}" stroke-width="8"/>`;
	if (p.glow) s += `<ellipse cx="330" cy="560" rx="330" ry="130" fill="url(#pool)"/>`;
	// Wooden steps in the near right corner.
	s += planks([[1820, 820], [2400, 760], [2400, 900], [1760, 900]], [[[1800, 850], [2400, 800]], [[1780, 880], [2400, 850]]], p);
	s += `<rect x="1830" y="690" width="22" height="140" fill="${p.wood2}"/><polygon points="${pts([[1822, 690], [2400, 610], [2400, 634], [1826, 712]])}" fill="${p.wood2}"/>`;
	return s;
}

function gate(p) {
	const W = 2400;
	let s = `<rect width="${W}" height="230" fill="url(#sky)"/>`;
	s += `<path d="M0 180 Q500 110 1000 160 T2400 130 V230 H0Z" fill="${p.far2}"/>`;
	s += pines(0, W, 226, 150, p.pine, 140, 8);
	s += `<rect y="220" width="${W}" height="90" fill="${p.gravel}"/><rect y="220" width="${W}" height="8" fill="${p.leaf2}"/>`;
	for (let x = 30; x < W; x += 190) s += `<ellipse cx="${x}" cy="${262 + (x % 5) * 6}" rx="26" ry="4" fill="${p.joint}" opacity=".5"/>`;
	s += `<rect y="396" width="${W}" height="504" fill="url(#lawn)"/>`;
	// The side path, from the gate to the camera.
	s += `<polygon points="${pts([[1050, 300], [1350, 300], [1760, 900], [640, 900]])}" fill="${p.gravel}"/>`;
	for (const [x, y] of [[1150, 440], [1290, 520], [1050, 600], [1320, 680], [980, 760], [1420, 820], [1160, 860], [900, 880]]) s += `<ellipse cx="${x}" cy="${y}" rx="${30 + (y - 400) * 0.06}" ry="${5 + (y - 400) * 0.012}" fill="${p.joint}" opacity=".45"/>`;
	// The fence with its open gate.
	const board = (x0, x1) => {
		let out = `<rect x="${x0}" y="270" width="${x1 - x0}" height="134" fill="${p.fence}"/>`;
		for (let x = x0; x < x1; x += 42) out += `<line x1="${x}" y1="270" x2="${x}" y2="404" stroke="${p.fence2}" stroke-width="4"/>`;
		return out + `<rect x="${x0}" y="292" width="${x1 - x0}" height="10" fill="${p.fence2}"/><rect x="${x0}" y="372" width="${x1 - x0}" height="10" fill="${p.fence2}"/>`;
	};
	s += board(0, 1040) + board(1360, 2100);
	s += `<rect x="1030" y="250" width="24" height="160" fill="${p.fence2}"/><rect x="1346" y="250" width="24" height="160" fill="${p.fence2}"/>`;
	s += `<polygon points="${pts([[1370, 262], [1560, 300], [1560, 452], [1370, 404]])}" fill="${p.fence}"/><polygon points="${pts([[1370, 262], [1560, 300], [1560, 312], [1370, 276]])}" fill="${p.fence2}"/>`;
	for (const x of [1420, 1470, 1520]) s += `<line x1="${x}" y1="${262 + (x - 1370) * 0.2}" x2="${x}" y2="${404 + (x - 1370) * 0.25}" stroke="${p.fence2}" stroke-width="4"/>`;
	// Two bins, pots and beds on the left.
	[[300, 0], [450, 1]].forEach(([x, i]) => {
		s += `<ellipse cx="${x + 60}" cy="770" rx="80" ry="14" fill="${p.shade}"/><polygon points="${pts([[x, 560], [x + 120, 560], [x + 108, 770], [x + 12, 770]])}" fill="${p.bin[i]}"/>`;
		s += `<rect x="${x - 8}" y="540" width="136" height="26" rx="8" fill="${p.bin[i]}"/><rect x="${x - 8}" y="558" width="136" height="6" fill="#00000030"/><circle cx="${x + 22}" cy="768" r="12" fill="#20222e"/>`;
	});
	s += bush(160, 520, 130, p, 8) + fern(660, 560, 90, p) + bush(760, 470, 80, p, 5) + bush(1700, 520, 110, p, 7) + fern(1880, 640, 110, p) + rock(1640, 640, 50, p);
	s += bush(200, 880, 170, p, 9) + fern(560, 900, 120, p);
	for (const [x, y, h] of [[1010, 470, 44], [1500, 600, 60], [760, 800, 86]]) s += lamp(x, y, h, p);
	// The side of the house on the right, with a wall light.
	s += shingles([[2050, 0], [2400, 0], [2400, 900], [2130, 760]], p, 18);
	s += `<rect x="2150" y="300" width="34" height="50" rx="6" fill="${p.glow ? p.lamp : '#e9e6dc'}"/><rect x="2144" y="290" width="46" height="12" rx="4" fill="#20222e"/>`;
	if (p.glow) s += `<circle cx="2167" cy="330" r="120" fill="url(#halo)"/><ellipse cx="1950" cy="720" rx="330" ry="110" fill="url(#pool)"/>`;
	return s;
}

// The tree on the porch camera's lawn stands in front of whoever walks behind
// it on the pavement: a figure whose feet are above `depth` is drawn first.
function porchTree(p) {
	let s = '';
	s += `<ellipse cx="1640" cy="560" rx="170" ry="26" fill="${p.shade}"/>`;
	s += `<path d="M1615 560 L1628 330 L1652 330 L1668 560Z" fill="${p.trunk}"/>`;
	for (const [dx, dy, rad, tone] of [[-110, 40, 100, 1], [100, 30, 110, 0], [0, -40, 135, 1], [-60, -100, 100, 0], [70, -110, 96, 1], [10, 60, 110, 0]])
		s += `<circle cx="${1640 + dx}" cy="${250 + dy}" r="${rad}" fill="${tone ? p.leaf : p.leaf2}"/>`;
	return s;
}

const VIEWS = { porch, garden, gate };
const IN_FRONT = { porch: { depth: 0.622, draw: porchTree } };

// --- The figures ----------------------------------------------------------

/** Clothes and colours by name. An unknown look is drawn as `visitor`. */
export const LOOKS = {
	robin: { coat: '#d9a441', legs: '#2f3b57', skin: '#e0b08c', hair: '#3a2a22' },
	mara: { coat: '#2f8f8a', legs: '#3b3550', skin: '#c98f6b', hair: '#1f1a1a', long: true },
	courier: { coat: '#e2632f', legs: '#2c2f3a', skin: '#d9a98a', hair: '#2a2420', cap: '#2c2f3a', stripe: '#f2efe6' },
	visitor: { coat: '#6d7890', legs: '#32384a', skin: '#d6a585', hair: '#4a3a2c' },
	hooded: { coat: '#3a3f50', legs: '#2a2d38', skin: '#b9937a', hair: '#3a3f50', hood: true },
	neighbour: { coat: '#b54a5e', legs: '#3d4a66', skin: '#e3b796', hair: '#8a8f99' }
};

function person({ box, look = 'visitor', phase = 0, facing = 1, carry = false }, [W, H]) {
	const c = LOOKS[look] ?? LOOKS.visitor;
	const x0 = box[0] * W, y1 = box[3] * H, h = (box[3] - box[1]) * H, w = (box[2] - box[0]) * W;
	const cx = x0 + w / 2, u = h / 100;
	const swing = Math.sin(phase) * 9 * u, lift = Math.abs(Math.cos(phase)) * 3 * u;
	const line = (ax, ay, bx, by, width, colour) => `<line x1="${r(ax)}" y1="${r(ay)}" x2="${r(bx)}" y2="${r(by)}" stroke="${colour}" stroke-width="${r(width)}" stroke-linecap="round"/>`;
	let s = `<ellipse cx="${r(cx)}" cy="${r(y1)}" rx="${r(17 * u)}" ry="${r(4 * u)}" fill="#00000045"/>`;
	s += line(cx - 4 * u, y1 - 46 * u, cx - swing, y1 - 4 * u - (swing > 0 ? lift : 0), 9 * u, c.legs);
	s += line(cx + 4 * u, y1 - 46 * u, cx + swing, y1 - 4 * u - (swing < 0 ? lift : 0), 9 * u, c.legs);
	s += line(cx - 9 * u * facing, y1 - 74 * u, cx - 9 * u * facing + swing * 0.8, y1 - 50 * u, 7 * u, c.coat);
	s += `<rect x="${r(cx - 12 * u)}" y="${r(y1 - 82 * u)}" width="${r(24 * u)}" height="${r(40 * u)}" rx="${r(9 * u)}" fill="${c.coat}"/>`;
	if (c.stripe) s += `<rect x="${r(cx - 12 * u)}" y="${r(y1 - 64 * u)}" width="${r(24 * u)}" height="${r(4 * u)}" fill="${c.stripe}"/>`;
	const hand = [cx + 9 * u * facing + (carry ? 5 * u * facing : -swing * 0.8), y1 - (carry ? 56 : 50) * u];
	s += line(cx + 9 * u * facing, y1 - 74 * u, hand[0], hand[1], 7 * u, c.coat);
	if (carry) s += `<rect x="${r(hand[0] - 8 * u + 6 * u * facing)}" y="${r(hand[1] - 9 * u)}" width="${r(18 * u)}" height="${r(14 * u)}" rx="${r(1.5 * u)}" fill="#c9a06c"/><rect x="${r(hand[0] - 1 * u + 6 * u * facing)}" y="${r(hand[1] - 9 * u)}" width="${r(4 * u)}" height="${r(14 * u)}" fill="#a57f4f"/>`;
	s += `<circle cx="${r(cx)}" cy="${r(y1 - 90 * u)}" r="${r(8.5 * u)}" fill="${c.skin}"/>`;
	s += `<circle cx="${r(cx + 3.6 * u * facing)}" cy="${r(y1 - 90 * u)}" r="${r(1.1 * u)}" fill="#2a2420"/><circle cx="${r(cx - 0.6 * u * facing)}" cy="${r(y1 - 90 * u)}" r="${r(1.1 * u)}" fill="#2a2420"/>`;
	if (c.hood) s += `<path d="M${r(cx - 10 * u)} ${r(y1 - 84 * u)} A${r(10 * u)} ${r(11 * u)} 0 1 1 ${r(cx + 10 * u)} ${r(y1 - 84 * u)} L${r(cx + 6 * u * facing + 3 * u)} ${r(y1 - 90 * u)} A${r(6 * u)} ${r(7 * u)} 0 1 0 ${r(cx + 6 * u * facing - 9 * u * facing - 3 * u * facing)} ${r(y1 - 84 * u)}Z" fill="${c.coat}"/>`;
	else {
		s += `<path d="M${r(cx - 8.5 * u)} ${r(y1 - 91 * u)} A${r(8.5 * u)} ${r(8.5 * u)} 0 0 1 ${r(cx + 8.5 * u)} ${r(y1 - 91 * u)} L${r(cx + 8.5 * u * (facing > 0 ? 0.2 : 1))} ${r(y1 - 93 * u)} L${r(cx - 8.5 * u * (facing > 0 ? 1 : 0.2))} ${r(y1 - 93 * u)}Z" fill="${c.hair}"/>`;
		if (c.long) s += `<rect x="${r(cx - (facing > 0 ? 9.5 : -4.5) * u)}" y="${r(y1 - 93 * u)}" width="${r(5 * u)}" height="${r(13 * u)}" rx="${r(2.5 * u)}" fill="${c.hair}"/>`;
		if (c.cap) s += `<path d="M${r(cx - 9 * u)} ${r(y1 - 93 * u)} A${r(9 * u)} ${r(8 * u)} 0 0 1 ${r(cx + 9 * u)} ${r(y1 - 93 * u)}Z" fill="${c.cap}"/><rect x="${r(cx + (facing > 0 ? 2 : -14) * u)}" y="${r(y1 - 95 * u)}" width="${r(12 * u)}" height="${r(3 * u)}" rx="${r(1.5 * u)}" fill="${c.cap}"/>`;
	}
	return s;
}

function animal({ box, look = 'cat', phase = 0, facing = 1 }, [W, H]) {
	const x0 = box[0] * W, y1 = box[3] * H, h = (box[3] - box[1]) * H, w = (box[2] - box[0]) * W;
	const dog = look === 'dog';
	const coat = dog ? '#7a5236' : '#e0883a', dark = dog ? '#5c3c27' : '#b9621f', light = dog ? '#a27653' : '#f6e3cf';
	const f = facing, cx = x0 + w / 2;
	const X = (k) => r(cx + (k - 0.5) * w * f), Y = (k) => r(y1 - h * (1 - k));
	const step = Math.sin(phase) * w * 0.05;
	const leg = (k, d) => `<line x1="${X(k)}" y1="${Y(0.62)}" x2="${r(+X(k) + d)}" y2="${r(y1 - h * 0.02)}" stroke="${dog ? coat : dark}" stroke-width="${r(w * (dog ? 0.07 : 0.055))}" stroke-linecap="round"/>`;
	let s = `<ellipse cx="${r(cx)}" cy="${r(y1)}" rx="${r(w * 0.42)}" ry="${r(h * 0.06)}" fill="#00000045"/>`;
	// The tail: up and curled for the cat, out behind for the dog.
	s += dog
		? `<path d="M${X(0.16)} ${Y(0.5)} Q${X(0.03)} ${Y(0.36)} ${X(0.02)} ${Y(0.2)}" stroke="${coat}" stroke-width="${r(w * 0.06)}" stroke-linecap="round" fill="none"/>`
		: `<path d="M${X(0.18)} ${Y(0.55)} C${X(0.02)} ${Y(0.5)} ${X(0.0)} ${Y(0.12)} ${X(0.16)} ${Y(0.05)}" stroke="${coat}" stroke-width="${r(w * 0.07)}" stroke-linecap="round" fill="none"/><path d="M${X(0.1)} ${Y(0.1)} L${X(0.16)} ${Y(0.05)}" stroke="${light}" stroke-width="${r(w * 0.07)}" stroke-linecap="round"/>`;
	s += leg(0.24, step) + leg(0.7, -step);
	s += `<ellipse cx="${X(0.44)}" cy="${Y(0.56)}" rx="${r(w * 0.3)}" ry="${r(h * 0.19)}" fill="${coat}"/>`;
	s += leg(0.3, -step) + leg(0.64, step);
	if (!dog) for (const k of [0.3, 0.42, 0.54]) s += `<path d="M${X(k)} ${Y(0.38)} Q${X(k + 0.03)} ${Y(0.5)} ${X(k)} ${Y(0.62)}" stroke="${dark}" stroke-width="${r(w * 0.03)}" fill="none" stroke-linecap="round"/>`;
	s += `<ellipse cx="${X(0.66)}" cy="${Y(0.66)}" rx="${r(w * 0.09)}" ry="${r(h * 0.1)}" fill="${light}"/>`;
	// The head.
	s += `<circle cx="${X(0.8)}" cy="${Y(0.36)}" r="${r(h * (dog ? 0.2 : 0.19))}" fill="${coat}"/>`;
	if (dog) s += `<ellipse cx="${X(0.93)}" cy="${Y(0.42)}" rx="${r(w * 0.07)}" ry="${r(h * 0.09)}" fill="${light}"/><ellipse cx="${X(0.72)}" cy="${Y(0.34)}" rx="${r(w * 0.045)}" ry="${r(h * 0.16)}" fill="${dark}"/><circle cx="${X(0.985)}" cy="${Y(0.4)}" r="${r(h * 0.035)}" fill="#20222e"/>`;
	else s += `<polygon points="${X(0.7)},${Y(0.26)} ${X(0.72)},${Y(0.04)} ${X(0.8)},${Y(0.2)}" fill="${coat}"/><polygon points="${X(0.82)},${Y(0.2)} ${X(0.9)},${Y(0.04)} ${X(0.92)},${Y(0.27)}" fill="${coat}"/><ellipse cx="${X(0.86)}" cy="${Y(0.44)}" rx="${r(w * 0.05)}" ry="${r(h * 0.07)}" fill="${light}"/>`;
	s += `<circle cx="${X(0.85)}" cy="${Y(0.33)}" r="${r(h * 0.028)}" fill="#20222e"/>`;
	return s;
}

const PAINT = { blue: '#3f6fb5', red: '#b5483f', white: '#e6e8ee', grey: '#7d8496', green: '#3f8a6a', black: '#2b2f3c' };

function vehicle({ box, look = 'blue', facing = 1, view = 'side', lights = false }, [W, H]) {
	const x0 = box[0] * W, y0 = box[1] * H, w = (box[2] - box[0]) * W, h = (box[3] - box[1]) * H;
	const paint = PAINT[look] ?? PAINT.blue, glass = '#a8c4dc', tyre = '#1d1f28';
	const van = look === 'van';
	if (view === 'rear') {
		// Parked, seen from behind and above.
		let s = `<ellipse cx="${r(x0 + w / 2)}" cy="${r(y0 + h * 0.97)}" rx="${r(w * 0.52)}" ry="${r(h * 0.07)}" fill="#00000050"/>`;
		s += `<rect x="${r(x0 + w * 0.06)}" y="${r(y0 + h * 0.78)}" width="${r(w * 0.16)}" height="${r(h * 0.2)}" rx="${r(w * 0.04)}" fill="${tyre}"/><rect x="${r(x0 + w * 0.78)}" y="${r(y0 + h * 0.78)}" width="${r(w * 0.16)}" height="${r(h * 0.2)}" rx="${r(w * 0.04)}" fill="${tyre}"/>`;
		s += `<path d="M${r(x0 + w * 0.2)} ${r(y0 + h * 0.4)} L${r(x0 + w * 0.26)} ${r(y0 + h * 0.06)} Q${r(x0 + w * 0.5)} ${r(y0 - h * 0.02)} ${r(x0 + w * 0.74)} ${r(y0 + h * 0.06)} L${r(x0 + w * 0.8)} ${r(y0 + h * 0.4)}Z" fill="${paint}"/>`;
		s += `<path d="M${r(x0 + w * 0.26)} ${r(y0 + h * 0.36)} L${r(x0 + w * 0.3)} ${r(y0 + h * 0.12)} Q${r(x0 + w * 0.5)} ${r(y0 + h * 0.06)} ${r(x0 + w * 0.7)} ${r(y0 + h * 0.12)} L${r(x0 + w * 0.74)} ${r(y0 + h * 0.36)}Z" fill="${glass}"/>`;
		s += `<rect x="${r(x0 + w * 0.03)}" y="${r(y0 + h * 0.36)}" width="${r(w * 0.94)}" height="${r(h * 0.5)}" rx="${r(w * 0.1)}" fill="${paint}"/>`;
		s += `<rect x="${r(x0 + w * 0.03)}" y="${r(y0 + h * 0.68)}" width="${r(w * 0.94)}" height="${r(h * 0.12)}" rx="${r(w * 0.04)}" fill="#00000030"/>`;
		s += `<rect x="${r(x0 + w * 0.08)}" y="${r(y0 + h * 0.46)}" width="${r(w * 0.2)}" height="${r(h * 0.1)}" rx="${r(w * 0.03)}" fill="#e0533f"/><rect x="${r(x0 + w * 0.72)}" y="${r(y0 + h * 0.46)}" width="${r(w * 0.2)}" height="${r(h * 0.1)}" rx="${r(w * 0.03)}" fill="#e0533f"/>`;
		s += `<rect x="${r(x0 + w * 0.38)}" y="${r(y0 + h * 0.56)}" width="${r(w * 0.24)}" height="${r(h * 0.09)}" rx="${r(w * 0.015)}" fill="#e9e9ee"/>`;
		return s;
	}
	const X = (k) => r(x0 + (facing > 0 ? k : 1 - k) * w), Y = (k) => r(y0 + k * h);
	let s = `<ellipse cx="${r(x0 + w / 2)}" cy="${Y(0.98)}" rx="${r(w * 0.5)}" ry="${r(h * 0.07)}" fill="#00000050"/>`;
	if (van) {
		s += `<path d="M${X(0.02)} ${Y(0.84)} V${Y(0.1)} Q${X(0.02)} ${Y(0.04)} ${X(0.06)} ${Y(0.04)} H${X(0.74)} L${X(0.9)} ${Y(0.4)} L${X(0.985)} ${Y(0.5)} V${Y(0.84)}Z" fill="${PAINT.white}"/>`;
		s += `<path d="M${X(0.7)} ${Y(0.12)} H${X(0.75)} L${X(0.88)} ${Y(0.42)} H${X(0.7)}Z" fill="${glass}"/>`;
		s += `<rect x="${r(Math.min(+X(0.02), +X(0.66)))}" y="${Y(0.5)}" width="${r(w * 0.64)}" height="${r(h * 0.1)}" fill="#e2632f"/>`;
	} else {
		s += `<path d="M${X(0.02)} ${Y(0.84)} V${Y(0.52)} Q${X(0.03)} ${Y(0.44)} ${X(0.14)} ${Y(0.42)} L${X(0.27)} ${Y(0.1)} Q${X(0.29)} ${Y(0.05)} ${X(0.36)} ${Y(0.05)} H${X(0.62)} Q${X(0.68)} ${Y(0.05)} ${X(0.72)} ${Y(0.12)} L${X(0.84)} ${Y(0.42)} Q${X(0.985)} ${Y(0.46)} ${X(0.985)} ${Y(0.62)} V${Y(0.84)}Z" fill="${paint}"/>`;
		s += `<path d="M${X(0.2)} ${Y(0.42)} L${X(0.31)} ${Y(0.14)} H${X(0.47)} V${Y(0.42)}Z" fill="${glass}"/><path d="M${X(0.5)} ${Y(0.14)} H${X(0.63)} Q${X(0.67)} ${Y(0.14)} ${X(0.7)} ${Y(0.2)} L${X(0.78)} ${Y(0.42)} H${X(0.5)}Z" fill="${glass}"/>`;
	}
	s += `<rect x="${r(x0 + w * 0.02)}" y="${Y(0.74)}" width="${r(w * 0.965)}" height="${r(h * 0.1)}" fill="#00000030"/>`;
	for (const k of [0.2, 0.78]) s += `<circle cx="${X(k)}" cy="${Y(0.82)}" r="${r(h * 0.17)}" fill="${tyre}"/><circle cx="${X(k)}" cy="${Y(0.82)}" r="${r(h * 0.07)}" fill="#8b90a0"/>`;
	s += `<rect x="${r(Math.min(+X(0.94), +X(0.985)))}" y="${Y(0.52)}" width="${r(w * 0.045)}" height="${r(h * 0.1)}" rx="2" fill="${lights ? '#fff3c4' : '#e9e6dc'}"/><rect x="${r(Math.min(+X(0.02), +X(0.05)))}" y="${Y(0.5)}" width="${r(w * 0.03)}" height="${r(h * 0.1)}" rx="2" fill="#e0533f"/>`;
	if (lights) s += `<polygon points="${X(0.985)},${Y(0.5)} ${X(1.5)},${Y(0.62)} ${X(1.5)},${Y(1.02)} ${X(0.985)},${Y(0.66)}" fill="#fff3c4" opacity=".22"/>`;
	return s;
}

function parcel({ box }, [W, H]) {
	const x0 = box[0] * W, y0 = box[1] * H, w = (box[2] - box[0]) * W, h = (box[3] - box[1]) * H;
	return `<ellipse cx="${r(x0 + w / 2)}" cy="${r(y0 + h)}" rx="${r(w * 0.6)}" ry="${r(h * 0.14)}" fill="#00000040"/><rect x="${r(x0)}" y="${r(y0)}" width="${r(w)}" height="${r(h)}" rx="${r(w * 0.06)}" fill="#c9a06c"/><rect x="${r(x0 + w * 0.42)}" y="${r(y0)}" width="${r(w * 0.16)}" height="${r(h)}" fill="#a57f4f"/><rect x="${r(x0)}" y="${r(y0)}" width="${r(w)}" height="${r(h * 0.2)}" fill="#ffffff22"/>`;
}

const FIGURES = { person, animal, vehicle, object: parcel };

/**
 * The figures of a picture as SVG, back to front: those behind the view's
 * tree, and those in front of it (all of them where there is no tree).
 */
export function figures(camera, actors) {
	const size = CAMERAS[camera].size;
	const depth = IN_FRONT[camera]?.depth ?? 0;
	const drawn = (list) => list.toSorted((a, b) => a.box[3] - b.box[3]).map((actor) => FIGURES[actor.kind](actor, size)).join('');
	return { behind: drawn(actors.filter((a) => a.box[3] < depth)), front: drawn(actors.filter((a) => a.box[3] >= depth)) };
}

function defs(p) {
	return `<defs>
		<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${p.sky[0]}"/><stop offset="1" stop-color="${p.sky[1]}"/></linearGradient>
		<linearGradient id="lawn" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${p.lawn[0]}"/><stop offset="1" stop-color="${p.lawn[1]}"/></linearGradient>
		<linearGradient id="water" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${p.water[1]}"/><stop offset="1" stop-color="${p.water[0]}"/></linearGradient>
		<radialGradient id="halo"><stop offset="0" stop-color="${p.lamp}" stop-opacity=".75"/><stop offset="1" stop-color="${p.lamp}" stop-opacity="0"/></radialGradient>
		<radialGradient id="pool"><stop offset="0" stop-color="${p.lamp}" stop-opacity=".34"/><stop offset="1" stop-color="${p.lamp}" stop-opacity="0"/></radialGradient>
		<radialGradient id="reach" cx=".5" cy=".75" r=".75"><stop offset="0" stop-color="#000" stop-opacity="0"/><stop offset=".55" stop-color="#000" stop-opacity=".25"/><stop offset="1" stop-color="#000" stop-opacity=".82"/></radialGradient>
		<filter id="grey" color-interpolation-filters="sRGB"><feColorMatrix type="matrix" values=".27 .5 .1 0 -.02  .27 .5 .1 0 -.02  .27 .5 .1 0 -.02  0 0 0 1 0"/></filter>
	</defs>`;
}

/** The view without figures, as the inside of an SVG, and what stands in front of the figures behind it. */
export function backdrop(camera, light) {
	const p = PALETTES[light] ?? PALETTES.day;
	return { back: defs(p) + VIEWS[camera](p), tree: IN_FRONT[camera]?.draw(p) ?? '' };
}

/**
 * One picture as an SVG document.
 * @param {'porch' | 'garden' | 'gate'} camera
 * @param {{ light?: 'day' | 'dusk' | 'night', actors?: object[], crop?: number[], width?: number }} [how]
 *   `crop` is the part of the picture to show, as [x0, y0, x1, y1] in parts of it.
 */
export function draw(camera, { light = 'day', actors = [], crop = [0, 0, 1, 1], width = 1920 } = {}) {
	const [W, H] = CAMERAS[camera].size;
	const box = [crop[0] * W, crop[1] * H, (crop[2] - crop[0]) * W, (crop[3] - crop[1]) * H];
	const height = Math.round((width * box[3]) / box[2]);
	const night = light === 'night';
	const view = backdrop(camera, light), drawn = figures(camera, actors);
	return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="${box.map(r).join(' ')}" preserveAspectRatio="none">
		<g${night ? ' filter="url(#grey)"' : ''}>${view.back}<g id="behind">${drawn.behind}</g>${view.tree}<g id="front">${drawn.front}</g></g>
		${night ? `<rect width="${W}" height="${H}" fill="url(#reach)"/>` : ''}
	</svg>`;
}

/** The size in pixels of a picture `width` wide. */
export const sized = (camera, width, crop = [0, 0, 1, 1]) => {
	const [W, H] = CAMERAS[camera].size;
	return [width, Math.round((width * (crop[3] - crop[1]) * H) / ((crop[2] - crop[0]) * W))];
};

/** The box of a figure that stands at (x, y) in parts of the picture: taller the nearer it is. */
export function boxAt(camera, kind, x, y, scale = 1) {
	const { size: [W, H], horizon, grow } = CAMERAS[camera];
	const SHAPES = { person: [1, 0.36], cat: [0.3, 1.5], dog: [0.42, 1.45], car: [0.62, 2.7], van: [0.95, 2.2], parked: [0.74, 1.25], parcel: [0.16, 1.3] };
	const [tall, wide] = SHAPES[kind];
	const h = Math.max(0.02, (y - horizon) * grow * tall * scale);
	const w = (h * H * wide) / W;
	const q = (n) => Math.round(n * 10000) / 10000;
	return [q(x - w / 2), q(y - h), q(x + w / 2), q(y)];
}
