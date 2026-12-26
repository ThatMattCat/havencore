// The first paint waits for the dashboard's font, 300 ms at most. Text first
// set in a stand-in font is wider: a row of chips wrapped one way and, a
// frame later, the other, and the whole list under it moved.
const FAMILY = 'DM Sans Variable';
const declared = () => [...document.fonts].some((face) => face.family.replaceAll('"', '') === FAMILY);

// The font is declared by the layout's stylesheet, which arrives beside this
// file and often after it. Its link's load event says when (seen from the
// head, since a load event does not bubble).
function declaration() {
	if (declared()) return Promise.resolve();
	return new Promise((done) => {
		const check = () => {
			if (!declared()) return;
			document.head.removeEventListener('load', check, true);
			done();
		};
		document.head.addEventListener('load', check, true);
	});
}

export async function load() {
	if (typeof document === 'undefined' || !document.fonts?.load) return {};
	await Promise.race([
		declaration().then(() => document.fonts.load(`14px "${FAMILY}"`)).catch(() => {}),
		new Promise((done) => setTimeout(done, 300))
	]);
	return {};
}
