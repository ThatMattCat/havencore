// How the owner likes to watch an event: which layers are drawn, the view
// and the speed. Remembered in this browser, for every event and camera.

const KEY = 'havencore.cameras.player';
const DEFAULTS = {
	boxes: true, // subjects' boxes with their names
	paths: true,
	zones: true,
	still: false, // parked cars and other things that never moved
	ignored: false, // subjects that stayed inside an ignore area
	live: false, // the live detector's boxes, for checking the analysis
	mode: 'fill', // fill the height and pan, or the whole picture
	follow: true, // keep the chosen subject in the middle
	speed: 1,
	muted: false
};

function stored() {
	try {
		const value = JSON.parse(localStorage.getItem(KEY) ?? '{}');
		// Only known keys of the right kind: an old or edited entry cannot break the player.
		return Object.fromEntries(Object.entries(value ?? {}).filter(([key, v]) => key in DEFAULTS && typeof v === typeof DEFAULTS[key]));
	} catch {
		return {};
	}
}

export const prefs = $state({ ...DEFAULTS, ...(typeof localStorage === 'undefined' ? {} : stored()) });

/** Change one or more preferences and keep them for the next visit. */
export function remember(change) {
	Object.assign(prefs, change);
	try {
		localStorage.setItem(KEY, JSON.stringify(prefs));
	} catch {
		// Private mode or a full store: the choice still holds for this page.
	}
}
