// The keyboard shortcuts of the Events view, as the "?" sheet lists them.
// A part of the page that takes keys adds its section here.

/** @type {{ title: string, keys: { what: string, keys: string[] }[] }[]} */
export const SHORTCUTS = [
	{
		title: 'The list',
		keys: [
			{ what: 'Next and previous event', keys: ['j', 'k'] },
			{ what: 'Open the event', keys: ['Enter', 'o'] },
			{ what: 'Search', keys: ['/'] },
			{ what: 'Clear the search, in its field', keys: ['Esc'] },
			{ what: 'This list', keys: ['?'] }
		]
	},
	{
		title: 'Selecting',
		keys: [
			{ what: 'Select the event, or a folded run', keys: ['x'] },
			{ what: 'Select from the last one to here', keys: ['Shift x', 'Shift click'] },
			{ what: 'Select every listed event that matches', keys: ['Ctrl A'] },
			{ what: 'Delete the selection, or the event the keys are on', keys: ['Delete'] },
			{ what: 'Undo the last delete, while its message offers it', keys: ['Ctrl Z'] },
			{ what: 'Clear the selection', keys: ['Esc'] }
		]
	},
	{
		title: 'The open event',
		keys: [
			{ what: 'It was right, or wrong', keys: ['r', 'w'] },
			{ what: 'Wide player: put the list away, and back', keys: ['t'] },
			{ what: 'Full screen, and back', keys: ['f'] },
			{ what: 'Leave full screen, then the wide player, then the selection, then the event', keys: ['Esc'] }
		]
	},
	{
		title: 'The player',
		keys: [
			{ what: 'Play and pause', keys: ['Space'] },
			{ what: 'Back and forward 1 s, with Shift 5 s', keys: ['←', '→'] },
			{ what: 'The whole picture, or fill and pan', keys: ['z'] },
			{ what: 'Follow the chosen subject', keys: ['c'] },
			{ what: 'Zoom in and out', keys: ['+', '-'] },
			{ what: 'Move a zoomed picture, with Follow off', keys: ['←', '→', '↑', '↓'] },
			{ what: 'Boxes and paths', keys: ['b', 'p'] },
			{ what: 'Choose a subject', keys: ['1', '…', '9'] },
			{ what: 'Sound, when the recording has any', keys: ['m'] }
		]
	}
];

/** Is the key meant for a field, a menu or a dialog, and not for the page? */
export function typing(event) {
	const at = event.target;
	if (!(at instanceof Element)) return false;
	return !!at.closest('input:not([type=checkbox]), textarea, select, [contenteditable]:not([contenteditable=false]), [role=menu]')
		|| !!document.querySelector('dialog[open]');
}

/**
 * What Esc does on the Events page, one step per press, nearest first. A
 * dialog, a menu and a field answer Esc themselves before the page is asked
 * (see `typing`). Then: the player leaves the full screen, the list comes
 * back beside a wide player, a selection is cleared, the open event closes.
 * @param {{ full?: boolean, theatre?: boolean, selected?: boolean, open?: boolean }} state
 * @returns {'full' | 'theatre' | 'selection' | 'event' | ''}
 */
export function escapeStep({ full = false, theatre = false, selected = false, open = false } = {}) {
	if (full) return 'full';
	if (theatre) return 'theatre';
	if (selected) return 'selection';
	return open ? 'event' : '';
}
