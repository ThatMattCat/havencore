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
			{ what: 'Delete the selection, or the event the keys are on. It asks first', keys: ['Delete'] },
			{ what: 'Clear the selection', keys: ['Esc'] }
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
