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
			{ what: 'Clear the search', keys: ['Esc'] },
			{ what: 'This list', keys: ['?'] }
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
