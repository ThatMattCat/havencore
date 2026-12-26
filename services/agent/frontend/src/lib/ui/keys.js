// Whose key is it? One rule for every page that answers the keyboard: a
// press in a field, in a menu, under a dialog, or while a filter chip's menu
// or form is open belongs there and not to the page's list, bar or player.
// An open menu has the keys from the moment it opens, also while the focus is
// still on its chip (the menu takes it a frame later). A small form that a
// button opens in place says so with `data-keys="own"`: a press on any of
// its controls, a button included, is the form's (Esc closes it).

const FIELD = 'input:not([type=checkbox]), textarea, select, [contenteditable]:not([contenteditable=false]), [role=menu], [data-keys=own]';
const OPEN = 'dialog[open], .ui .chip-menu .pop';

/** @param {KeyboardEvent} event */
export function elsewhere(event) {
	const at = event.target;
	return (at instanceof Element && !!at.closest(FIELD)) || !!document.querySelector(OPEN);
}
