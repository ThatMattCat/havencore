<script>
	import { goto } from '$app/navigation';
	import { tick } from 'svelte';
	import { Search, CornerDownLeft, X } from '$lib/icons';
	import { destinations } from '$lib/navigation';

	let dialog;
	let input;
	let query = $state('');
	let cursor = $state(0);
	let matches = $derived(destinations.filter(item =>
		query.toLowerCase().trim().split(/\s+/).every(term =>
			[item.label.toLowerCase(), item.href, item.keywords].some(field => field.includes(term))
		)
	));

	export function open() {
		query = '';
		cursor = 0;
		dialog.showModal();
		input.focus();
		dialog.querySelector('ul').scrollTop = 0;
	}

	async function navigate(event) {
		if (event.isComposing || !matches.length) return;
		if (event.key === 'Enter') {
			event.preventDefault();
			dialog.close();
			goto(matches[cursor].href);
		}
		if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
			event.preventDefault();
			cursor = (cursor + (event.key === 'ArrowDown' ? 1 : -1) + matches.length) % matches.length;
			await tick();
			document.getElementById('dest-' + cursor)?.scrollIntoView({ block: 'nearest' });
		}
	}
</script>

<dialog bind:this={dialog} aria-label="Find a page" onclick={event => { if (event.target === dialog) dialog.close(); }}>
	<div class="field">
		<Search size={20} />
		<input bind:this={input} bind:value={query} oninput={() => cursor = 0} onkeydown={navigate}
			aria-label="Search pages" placeholder="Search pages…" role="combobox" aria-expanded="true"
			aria-controls="destinations" aria-activedescendant={matches.length ? 'dest-' + cursor : undefined} />
		<button aria-label="Close search" onclick={() => dialog.close()}><X size={19} /></button>
	</div>
	<ul id="destinations" role="listbox" aria-label="Pages">
		{#each matches as item, index}
			<li id={'dest-' + index} role="option" aria-selected={index === cursor}>
				<a href={item.href} tabindex="-1" onclick={() => dialog.close()}>
					<item.icon size={19} /> {item.label}
					{#if index === cursor}<CornerDownLeft size={16} />{/if}
				</a>
			</li>
		{/each}
	</ul>
	{#if !matches.length}<p role="status">No matching pages. Try a different name.</p>{/if}
</dialog>

<style>
	dialog { width: min(92vw, 510px); margin: min(14dvh, 130px) auto auto; }
	.field { display: flex; align-items: center; gap: 14px; color: var(--muted); padding: 12px 16px 12px 22px; border-bottom: 1px solid var(--edge); }
	input { background: transparent; font-size: 17px; border: none; outline: none; flex: 1; }
	button { padding: 9px; display: flex; border-radius: 10px; }
	ul { list-style: none; padding: 8px; max-height: 52dvh; overflow: auto; }
	a { display: flex; align-items: center; gap: 14px; padding: 13px 14px; font-size: 15px; color: var(--text); border-radius: 10px; }
	a:hover, button:hover { background: var(--hover); }
	li[aria-selected=true] a { color: var(--accent); background: var(--selected); }
	a :global(svg:nth-child(2)) { margin-left: auto; }
	p { color: var(--muted); padding: 12px 20px 30px; text-align: center; }
</style>
