<script>
	// Filter chips with counts. Flat chips for a group of up to four fixed
	// options; a menu chip for a group that grows (people, cameras, places).
	// "Or" within a group, "and" between groups; a count of 0 dims a chip.
	// The page keeps `chosen` (and puts it in the address with chips.js).
	import { ChevronDown, X } from '$lib/icons';
	import { any, toggle } from './chips.js';

	let {
		groups, // [{ id, label, menu, icon, note, options: [{ value, label, tone, hollow, icon }] }]
		chosen = {}, // { groupId: [values] }
		counts = null, // { groupId: { value: n } }, from chips.js counts()
		pending = false, // the counts are on their way: keep their place
		remember = '', // a name for these chips: their last counts are kept under it, and hold that width while the next are on their way
		label = 'Filters',
		onchange, // (chosen) => void
		clear = true, // offer "Clear filters" here (off for all but one of several rows of chips)
		dirty = false, // something outside `chosen` is set that "Clear filters" also clears
		onclear = null, // () => void, when it clears more than `chosen`
		lead, // a snippet for the page's one saved combination, shown first
		tail // a snippet for a choice of the page's own after the groups, such as "Corrected by you"
	} = $props();

	let open = $state(''); // the id of the open menu
	let root;

	const count = (group, option) => counts?.[group.id]?.[option.value];

	// The numbers shown last time, for the flat chips only (a menu's options
	// are names). A count's place is as wide as that number until the new one
	// is here, so the chips after it, and the row, do not move.
	const KEY = 'havencore.chips.';
	function recall() {
		try {
			return JSON.parse((remember && localStorage.getItem(KEY + remember)) || 'null');
		} catch {
			return null;
		}
	}
	const last = recall();
	const was = (group, option) => Number(last?.[group.id]?.[option.value] ?? 0).toLocaleString('en');
	$effect(() => {
		if (!remember || !counts) return;
		const flat = Object.fromEntries(groups.filter((group) => !group.menu).map((group) => [group.id, Object.fromEntries(group.options.map((option) => [option.value, count(group, option) ?? 0]))]));
		try {
			localStorage.setItem(KEY + remember, JSON.stringify(flat));
		} catch {
			// Without storage a count's place is one digit wide.
		}
	});
	const picked = (group) => chosen[group.id] ?? [];
	const set = (group, option) => onchange(toggle(chosen, group.id, option.value));

	// A menu chip shows its one choice, or how many are chosen.
	function summary(group) {
		const values = picked(group);
		if (values.length === 1) return group.options.find((option) => option.value === values[0])?.label ?? values[0];
		return values.length ? String(values.length) : '';
	}

	async function show(group, event) {
		open = open === group.id ? '' : group.id;
		if (!open) return;
		const chip = event.currentTarget;
		await Promise.resolve();
		requestAnimationFrame(() => chip.parentElement.querySelector('[role=menuitemcheckbox]')?.focus());
	}

	function close(focus = true) {
		const chip = open && root?.querySelector(`[data-menu="${CSS.escape(open)}"]`);
		open = '';
		if (focus) chip?.focus();
	}

	// Arrow keys move in the menu; Esc closes it and returns to the chip.
	function menuKeys(event) {
		const items = [...event.currentTarget.querySelectorAll('[role=menuitemcheckbox]')];
		const at = items.indexOf(document.activeElement);
		const to = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: items.length - 1 }[event.key];
		if (event.key === 'Escape') {
			event.preventDefault();
			event.stopPropagation();
			close();
		} else if (to !== undefined) {
			event.preventDefault();
			items[(to + items.length) % items.length]?.focus();
		} else if (event.key === 'Tab') close(false);
	}

	function outside(event) {
		if (open && !event.target.closest?.('.chip-menu')) close(false);
	}

	// Esc closes the open menu wherever the focus is: it is still on the chip
	// for a frame after the menu opens, and may never have moved into it.
	function escape(event) {
		if (event.key !== 'Escape' || !open || event.defaultPrevented) return;
		event.preventDefault();
		close();
	}
</script>

<svelte:window onpointerdown={outside} onkeydown={escape} />

<div class="ui chips" role="group" aria-label={label} bind:this={root}>
	{@render lead?.()}
	{#each groups as group (group.id)}
		{#if group.menu}
			{@const values = picked(group)}
			<div class="chip-menu">
				<button
					class="chip menu" data-menu={group.id} aria-haspopup="true" aria-expanded={open === group.id}
					aria-pressed={values.length > 0} onclick={(event) => show(group, event)}
				>
					{#if group.icon}<group.icon aria-hidden="true" />{/if}
					{group.label}{#if values.length}<b>{summary(group)}</b>{/if}
					<ChevronDown aria-hidden="true" />
				</button>
				{#if open === group.id}
					<!-- svelte-ignore a11y_no_static_element_interactions -->
					<div class="menu-shade" aria-hidden="true" onpointerdown={() => close(false)}></div>
					<!-- svelte-ignore a11y_interactive_supports_focus -->
					<div class="pop" role="menu" aria-label={group.label} onkeydown={menuKeys}>
						<div class="pop-head" role="presentation">{group.label}</div>
						{#each group.options as option (option.value)}
							{@const n = count(group, option)}
							<button
								role="menuitemcheckbox" aria-checked={values.includes(option.value)}
								data-zero={n === 0 ? '' : null} onclick={() => set(group, option)}
							>
								<span class="box"></span>{#if option.icon}<option.icon aria-hidden="true" />{/if}<span class="name">{option.label}</span>{#if n !== undefined}<span class="n">{n.toLocaleString('en')}</span>{/if}
							</button>
						{/each}
						{#if group.note}<p role="presentation">{group.note}</p>{/if}
					</div>
				{/if}
			</div>
		{:else}
			<div class="chip-group" role="group" aria-label={group.label}>
				{#each group.options as option (option.value)}
					{@const n = count(group, option)}
					<button
						class="chip" aria-pressed={picked(group).includes(option.value)}
						data-zero={n === 0 ? '' : null} onclick={() => set(group, option)}
					>
						{#if option.icon}<option.icon aria-hidden="true" />{:else if option.tone}<i class="dot" class:hollow={option.hollow} style:color={option.tone}></i>{/if}
						{option.label}{#if n !== undefined}<span class="n">{n.toLocaleString('en')}</span>{:else if pending}<span class="n wait" aria-hidden="true" data-was={was(group, option)}></span>{/if}
					</button>
				{/each}
			</div>
		{/if}
	{/each}
	{@render tail?.()}
	{#if clear && (any(chosen) || dirty)}
		<button class="btn quiet sm clear" onclick={() => (onclear ? onclear() : onchange({}))}><X aria-hidden="true" />Clear filters</button>
	{/if}
</div>
