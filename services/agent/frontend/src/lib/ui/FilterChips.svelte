<script>
	// Filter chips with counts. Flat chips for a group of up to four fixed
	// options; a menu chip for a group that grows (people, cameras, places).
	// "Or" within a group, "and" between groups; a count of 0 dims a chip.
	// The page keeps `chosen` (and puts it in the address with chips.js).
	import { ChevronDown } from '$lib/icons';
	import { any, toggle } from './chips.js';

	let {
		groups, // [{ id, label, menu, icon, options: [{ value, label, tone, icon }] }]
		chosen = {}, // { groupId: [values] }
		counts = null, // { groupId: { value: n } }, from chips.js counts()
		label = 'Filters',
		onchange, // (chosen) => void
		lead // a snippet for the page's one saved combination, shown first
	} = $props();

	let open = $state(''); // the id of the open menu
	let root;

	const count = (group, option) => counts?.[group.id]?.[option.value];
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
</script>

<svelte:window onpointerdown={outside} />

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
					<!-- svelte-ignore a11y_interactive_supports_focus -->
					<div class="pop" role="menu" aria-label={group.label} onkeydown={menuKeys}>
						{#each group.options as option (option.value)}
							{@const n = count(group, option)}
							<button
								role="menuitemcheckbox" aria-checked={values.includes(option.value)}
								data-zero={n === 0 ? '' : null} onclick={() => set(group, option)}
							>
								<span class="box"></span>{option.label}{#if n !== undefined}<span class="n">{n.toLocaleString('en')}</span>{/if}
							</button>
						{/each}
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
						{#if option.icon}<option.icon aria-hidden="true" />{:else if option.tone}<i class="dot" style:color={option.tone}></i>{/if}
						{option.label}{#if n !== undefined}<span class="n">{n.toLocaleString('en')}</span>{/if}
					</button>
				{/each}
			</div>
		{/if}
	{/each}
	{#if any(chosen)}<button class="btn quiet sm clear" onclick={() => onchange({})}>Clear filters</button>{/if}
</div>
