<script>
	// The search and the filter chips above the list. The page keeps the
	// choices in the address; this part shows them with their counts.
	import { Car, Cctv, Eye, Link2, MapPin, PawPrint, Search, UserRound, UserRoundCheck, UserRoundPen, UserRoundSearch, UsersRound } from '$lib/icons';
	import FilterChips from '$lib/ui/FilterChips.svelte';
	import { filtered } from '$lib/cameras/list.js';

	let {
		filters, // from address.js readFilters()
		groups, // from list.js groupsOf()
		rows, // the worker's counts for these filters: counts (by group and choice), look and corrected
		onchange // (change) => void
	} = $props();

	const TYPING_MS = 160;
	const LOOKS = {
		level: { options: { concern: { tone: 'var(--danger)' }, notable: { tone: 'var(--amber)' }, none: { tone: '#7d86a3' }, unknown: { tone: '#7d86a3', hollow: true } } },
		has: { options: { person: { icon: UserRound }, vehicle: { icon: Car }, animal: { icon: PawPrint } } },
		who: {
			icon: UsersRound, note: 'People named in any stored event are offered here.',
			options: { recognised: { icon: UserRoundCheck }, carried: { icon: Link2 }, unknown: { icon: UserRoundSearch }, noface: { icon: UserRound } }
		},
		tag: { icon: MapPin },
		cam: { icon: Cctv }
	};

	// The groups with their icons and dots, in two rows: verdicts beside the
	// search, then what an event contains, the three menus and "Corrected by you".
	const dressed = $derived(groups.map((group) => {
		const look = LOOKS[group.id] ?? {};
		return {
			...group, icon: look.icon, note: look.note,
			options: group.options.map((option) => ({ ...option, ...(look.options?.[option.value] ?? (option.person ? { icon: UserRoundCheck } : {})) }))
		};
	}));
	// The worker leaves out a camera, a place or a person that nothing matches: that is a count of none.
	const counts = $derived(rows.counts && Object.fromEntries(groups.map((group) => [
		group.id, Object.fromEntries(group.options.map((option) => [option.value, rows.counts[group.id]?.[option.value] ?? 0]))
	])));
	const first = $derived(dressed.filter((group) => group.id === 'level'));
	const second = $derived(dressed.filter((group) => group.id !== 'level'));

	// The field shows what is typed at once; the address follows a moment later.
	let input = $state();
	let text = $state('');
	let sent = '';
	let timer;
	$effect(() => {
		const q = filters.q;
		if (q !== sent) text = sent = q;
	});
	function type(value) {
		text = value;
		clearTimeout(timer);
		timer = setTimeout(() => onchange({ q: (sent = text) }), TYPING_MS);
	}
	function fieldKeys(event) {
		if (event.key !== 'Escape') return;
		if (text) {
			event.preventDefault();
			clearTimeout(timer);
			text = sent = '';
			onchange({ q: '' });
		} else input.blur();
	}

	/** Put the focus in the search field. */
	export function focus() {
		input?.focus();
		input?.select();
	}

	const chips = (chosen) => onchange({ chosen });
	const clearAll = () => {
		clearTimeout(timer);
		text = sent = '';
		onchange({ chosen: {}, look: false, corrected: false, q: '' });
	};

	// "Corrected by you" is offered by a worker that stores corrections (it
	// then counts them), and stays while it is pressed. Whether it was there
	// on the last visit is remembered, so the chips after it keep their place
	// while the counts are on their way.
	const MINE = 'havencore.chips.events-corrected';
	const recalled = (() => {
		try {
			return JSON.parse(localStorage.getItem(MINE) ?? 'null');
		} catch {
			return null;
		}
	})();
	const mine = $derived(filters.corrected || rows.corrected !== null || (!rows.counts && recalled !== null));
	$effect(() => {
		if (!rows.counts) return;
		try {
			if (rows.corrected === null) localStorage.removeItem(MINE);
			else localStorage.setItem(MINE, JSON.stringify(rows.corrected));
		} catch {
			// Without storage the chip arrives with the counts.
		}
	});
</script>

<div class="filters">
	<label class="search">
		<Search aria-hidden="true" />
		<input
			type="search" placeholder="Search names, cameras, reasons" aria-label="Search events" autocomplete="off" spellcheck="false"
			bind:this={input} value={text} oninput={(e) => type(e.currentTarget.value)} onkeydown={fieldKeys}
		/>
		<kbd aria-hidden="true">/</kbd>
	</label>
	<div class="chipline">
		<FilterChips groups={first} chosen={filters.chosen} {counts} pending={!counts} remember="events-verdict" label="Verdict filters" onchange={chips} clear={false}>
			{#snippet lead()}
				<button class="chip lead" aria-pressed={filters.look} data-zero={rows.look === 0 ? '' : null} onclick={() => onchange({ look: !filters.look })}>
					<Eye aria-hidden="true" />Worth a look<span class="n">{rows.look.toLocaleString('en')}</span>
				</button>
			{/snippet}
		</FilterChips>
		<FilterChips groups={second} chosen={filters.chosen} {counts} pending={!counts} remember="events-content" label="Content filters" onchange={chips} dirty={filtered(filters)} onclear={clearAll}>
			{#snippet tail()}
				{#if mine}
					<button
						class="chip mine" aria-pressed={filters.corrected} data-zero={rows.corrected === 0 ? '' : null}
						title="Events where you said what the verdict should have been, who a person is or what an animal is"
						onclick={() => onchange({ corrected: !filters.corrected })}
					>
						<UserRoundPen aria-hidden="true" />Corrected by you{#if rows.corrected !== null}<span class="n">{rows.corrected.toLocaleString('en')}</span>{:else if !rows.counts}<span class="n wait" aria-hidden="true" data-was={Number(recalled ?? 0).toLocaleString('en')}></span>{/if}
					</button>
				{/if}
			{/snippet}
		</FilterChips>
	</div>
</div>

<style>
	.filters { display: grid; grid-template-columns: minmax(210px, 300px) minmax(0, 1fr); gap: 8px 12px; align-items: center; margin-bottom: 14px; }
	.search { display: flex; align-items: center; gap: 10px; height: 38px; padding: 0 10px 0 12px; border-radius: 12px; background: var(--panel); border: 1px solid var(--edge); color: var(--muted); cursor: text; }
	.search:focus-within { border-color: var(--accent); box-shadow: 0 0 0 3px #997dff16; }
	.search :global(svg) { width: 16px; height: 16px; flex: none; }
	.search input { flex: 1; background: none; border: 0; outline: 0; color: var(--heading); font-size: 14px; width: 100%; }
	.search input::-webkit-search-cancel-button { display: none; }
	kbd { font: 500 11px 'DM Sans Variable', system-ui, sans-serif; border: 1px solid var(--strong-edge); border-radius: 5px; padding: 1px 6px; }
	.chipline { display: contents; }
	/* One pane: the search has a row of its own. */
	:global(.cameras:not(.wide)) .filters { grid-template-columns: minmax(0, 1fr); }
	:global(.cameras:not(.wide)) .search { max-width: 420px; }
	.chipline > :global(.chips:last-child) { grid-column: 1 / -1; }
	/* The owner's own choice stands a little apart from the menus. */
	.chipline :global(.chip-menu + .chip.mine) { margin-left: 6px; }
	@media (max-width: 640px) {
		.filters { display: block; margin-bottom: 12px; }
		.search { height: 44px; margin-bottom: 10px; }
		:global(.cameras:not(.wide)) .search { max-width: none; }
		kbd { display: none; }
		/* One row of chips that scrolls sideways, to the edges of the screen. */
		.chipline { display: flex; align-items: center; gap: 6px; overflow-x: auto; scrollbar-width: none; margin-inline: calc(-1 * var(--gutter)); padding-inline: var(--gutter); scroll-padding-inline: var(--gutter); }
		.chipline::-webkit-scrollbar { display: none; }
		.chipline > :global(.chips) { display: contents; }
		.chipline :global(.chips .clear) { margin-left: 0; flex: none; }
	}
</style>
