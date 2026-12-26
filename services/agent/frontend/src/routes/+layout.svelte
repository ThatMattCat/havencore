<script>
	import '@fontsource-variable/dm-sans';
	import '$lib/theme.css';
	import '$lib/ui/ui.css';
	import { page } from '$app/state';
	import { afterNavigate } from '$app/navigation';
	import { onMount } from 'svelte';
	import { Menu, X, Search, PanelLeftClose, PanelLeftOpen, ArrowUpRight } from '$lib/icons';
	import { groups, destinations } from '$lib/navigation';
	import PageSearch from '$lib/components/PageSearch.svelte';
	import Toasts from '$lib/ui/Toasts.svelte';

	let { children } = $props();
	let content;
	let drawer;
	let search;
	let compact = $state(false);
	let shortcut = $state('Ctrl K');
	// A page below a listed one takes the nearest listed page's name.
	let title = $derived(destinations.filter(item => page.url.pathname === item.href || page.url.pathname.startsWith(item.href + '/'))
		.sort((a, b) => b.href.length - a.href.length)[0]?.label ?? 'HavenCore');

	onMount(() => {
		if (/Mac|iPhone|iPad/.test(navigator.platform)) shortcut = '⌘ K';
		try { compact = localStorage.getItem('haven.compact') === '1'; } catch {}
		const desktop = matchMedia('(min-width: 821px)');
		const closeDrawer = () => drawer.close();
		desktop.addEventListener('change', closeDrawer);
		return () => desktop.removeEventListener('change', closeDrawer);
	});

	afterNavigate(({ from, to }) => {
		drawer?.close();
		if (from?.url?.pathname !== to?.url?.pathname) content?.scrollTo(0, 0);
	});

	function toggleSidebar() {
		compact = !compact;
		try { localStorage.setItem('haven.compact', compact ? '1' : '0'); } catch {}
	}

	function showSearch() {
		drawer.close();
		search.open();
	}

	function keydown(event) {
		if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k' && !event.altKey) {
			event.preventDefault();
			if (!document.querySelector('dialog[open]') || drawer.open) showSearch();
		}
	}
</script>

<svelte:head><title>{title} · HavenCore</title></svelte:head>
<svelte:window onkeydown={keydown} />

{#snippet brand()}
	<a class="brand" href="/" aria-label="HavenCore home">
		<img src="/mark.svg" width="34" height="34" alt="" />
		<span>HavenCore</span>
	</a>
{/snippet}

{#snippet navigation(mobile)}
	<div class="mast">
		{@render brand()}
		{#if mobile}
			<button class="plain" aria-label="Close menu" onclick={() => drawer.close()}><X size={20} /></button>
		{:else}
			<button class="plain" title={compact ? 'Expand sidebar' : 'Collapse sidebar'} aria-label={compact ? 'Expand sidebar' : 'Collapse sidebar'} onclick={toggleSidebar}>
				{#if compact}<PanelLeftOpen size={19} />{:else}<PanelLeftClose size={18} />{/if}
			</button>
		{/if}
	</div>

	<!-- Named by what it shows ("Search Ctrl K"), so that saying what is on the button reaches it. -->
	<button class="search" aria-keyshortcuts={shortcut.includes('⌘') ? 'Meta+K' : 'Control+K'} title={'Search pages (' + shortcut + ')'} onclick={showSearch}>
		<Search size={17}/><span>Search</span> <kbd>{shortcut}</kbd>
	</button>

	<nav aria-label="Main">
		{#each groups as group}
			<section aria-label={group.title}>
				<h2>{group.title}</h2>
				{#each group.items as item}
					{@const active = page.url.pathname === item.href || page.url.pathname.startsWith(item.href + '/')}
					<a class="nav-link" href={item.href} title={item.label} aria-label={item.label} aria-current={active ? 'page' : undefined}>
						<item.icon size={19} strokeWidth={1.8}/><span>{item.label}</span>
					</a>
				{/each}
			</section>
		{/each}
	</nav>

	<a class="assistant" href="/chat" title="Open assistant">
		<span class="orb"></span>
		<div>Selene <small>AI assistant</small></div>
		<ArrowUpRight size={17}/>
	</a>
{/snippet}

<div class="app">
	<button class="skip" onclick={() => content.focus()}>Skip to main content</button>
	<aside class="sidebar" class:compact>{@render navigation(false)}</aside>
	<header class="mobile">
		<button class="plain" aria-label="Open menu" onclick={() => drawer.showModal()}><Menu size={22}/></button>
		{@render brand()}
		<button class="plain" aria-label="Search pages" onclick={showSearch}><Search size={20}/></button>
	</header>
	<main tabindex="-1" bind:this={content}>
		<div class="wrap">{@render children()}</div>
	</main>
</div>

<dialog class="drawer" aria-label="Navigation" bind:this={drawer} onclick={e => { if (e.target === drawer) drawer.close(); }}>
	<div class="sidebar">{@render navigation(true)}</div>
</dialog>
<PageSearch bind:this={search}/>
<Toasts />

<style>
	.app { height: 100vh; height: 100dvh; display: flex; }
	.skip { position: fixed; top: 10px; left: 10px; z-index: 10; padding: 12px; background: var(--panel); border-radius: 8px; transform: translateY(-150%); }
	.skip:focus { transform: none; }
	main:focus-visible { outline-offset: -2px; }
	main { flex: 1; min-height: 0; min-width: 0; overflow: auto; }
	.wrap { max-width: 1510px; margin: 0 auto; padding: var(--gutter); height: 100%; }
	/* The room at the end grows by a toast that stays, so nothing is kept under it (Toasts.svelte). */
	.wrap::after { content: ''; display: block; height: calc(var(--gutter) + var(--toast-room, 0px)); }
	.wrap:has(:global(.cameras.fill))::after { height: var(--gutter); }
	.wrap:has(:global(.chat-page), :global(.history-page))::after { display: none; }
	.sidebar { display: flex; flex-direction: column; width: 236px; padding: 0 15px; background: var(--sidebar); border-right: 1px solid var(--edge); }
	.mast, .brand, .nav-link, .search, .plain, .assistant { display: flex; align-items: center; }
	.mast { justify-content: space-between; gap: 5px; padding: 24px 0 24px 6px; }
	.brand { font-weight: 720; gap: 9px; font-size: 20px; letter-spacing: -.8px; }
	.plain { color: var(--muted); justify-content: center; width: 34px; height: 34px; border-radius: 9px; }
	.plain:hover, .nav-link:hover, .search:hover, .assistant:hover { background: var(--hover); color: var(--heading); }
	.search { border: 1px solid var(--edge); background: var(--panel); font-size: 14px; color: var(--muted); padding: 0 11px; gap: 10px; border-radius: 10px; min-height: 40px; margin: 0 3px; }
	kbd { margin-left: auto; border-radius: 5px; font: 500 11px 'DM Sans Variable', sans-serif; border: 1px solid var(--strong-edge); padding: 1px 5px; }
	nav { flex: 1; overflow: auto; scrollbar-width: thin; padding-bottom: 14px; }
	section { margin-top: clamp(17px, 2.9vh, 32px); }
	h2 { font-size: 10.5px; color: var(--muted); font-weight: 700; text-transform: uppercase; letter-spacing: 1.45px; margin: 0 0 9px 14px; }
	.nav-link { height: clamp(36px, 4.7vh, 46px); padding: 0 14px; color: var(--secondary); border-radius: 10px; font-size: 14.5px; font-weight: 500; gap: 13px; margin-top: 2px; }
	.nav-link :global(svg) { color: var(--muted); }
	.nav-link[aria-current] { background: var(--selected); color: var(--accent); font-weight: 640; }
	.nav-link[aria-current] :global(svg), .nav-link:hover :global(svg) { color: inherit; }
	.assistant { border-top: 1px solid var(--edge); padding: 18px 9px; gap: 12px; font-size: 14px; font-weight: 620; }
	.assistant :global(svg) { margin-left: auto; color: var(--muted); }
	small { display: block; font-size: 12px; color: var(--muted); font-weight: 450; margin-top: 2px; }
	.compact { width: 74px; }
	.compact .mast, .compact .search, .compact .nav-link, .compact .assistant { justify-content: center; padding-inline: 0; }
	.compact .mast { padding-block: 15px; flex-direction: column; gap: 13px; }
	.compact .nav-link span, .compact .assistant div, .compact .assistant :global(svg), .compact .brand span,
	.compact h2, .compact .search :is(span,kbd) { display: none; }
	.compact section + section { border-top: 1px solid var(--edge); margin-top: 12px; padding-top: 10px; }
	.mobile { display: none; }
	.drawer { margin: 0; max-width: 100%; max-height: 100%; border-radius: 0; border: 0; }
	.drawer .sidebar { height: 100dvh; width: min(300px, 90vw); }
	.drawer .nav-link { height: 45px; }
	@media(max-width: 820px) {
		.app { flex-direction: column; }
		aside.sidebar { display: none; }
		.mobile { display: flex; justify-content: space-between; align-items: center; padding: 5px 10px; background: var(--sidebar); border-bottom: 1px solid var(--edge); }
		.brand { font-size: 18px; }
		.brand img { width: 29px; height: 29px; }
		.plain { width: 44px; height: 44px; }
		.drawer .mast { padding-block: 12px; }
		.drawer .search { display: none; }
		.drawer section:first-child { margin-top: 0; }
	}
</style>
