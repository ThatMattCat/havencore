<script>
	import Events from './Events.svelte';
	import Overview from './Overview.svelte';
	import Zones from './Zones.svelte';

	const descriptions = {
		events: 'Live cameras. Each camera\'s own person, vehicle and animal sensors open an event, which is saved in full Clear quality and analysed afterwards.',
		zones: 'Draw the property line, the street, the driveway and the door on each camera\'s picture. Events then say where each person, vehicle or animal went.',
		all: 'Home Assistant supplies the camera list. Choose which stills to share on this dashboard and set locations for routines.'
	};
	let tab = $state('events');
</script>

<div class="page">
	<header class="page-header">
		<div>
			<h1 class="page-title">Cameras</h1>
			<p class="page-subtitle">{descriptions[tab]}</p>
		</div>
	</header>

	<nav class="sub-nav" aria-label="Camera controls">
		<button aria-pressed={tab === 'events'} onclick={() => tab = 'events'}>Events</button>
		<button aria-pressed={tab === 'zones'} onclick={() => tab = 'zones'}>Zones</button>
		<button aria-pressed={tab === 'all'} onclick={() => tab = 'all'}>All cameras</button>
	</nav>

	{#if tab === 'events'}
		<Events />
	{:else if tab === 'zones'}
		<Zones />
	{:else}
		<Overview />
	{/if}
</div>

<style>
	.sub-nav { width: fit-content; margin-bottom: 18px; }
	.sub-nav button { flex: 1 0 auto; padding: .5rem clamp(.42rem, 1.5vw, .85rem); font-size: .875rem; border-radius: 10px; border: none; background: transparent; min-height: 44px; color: var(--secondary); font-weight: 600; }
	.sub-nav button[aria-pressed=true] { color: var(--accent); background: var(--selected); }
	@media(max-width: 460px) {
		.sub-nav { display: grid; width: 100%; grid-template-columns: repeat(auto-fit, minmax(min(100%, 8.5rem), 1fr)); }
	}
	.page {
		overflow-wrap: anywhere;
		max-width: 1100px;
		margin: 0 auto;
	}
	.page-header {
		margin-bottom: 24px;
	}
	.page-title {
		font-size: 1.6875rem;
		font-weight: 600;
		color: var(--heading);
	}
	.page-subtitle {
		color: var(--muted);
		font-size: 0.8125rem;
		margin-top: 6px;
		max-width: 720px;
		line-height: 1.55;
	}
</style>
