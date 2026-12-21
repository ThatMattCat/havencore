<script>
	let { name, size = 18 } = $props();
	const paths = {
		phone: 'M8 2h8q2 0 2 2v16q0 2-2 2H8q-2 0-2-2V4q0-2 2-2M11 18h2',
		kiosk: 'M4 4h16q2 0 2 2v12q0 2-2 2H4q-2 0-2-2V6q0-2 2-2M18 11v2',
		shield: 'M12 2 3 6v6c0 5 6 9 9 10 3-1 9-5 9-10V6zM8 12l3 3 5-6',
		search: 'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0M15 15l6 6',
		plus: 'M12 5v14M5 12h14',
		close: 'M6 6l12 12M6 18 18 6',
		refresh: 'M20 11a8 8 0 1 0-2 6M20 4v7h-7',
		info: 'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 11v5M12 7.5v.1',
		tick: 'M4 12l5 5L20 6',
	};
</script>

<svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
	<path d={paths[name]} />
</svg>
