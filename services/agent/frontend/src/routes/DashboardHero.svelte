<script>
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { CalendarDays, Sparkles, ArrowUp, ArrowRight } from '$lib/icons';
	import { quickPrompt } from '$lib/stores/chat';

	let { name } = $props();
	let now = $state(new Date());
	let prompt = $state('');
	let opening = $state(false);
	const date = new Intl.DateTimeFormat(undefined, { weekday: 'long', month: 'long', day: 'numeric' });
	const time = new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit' });
	let greeting = $derived(now.getHours() < 12 ? 'Good morning' : now.getHours() < 18 ? 'Good afternoon' : 'Good evening');

	onMount(() => {
		const timer = setInterval(() => now = new Date(), 10000);
		return () => clearInterval(timer);
	});

	async function openChat(event) {
		event.preventDefault();
		if (opening) return;
		opening = true;
		$quickPrompt = prompt.trim();
		try { await goto('/chat'); }
		finally { $quickPrompt = ''; opening = false; }
	}
</script>

<section class="hero">
	<div class="date"><CalendarDays size={16}/> {date.format(now)} <span>·</span> {time.format(now)}</div>
	<h2>{greeting}</h2>
	<form onsubmit={openChat}>
		<Sparkles size={21}/>
		<input aria-label="Ask {name}" placeholder="Ask {name} anything…" bind:value={prompt} autocomplete="off"/>
		<button aria-label={prompt.trim() ? 'Send message' : 'Open chat'} disabled={opening}>
			{#if prompt.trim()}<ArrowUp size={20}/>{:else}<ArrowRight size={20}/>{/if}
		</button>
	</form>
</section>

<style>
	.hero {
		background: linear-gradient(90deg,#0b1129a6, #0b112950 38%, transparent 64%), url('/haven.webp') center 52% / cover #171e3a;
		border-radius: calc(var(--radius) + 4px);
		padding: clamp(26px, 3.1cqw, 46px);
		min-height: clamp(222px, 22.5cqw, 320px);
		display: flex;
		flex-direction: column;
		justify-content: center;
		box-shadow: inset 0 0 0 1px #a4bbff22;
	}
	.date { display: flex; gap: 9px; align-items: center; font-size: 14px; font-weight: 500; color: #e1e6ff; }
	.date span { opacity: .7; }
	h2 { font-size: clamp(35px, 4cqw, 56px); font-weight: 600; letter-spacing: -.048em; line-height: 1.16; margin: 9px 0 26px; color: white; }
	form { width: min(455px, 52%); display: flex; gap: 12px; align-items: center; background: #222b48bb; backdrop-filter: blur(16px); border: 1px solid #c0cfff4a; border-radius: 16px; padding: 8px 9px 8px 18px; color: #c3b4ff; }
	form:focus-within { border-color: #c4b6ff; box-shadow: 0 0 0 3px #ad98f02b; }
	input { flex: 1; font-size: 15px; background: none; color: white; outline: none; border: 0; }
	input::placeholder { color: #d3d8ea; }
	button { border-radius: 11px; width: 36px; height: 36px; display: grid; place-items: center; color: #17162c; background: #bfafff; }
	button:hover { background: #d9cfff; }
	@container (max-width: 710px) {
		.hero { background-position: 65% 50%; padding: 24px; }
		form { width: min(350px, 72%); }
	}
	@container (max-width: 520px) {
		.hero { background-image: linear-gradient(105deg,#090f26c9, #0b112958 52%, transparent 82%), url('/haven.webp'); background-position: 62% center; padding: 20px; min-height: 224px; }
		.date { font-size: 12px; gap: 6px; }
		h2 { font-size: clamp(26px, 8.2cqw, 35px); margin: 10px 0 56px; text-shadow: 0 2px 14px #0a122e99; }
		form { width: 100%; padding: 6px 7px 6px 12px; gap: 9px; background: #1b2341e0; }
		input { font-size: 16px; }
		button { width: 40px; height: 40px; }
	}
	@container (max-width: 340px) {
		.hero { padding: 16px; }
		form { padding-left: 10px; gap: 6px; }
	}
</style>
