<script>
	import { onMount } from 'svelte';
	import { ArrowUpRight, Mic, AudioLines, ScanEye, Image } from '$lib/icons';
	import StatusBadge from '$lib/components/StatusBadge.svelte';
	import { getTtsHealth, getSttHealth, getVisionHealth, getComfyHealth } from '$lib/api';

	const services = [
		{ key: 'tts', title: 'Text to speech', icon: AudioLines, check: getTtsHealth, color: 'accent',
			desc: 'Choose a voice and hear your text read aloud.' },
		{ key: 'stt', title: 'Speech to text', icon: Mic, check: getSttHealth, color: 'mint',
			desc: 'Transcribe an audio file or record from your microphone.' },
		{ key: 'vision', title: 'Vision', icon: ScanEye, check: getVisionHealth, color: 'blue',
			desc: 'Ask a question about an image or short video.' },
		{ key: 'comfy', title: 'Image generation', icon: Image, check: getComfyHealth, color: 'amber',
			desc: 'Create an image from a prompt and refine the details.' }
	];

	let health = $state({});
	onMount(() => {
		for (const service of services) {
			service.check().then(result => {
				health[service.key] = result?.status === 'healthy' ? 'healthy' : 'unhealthy';
			}).catch(() => health[service.key] = 'unhealthy');
		}
	});
</script>

<h1>Playgrounds</h1>
<div class="grid">
	{#each services as service}
		{@const status = health[service.key] ?? 'unknown'}
		<a href={'/playgrounds/' + service.key} style:--tone={'var(--' + service.color + ')'}>
			<header>
				<span><service.icon size={26} strokeWidth={1.7}/></span>
				<StatusBadge {status} label={status === 'healthy' ? 'Online' : status === 'unhealthy' ? 'Offline' : 'Checking'}/>
			</header>

			<svg class="art" viewBox="0 0 420 100" aria-hidden="true" fill="none" stroke="currentColor" stroke-linecap="round">
				{#if service.key === 'tts'}
					{#each Array(14) as _, i}
						<path d={'M0 54 Q65 ' + (110 - i * 8) + ' 130 52 T245 49 T350 54 T475 57'} opacity={.35 + i * .04}/>
					{/each}
				{:else if service.key === 'stt'}
					{#each Array(70) as _, i}
						{@const height = 2 + Math.abs(Math.sin(i / 5) * Math.sin(i * 1.7)) * Math.sin(Math.PI * i / 69) * 40}
						<path d={'M' + (i * 6 + 3) + ' ' + (50 - height) + ' v' + (height * 2)} stroke-width="3" opacity={.5 + height / 80}/>
					{/each}
				{:else if service.key === 'vision'}
					{#each Array(18) as _, i}
						<ellipse cx="210" cy="50" rx={18 + i * 6} ry={13 + i * 1.9} transform={'rotate(' + (i - 13) * 2.4 + ' 210 50)'} opacity={1 - i / 23}/>
					{/each}
				{:else}
					<circle cx="264" cy="32" r="17" fill="currentColor" opacity=".8"/>
					{#each Array(12) as _, i}
						<path d="m-10 50 55-15 32 3 33-16 58 18 49-13 36 21 32-8 49-24 56 25 50-13"
							transform={'translate(' + (-i * 2) + ' ' + i * 4 + ')'} opacity={.9 - i / 17}/>
					{/each}
				{/if}
			</svg>

			<h2>{service.title}<ArrowUpRight size={20}/></h2>
			<p>{service.desc}</p>
		</a>
	{/each}
</div>

<style>
	h1 { font-size: 27px; font-weight: 640; margin-bottom: 22px; }
	.grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--gap); }
	a {
		background: radial-gradient(ellipse at 50% 45%, color-mix(in srgb, var(--tone) 10%, transparent), transparent 70%), var(--panel);
		border-radius: var(--radius); padding: clamp(18px, 2vw, 30px);
		border: 1px solid var(--edge); overflow: hidden;
	}
	a:hover { border-color: var(--tone); }
	header, h2 { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
	header span { color: var(--tone); display: flex; }
	.art { width: 100%; height: 110px; margin: 12px 0; color: var(--tone); mask-image: linear-gradient(90deg, transparent, black 25% 75%, transparent); transition: transform .45s ease; }
	a:hover .art { transform: scale(1.08); }
	h2 { font-weight: 600; font-size: 21px; letter-spacing: -.03em; }
	h2 :global(svg) { color: var(--tone); }
	p { font-size: 14px; color: var(--secondary); line-height: 1.55; margin-top: 7px; }
	@media(max-width: 635px) {
		.grid { grid-template-columns: 1fr; }
		.art { height: 72px; margin: 6px 0; }
	}
</style>
