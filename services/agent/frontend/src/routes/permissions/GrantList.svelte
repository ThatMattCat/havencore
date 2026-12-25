<script>
	import { permissions, phoneGroups, kioskGroups, targets } from './access';
	let { draft = $bindable(), requires, roleEditor = false } = $props();
	let locked = $derived(!roleEditor && !!draft.role_id);
	let groups = $derived(draft.display && !roleEditor ? [['Room audio', ['audio_receive', 'audio_assistant']]] :
		draft.display ? kioskGroups : phoneGroups);


	function toggle(key, checked) {
		const next = new Set(draft.grants);
		if (checked) {
			next.add(key);
			for (let parent = requires[key]; parent; parent = requires[parent]) next.add(parent);
		} else {
			next.delete(key);
			for (const child of next) {
				for (let parent = requires[child]; parent; parent = requires[parent]) {
					if (parent === key) next.delete(child);
				}
			}
		}
		draft.grants = [...next];
	}
</script>

{#each groups as group}
	<section class="section">
		<h3>{group[0]}</h3>
		{#each group[1] as key}
			{#if roleEditor || locked || key !== 'display_manager'}
				<div class="toggle">
					<span>
						<label for={'grant-' + key}><strong>{permissions[key][0]}</strong></label>
						<small>{permissions[key][1]}</small>
						{#if !roleEditor && targets[key] && draft.grants.includes(key)}
							<button class="jump" onclick={() => document.getElementById(key)?.scrollIntoView({ block: 'center' })}>
								{draft[targets[key]].length ? draft[targets[key]].length + ' selected · Edit' : 'Choose targets to activate'}
							</button>
						{/if}
					</span>
					<input id={'grant-' + key} type="checkbox" role="switch" aria-label={permissions[key][0]} disabled={locked}
						checked={draft.grants.includes(key)} onchange={e => toggle(key, e.target.checked)} />
				</div>
			{/if}
		{/each}
	</section>
{/each}

<style>
	.toggle button.jump { min-height: 30px; padding: 2px 0; border: 0; color: var(--accent); background: transparent; font-size: 12.5px; }
	.toggle button.jump:hover:enabled { text-decoration: underline; background: transparent; }
	.toggle label { cursor: pointer; }
	.toggle { display:flex; align-items:center; justify-content:space-between; gap:12px; padding:12px 0; }
	.toggle + .toggle { border-top:1px solid #292d3e; }
	.toggle:last-child { padding-bottom:0; }
	.toggle:has(input:disabled) { cursor:default; }
	input { appearance:none; width:36px; height:21px; background:#41465c; border-radius:14px; padding:3px; cursor:pointer; flex:none; }
	input:before { content:''; display:block; width:15px; height:15px; background:white; border-radius:50%; }
	input:checked { background:#8160ec; }
	input:checked:before { transform:translateX(15px); }
	input:disabled { opacity:0.68; cursor:default; }
</style>
