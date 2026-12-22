<script>
	import Icon from './Icon.svelte';
	import { short, permissions } from './access';
	let { draft = $bindable(), device, devices, catalog } = $props();
	let fields = $state({});
	let ip = $state('');
	let issue = $state('');
	const permitted = key => draft.grants.includes(key);
	const name = id => catalog.entities.find(row => row.entity_id === id)?.name;
	const phoneSections = [
		['home_control', 'home_entities', 'Lights, fans and switches', ['light','fan','switch'], 'light.desk'],
		['camera_read', 'cameras', 'Snapshot cameras', ['camera'], 'camera.entry'],
		['speakers', 'speakers', 'Direct speakers', ['media_player'], 'media_player.study']
	];

	function choose(field) {
		const id = fields[field]?.trim();
		issue = '';
		if (['visit_cameras', 'config_cameras'].includes(field) && !/^[a-z][a-z0-9_]{0,47}$/.test(id || '')) {
			issue = 'Enter a camera service ID such as demo_entry.';
			return;
		}
		if (!id || (field === 'speakers' && !ip.trim())) {
			issue = 'Enter the entity ID' + (field === 'speakers' ? ' and its reserved IP address.' : '.');
			return;
		}
		if (field === 'tiles') {
			const row = catalog.entities.find(e => e.entity_id === id);
			if (!row || !eligible(row)) {
				issue = 'Choose an available, permitted device from the list.';
				return;
			}
			draft.tiles[id] = id.startsWith('camera.') ? ['stream'] : [];
		} else {
			if (draft[field].some(value => value.split('=')[0] === id)) {
				issue = 'Already selected. Remove the existing entry to replace it.';
				return;
			}
			draft[field].push(field === 'speakers' ? id + '=' + ip.trim() : id);
		}
		fields[field] = '';
		ip = '';
	}

	function removeHistory(id) {
		for (const field of ['visit_cameras', 'clip_cameras', 'sound_cameras']) {
			draft[field] = draft[field].filter(item => item !== id);
		}
	}

	function eligible(row) {
		return row.available && !(row.entity_id in draft.tiles) &&
			(!row.entity_id.startsWith('camera.') || (permitted('camera.stream') && row.actions.includes('stream')));
	}

	function actions(id, selected) {
		const available = catalog.entities.find(row => row.entity_id === id)?.actions || [];
		return [...new Set([...available, ...selected])].filter(action => action !== 'stream' &&
			permitted(id.split('.')[0] + '.' + action));
	}

	function options(id, selected, action, checked) {
		draft.tiles[id] = checked ? [...selected, action] : selected.filter(v => v !== action);
	}
</script>

{#snippet picker(field, label, placeholder, domains = [])}
	<div class="line picker">
		<input aria-label={label} list={'entities-' + field} {placeholder} bind:value={fields[field]}
			onkeydown={e => { if (e.key === 'Enter') { e.preventDefault(); choose(field); } }} />
		<datalist id={'entities-' + field}>
			{#each catalog.entities.filter(row => field === 'tiles' ? eligible(row) : domains.includes(row.entity_id.split('.')[0])) as row}
				<option value={row.entity_id}>{[row.name, row.area_name].filter(Boolean).join(' · ')}</option>
			{/each}
		</datalist>
		{#if field === 'speakers'}<input aria-label="Reserved IP address" placeholder="Reserved IP address" bind:value={ip} />{/if}
		<button type="button" aria-label={'Add to ' + label} onclick={() => choose(field)}><Icon name="plus" size={15} />Add</button>
	</div>
{/snippet}

<section class="section">
	<h3>{draft.display ? 'Assigned room' : 'Room context'}</h3>
	<label class="field">
		{draft.display ? 'Kiosk room' : 'Default room (optional)'}
		<select aria-label="Room" value={draft.area_id ?? ''} onchange={e => draft.area_id = e.target.value || null}>
			<option value="">Unassigned</option>
			{#if draft.area_id && !(draft.area_id in catalog.areas)}
				<option value={draft.area_id}>{draft.area_id}</option>
			{/if}
			{#each Object.entries(catalog.areas) as [id, title]}
				<option value={id}>{title} · {id}</option>
			{/each}
		</select>
	</label>
	{#if draft.display && draft.area_id !== device.access.area_id && device.access.area_id}
		<small class="warn">Changing rooms resets local consent and pending screen changes. Review all retained targets.</small>
	{/if}
	{#if !draft.display && !Object.keys(catalog.areas).length}
		<input aria-label="Room ID" placeholder="Home Assistant area ID" value={draft.area_id || ''} oninput={e => draft.area_id = e.target.value || null} />
	{/if}
</section>

{#if issue}<p class="notice bad" role="alert">{issue}</p>{/if}
{#if !draft.display}
	{#each phoneSections as [scope, field, title, domains, example]}
		{#if permitted(scope)}
			<section class="section" id={scope}>
				<h3>{title} · {draft[field].length}</h3>
				{#if field === 'speakers'}<small>Choose individual players with distinct, fixed addresses.</small>{/if}
				{#each draft[field] as entry}
					<div class="line target">
						<span>{name(entry.split('=')[0]) || entry.split('=')[0]}<small>{entry}</small></span>
						<button type="button" aria-label={'Remove ' + entry} onclick={() => draft[field] = draft[field].filter(item => item !== entry)}><Icon name="close" size={15} /></button>
					</div>
				{/each}
				{@render picker(field, title, example, domains)}
			</section>
		{/if}
	{/each}
	{#if permitted('camera_configure')}
		<section class="section" id="camera_configure">
			<h3>Setup cameras · {draft.config_cameras.length}</h3>
			<small>Use exact camera service IDs. This allows changes to exclusions and listening. History access stays separate.</small>
			{#each draft.config_cameras as camera}
				<div class="line target">
					<span>{camera}</span>
					<button type="button" aria-label={'Remove setup for ' + camera} onclick={() => draft.config_cameras = draft.config_cameras.filter(item => item !== camera)}><Icon name="close" size={15} /></button>
				</div>
			{/each}
			{#if draft.config_cameras.length < 64}
				{@render picker('config_cameras', 'Setup cameras', 'demo_entry')}
			{/if}
		</section>
	{/if}
	{#if permitted('visit_read')}
		<section class="section" id="visit_read">
			<h3>History cameras · {draft.visit_cameras.length}</h3>
			<small>Use exact camera service IDs. Home Assistant entity IDs are separate.</small>
			{#each draft.visit_cameras as camera}
				<div class="line target">
					<span>{camera}</span>
					<button type="button" aria-label={'Remove history for ' + camera} onclick={() => removeHistory(camera)}><Icon name="close" size={15} /></button>
				</div>
			{/each}
			{#if draft.visit_cameras.length < 64}
				{@render picker('visit_cameras', 'History cameras', 'demo_entry')}
			{/if}
		</section>
		{#each [['clip_read', 'clip_cameras'], ['sound_read', 'sound_cameras']] as [scope, field]}
			{#if permitted(scope)}
				<section class="section" id={scope}>
					<h3>{permissions[scope][0]}</h3>
					{#each draft.visit_cameras as camera}
						<label class="check"><input type="checkbox" checked={draft[field].includes(camera)}
							onchange={e => draft[field] = e.target.checked ? [...draft[field], camera] : draft[field].filter(c => c !== camera)} />
							{camera}</label>
					{:else}<small>Add a history camera first.</small>{/each}
				</section>
			{/if}
		{/each}
	{/if}
	{#if permitted('audio_send')}
		<section class="section" id="audio_send">
			<h3>Android receivers</h3>
			{#each devices.filter(d => d.id !== device.id && !d.revoked_at) as d}
				<label class="check"><input type="checkbox" bind:group={draft.audio_targets} value={d.id} />
					<span>{short(d)} <small>{d.access.grants.includes('audio_receive') ? 'Receiver allowed' : 'Receive permission off'}</small></span>
				</label>
			{:else}<small>No other paired devices.</small>{/each}
			{#each draft.audio_targets.filter(id => !devices.some(d => d.id === id && !d.revoked_at)) as id}
				<button type="button" onclick={() => draft.audio_targets = draft.audio_targets.filter(v => v !== id)}>Remove retired receiver · {id.slice(-8)}</button>
			{/each}
		</section>
	{/if}
{:else if draft.area_id}
	{#if permitted('remote_management')}
		<section class="section">
			<h3>Remote management</h3>
			<label class="field">Owner phone
				<select aria-label="Owner phone" value={draft.manager ?? ''} onchange={e => draft.manager = e.target.value || null}>
					<option value="">None</option>
					{#each devices.filter(d => !d.display && !d.revoked_at && d.access.grants.includes('display_manager')) as phone}
						<option value={phone.id}>{short(phone)}</option>
					{/each}
				</select>
			</label>
			<small>Changing the manager clears prior reports and pending edits. Enable remote management on the kiosk.</small>
		</section>
	{/if}
	{#if permitted('tiles')}
		<section class="section">
			<h3>Dashboard tiles · {Object.keys(draft.tiles).length} / 64</h3>
			<small>Added devices start view only. Each live camera needs confirmation and tablet consent.</small>
			{#each Object.entries(draft.tiles) as [id, selected] (id)}
				<div class="line target">
					<span>{name(id) || id}
						<small>{id}{selected.includes('stream') ? ' · Live camera' : selected.length ? '' : ' · View only'}</small>
						<span class="line">
							{#each actions(id, selected) as action}
								<label class="check">
									<input type="checkbox" checked={selected.includes(action)}
										onchange={e => options(id, selected, action, e.target.checked)} />
									{permissions[id.split('.')[0] + '.' + action][0]}
								</label>
							{/each}
						</span>
					</span>
					<button type="button" aria-label={'Remove ' + id} onclick={() => delete draft.tiles[id]}><Icon name="close" size={15} /></button>
				</div>
			{/each}
			{#if Object.keys(draft.tiles).length < 64}
				{@render picker('tiles', 'Dashboard tiles', 'Search by name, room or entity ID')}
			{/if}
		</section>
	{/if}
	{#if permitted('alerts')}
		<section class="section">
			<h3>Household alerts · {draft.alerts.length} / 8</h3>
			<small>Choose public messages suitable for everyone in this room.</small>
			{#each draft.alerts as rule, index}
				<div class="rule">
					<div class="line">
						<select aria-label="Alert type" bind:value={rule.kind} onchange={e => { if (e.target.value === 'reminder') rule.camera = null; }}>
							<option value="doorbell">Doorbell</option><option value="security">Security</option><option value="reminder">Reminder</option>
						</select>
						<input list="sources" aria-label="Automation ID" placeholder="automation.doorbell" bind:value={rule.source} />
						<button type="button" aria-label="Remove alert" onclick={() => draft.alerts.splice(index, 1)}><Icon name="close" size={15} /></button>
					</div>
					<input aria-label="Public message" maxlength="100" placeholder="Public message" bind:value={rule.message} />
					{#if permitted('alert_camera') && rule.kind !== 'reminder'}
						<input aria-label="Event snapshot camera" list="views" placeholder="Optional snapshot · camera.entry" value={rule.camera ?? ''} oninput={e => rule.camera = e.target.value || null} />
					{/if}
				</div>
			{/each}
			<datalist id="sources">{#each catalog.entities.filter(e => e.entity_id.startsWith('automation.')) as e}<option value={e.entity_id}>{e.name}</option>{/each}</datalist>
			<datalist id="views">{#each catalog.entities.filter(e => e.entity_id.startsWith('camera.')) as e}<option value={e.entity_id}>{e.name}</option>{/each}</datalist>
			{#if draft.alerts.length < 8}
				<button type="button" onclick={() => draft.alerts.push({kind:'doorbell',source:'',message:'',camera:null})}><Icon name="plus" />Add alert</button>
			{/if}
		</section>
	{/if}
{/if}

<style>
	.picker, .rule { margin-top:12px; }
	.picker input, .rule .line input, .rule select { flex:1 1 150px; }
	.rule { display:grid; gap:8px; margin-bottom:16px; }
	.target { justify-content:space-between; padding:10px 0; border-bottom:1px solid #2b2e40; }
	.target>span { flex:1; min-width:0; }
	.target button { padding:7px; }
</style>
