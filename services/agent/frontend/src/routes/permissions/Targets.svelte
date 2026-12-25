<script>
	import Icon from './Icon.svelte';
	import { short, permissions } from './access';
	// eventCameras: the camera service's own cameras, or null while it cannot be reached.
	let { draft = $bindable(), device, devices, catalog, eventCameras = null } = $props();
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
		if (!id || (field === 'speakers' && !ip.trim())) {
			issue = 'Enter the entity ID' + (field === 'speakers' ? ' and its reserved IP address.' : '.');
			return;
		}
		if (field === 'event_cameras' && !/^[a-z0-9_]{1,48}$/.test(id)) {
			issue = 'Enter the camera ID used by the camera service, such as front.';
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

	// Kept sorted like the saved list, so ticking a box and clearing it again is not a change.
	function eventCamera(id, checked) {
		draft.event_cameras = [...draft.event_cameras.filter(v => v !== id), ...(checked ? [id] : [])].sort();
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
	{#if permitted('event_read')}
		<section class="section" id="event_read">
			<h3>Event cameras · {draft.event_cameras.length}</h3>
			<small>Recorded events from the camera service. Snapshot cameras are chosen separately.</small>
			{#each eventCameras ?? [] as camera (camera.id)}
				<label class="check">
					<input type="checkbox" checked={draft.event_cameras.includes(camera.id)}
						onchange={e => eventCamera(camera.id, e.target.checked)} />
					<span>{camera.name} <small>{camera.id}</small></span>
				</label>
			{/each}
			{#each draft.event_cameras.filter(id => !eventCameras?.some(c => c.id === id)) as id (id)}
				<div class="line target">
					<span>{id}<small>{eventCameras ? 'Not listed by the camera service' : 'Selected'}</small></span>
					<button type="button" aria-label={'Remove ' + id} onclick={() => eventCamera(id, false)}><Icon name="close" size={15} /></button>
				</div>
			{/each}
			{#if !eventCameras}
				<small class="warn">Camera service unavailable. Enter a camera ID, or refresh to choose from its list.</small>
				{@render picker('event_cameras', 'Event cameras', 'front')}
			{:else if !eventCameras.length}
				<small>The camera service reports no cameras.</small>
			{/if}
		</section>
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
