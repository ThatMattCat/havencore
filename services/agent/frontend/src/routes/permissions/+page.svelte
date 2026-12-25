<script>
	import { onMount, tick } from 'svelte';
	import { beforeNavigate } from '$app/navigation';
	import GrantList from './GrantList.svelte';
	import Targets from './Targets.svelte';
	import Icon from './Icon.svelte';
	import { changes, copy, request, restrict, short, targets, permissions } from './access';
	import './permissions.css';

	let data = $state({ roles: [], devices: [], requires: {} });
	let catalog = $state({ areas: {}, entities: [] });
	let catalogFailed = $state(false);
	let eventCameras = $state(null);
	let catalogVersion = 0;
	let busy = $state(false);
	let failure = $state('');
	let notice = $state('');
	let query = $state('');
	let showRevoked = $state(false);
	let roles = $state(false);
	let selected = $state(null);
	let creating = $state(false);
	let draft = $state(null);
	let dialog;
	let operation = $state('');
	let secret = $state('');
	let confirmed = $state([]);
	let error = $state('');

	const active = $derived(data.devices.filter(d => !d.revoked_at));
	const items = $derived(roles ? data.roles : showRevoked ? data.devices : active);
	const current = $derived(items.find(item => item.id === selected));
	const original = $derived(roles ? current : current?.access);
	const members = id => active.filter(d => d.access.role_id === id);
	const managed = id => active.filter(d => d.access.manager === id);
	const roleName = id => data.roles.find(r => r.id === id)?.name || 'Individual';
	const type = item => item.display ? 'Kiosk' : 'Phone';
	const filtered = $derived(items.filter(item =>
		[item.name, item.label, item.id, type(item), roles ? '' : roleName(item.access?.role_id)]
			.join(' ').toLowerCase().includes(query.toLowerCase().trim())));
	const dirty = $derived(creating || (!!draft && JSON.stringify(original) !== JSON.stringify(draft)));
	const proposed = $derived(!draft || roles ? draft : restrict(draft, draft.grants));
	const streams = $derived(!roles && proposed?.display
		? Object.keys(proposed.tiles).filter(k => k.startsWith('camera.') && !original.tiles[k]) : []);
	const impacts = $derived.by(() => {
		if (!draft) return [];
		const result = changes(original, proposed, data.devices);
		if (!roles && !proposed.display && !proposed.role_id) {
			for (const [key, field] of Object.entries(targets)) {
				if (proposed.grants.includes(key) && !proposed[field].length) {
					result.push(permissions[key][0] + ' will stay off until a target is selected.');
				}
			}
		}
		if (!roles && !proposed.display && proposed.grants.includes('people_enroll') && !proposed.cameras.length) {
			result.push('Guided enrollment needs a camera selected under Camera snapshots.');
		}
		if (!roles && original.role_id !== proposed.role_id) result.unshift('Role · ' + roleName(proposed.role_id));
		const affected = roles ? (current ? members(current.id) : []) : [current];
		for (const d of affected) {
			if (roles) {
				const perDevice = restrict(d.access, proposed.grants);
				for (const line of changes(d.access, { ...perDevice, grants: d.access.grants }, data.devices)) {
					result.push(short(d) + ' · ' + line);
				}
			}
			if (!d.display && !proposed.grants.includes('display_manager')) {
				for (const kiosk of managed(d.id)) result.push('Remove management of ' + short(kiosk));
			}
		}
		return result;
	});

	const canLeave = () => !busy && (!dirty || window.confirm('Discard unsaved permission changes?'));
	beforeNavigate(nav => { if (!canLeave()) nav.cancel(); });
	onMount(() => { refresh(); });

	function openItem(id) {
		creating = false;
		selected = id;
		draft = original ? copy(original) : null;
		notice = '';
	}
	function switchView(isRoles, id) {
		if (!canLeave()) return;
		roles = isRoles;
		query = '';
		openItem(id ?? items[0]?.id);
	}
	function newRole() {
		if (!canLeave()) return;
		roles = true;
		query = '';
		openItem(null);
		creating = true;
		draft = { name: '', display: false, grants: [] };
		tick().then(() => document.getElementById('role-name')?.focus());
	}
	function changeRole(id) {
		const role = data.roles.find(r => r.id === id);
		draft.role_id = role?.id ?? null;
		if (role) draft.grants = [...role.grants];
		else if (draft.display) {
			// Only the room audio grants are toggles on an individual kiosk.
			draft.grants = data.kiosk_grants.filter(key => !data.kiosk_optional.includes(key) || draft.grants.includes(key));
		} else if (!draft.grants.includes('display_manager')) draft.grants.push('display_manager');
	}
	async function refresh() {
		if (!canLeave()) return;
		busy = true;
		failure = '';
		try {
			data = await request();
			query = '';
			openItem(current?.id ?? items[0]?.id);
			catalogFailed = false;
			const version = ++catalogVersion;
			request('/catalog').then(result => { if (version === catalogVersion) catalog = result; }).catch(() => {
				if (version !== catalogVersion) return;
				catalog = { areas: {}, entities: [] };
				catalogFailed = true;
			});
			// The camera service names its own cameras. Home Assistant does not list them.
			fetch('/api/camera-events/cameras', { cache: 'no-store' })
				.then(response => response.ok ? response.json() : Promise.reject())
				.then(result => result.cameras.map(c => ({ id: c.id, name: c.name || c.id })))
				.catch(() => null)
				.then(found => { if (version === catalogVersion) eventCameras = found; });
		} catch (e) { failure = e.message; }
		finally { busy = false; }
	}
	function review(action) {
		operation = action;
		secret = '';
		error = '';
		confirmed = [];
		dialog.showModal();
	}
	async function apply() {
		busy = true;
		error = '';
		try {
			const body = { revision: data.revision };
			const path = (roles ? '/roles/' : '/devices/') + selected;
			if (operation === 'invite') {
				const result = await request('/invite', 'POST', body);
				secret = result.code;
				return;
			}
			let result;
			let next = selected;
			if (operation === 'closeEditor') {
				result = await request(path + '/editor', 'DELETE', body);
			} else if (operation === 'delete') {
				result = await request(path, 'DELETE', body);
				next = result.roles[0]?.id;
			} else if (operation === 'revoke') {
				result = await request(path + '/revoke', 'POST', body);
				next = result.devices.find(d => !d.revoked_at)?.id;
			} else if (roles) {
				body.role = { name: draft.name, display: draft.display, grants: draft.grants };
				result = await request(creating ? '/roles' : path, creating ? 'POST' : 'PUT', body);
				if (creating) next = result.roles.find(r => r.name === draft.name.trim()).id;
			} else {
				body.access = proposed;
				body.confirm_streams = confirmed;
				result = await request(path, 'PUT', body);
			}
			const completed = operation;
			operation = '';
			data = result;
			query = '';
			openItem(next);
			notice = completed === 'closeEditor' ? 'Editor access ended.' :
				completed === 'revoke' ? 'Pairing revoked.' : completed === 'delete' ?
				'Role deleted. Devices kept their current grants.' : roles ? 'Role saved.' : 'Device permissions saved.';
			dialog.close();
			await tick();
			document.querySelector('.permissions')?.scrollIntoView({ block: 'start' });
		} catch (e) { error = e.message; }
		finally { busy = false; }
	}

	const titles = { closeEditor: 'End editor access', save: 'Review changes', delete: 'Delete role', revoke: 'Revoke pairing',
		invite: 'Pair a device' };
	const actions = { closeEditor: 'End access', save: 'Save changes', delete: 'Delete role', revoke: 'Revoke pairing',
		invite: 'Create invitation' };
</script>

<div class="permissions">
	<header class="between">
		<div><h1>Permissions</h1><p>Manage paired phones, shared kiosks and their roles.</p></div>
		<div class="line">
			<button aria-label="Refresh permissions" title="Refresh permissions" disabled={busy} onclick={refresh}><Icon name="refresh" /></button>
			<button class="primary" disabled={busy || !data.revision || dirty} onclick={() => roles ? newRole() : review('invite')}>
				<Icon name="plus" />{roles ? 'New role' : 'Pair device'}
			</button>
		</div>
	</header>

	<div class="between tabs">
		<div class="line">
			<button aria-pressed={!roles} onclick={() => switchView(false)}>Devices <b>{active.length}</b></button>
			<button aria-pressed={roles} onclick={() => switchView(true)}>Roles <b>{data.roles.length}</b></button>
		</div>
		<small class="line warn"><Icon name="info" size={15} /> No login · Anyone with dashboard access can change permissions.</small>
	</div>

	{#if failure}<div class="notice bad" role="alert">{failure} <button disabled={busy} onclick={refresh}>Retry</button></div>{/if}
	{#if notice}<div class="notice good" role="status"><Icon name="tick" />{notice}</div>{/if}
	{#if !data.revision}
		{#if busy}<p role="status">Loading permissions…</p>{/if}
	{:else}
		<div class="workspace">
			<aside>
				<label class="search">
					<Icon name="search" size={17} />
					<input type="search" placeholder={roles ? 'Find a role' : 'Find a device'} aria-label={roles ? 'Find a role' : 'Find a device'} bind:value={query} />
				</label>
				<div class="items">
					{#each filtered as item (item.id)}
						<button class="item" aria-pressed={item.id === selected} onclick={() => { if (canLeave()) openItem(item.id); }}>
							<span class="symbol" class:kiosk={item.display}><Icon name={roles ? 'shield' : item.display ? 'kiosk' : 'phone'} size={20} /></span>
							<span>
								<strong>{roles ? item.name : item.label}</strong>
								<small>{type(item)} · {roles ? members(item.id).length + ' assigned' : item.id.slice(-8)}</small>
								{#if !roles}<span class="tag">{item.revoked_at ? 'Revoked' : roleName(item.access.role_id)}</span>{/if}
							</span>
						</button>
					{:else}
						<p class="empty">{query ? 'No matches' : roles ? 'No roles yet' : 'No active pairings'}</p>
					{/each}
				</div>
				{#if !roles && data.devices.length > active.length}
					<label class="check"><input type="checkbox" checked={showRevoked} onchange={e => {
						if (!canLeave()) { e.target.checked = showRevoked; return; }
						showRevoked = e.target.checked;
						if (!current) openItem(items[0]?.id);
					}} />Show revoked ({data.devices.length - active.length})</label>
				{/if}
			</aside>

			<article>
				{#if !current && !creating}
					<div class="empty">
						<Icon name={roles ? 'shield' : 'phone'} size={36} />
						<h2>{roles ? 'Create a role' : 'Pair a phone or kiosk'}</h2>
						<p>{roles ? 'Choose a device type and the permissions it needs.' : 'Create an invitation to connect your first device.'}</p>
						<button class="primary" onclick={() => roles ? newRole() : review('invite')}>{roles ? 'New role' : 'Pair device'}</button>
					</div>
				{:else}
					<div class="detail">
						<div class="line identity">
							<span class="symbol" class:kiosk={draft?.display}><Icon name={roles ? 'shield' : current.display ? 'kiosk' : 'phone'} size={25} /></span>
							<div>
								<h2>{creating ? 'New role' : roles ? current.name : current.label}</h2>
								<small>{roles ? creating ? 'Choose a template for one type of device.' : type(current) + ' role · ' + members(selected).length + ' assigned'
									: type(current) + ' · ' + (current.revoked_at ? 'Revoked' : current.display ? Object.keys(current.access.tiles).length + (Object.keys(current.access.tiles).length === 1 ? ' tile' : ' tiles') : current.scopes.length + ' of 15 phone permissions')}</small>
							</div>
						</div>
						{#if !roles}
							<small class="id">Pairing ID · {current.id}</small>
						{/if}
						{#if current?.revoked_at}
							<p>Revoked {new Date(current.revoked_at).toLocaleDateString()}. Use a new invitation to pair this device again.</p>
						{:else if roles}
							<div class="line role-fields">
								<label class="field">Role name
									<input id="role-name" maxlength="60" placeholder="Role name" bind:value={draft.name} />
								</label>
								<label class="field">Device type
									<select aria-label="Device type" disabled={!creating} value={draft.display ? 'kiosk' : 'phone'} onchange={e => {
										draft.display = e.target.value === 'kiosk'; draft.grants = [];
									}}><option value="phone">Phone</option><option value="kiosk">Kiosk</option></select>
								</label>
							</div>
							<small>Edits apply to every assigned device. Choose exact targets on each device. Identity is required while paired.</small>
							{#if !creating && members(selected).length}
								<div class="line linked">{#each members(selected) as d}<button onclick={() => switchView(false, d.id)}>{short(d)}</button>{/each}</div>
							{/if}
						{:else}
							<div class="line role-fields">
								<label class="field">Assigned role
									<select aria-label="Assigned role" value={draft.role_id ?? ''} onchange={e => changeRole(e.target.value)}>
										<option value="">Individual permissions</option>
										{#each data.roles.filter(r => r.display === draft.display) as role}
											<option value={role.id}>{role.name}</option>
										{/each}
									</select>
								</label>
								{#if draft.role_id}<button onclick={() => switchView(true, draft.role_id)}>Edit role</button>{/if}
							</div>
							<small>{draft.role_id ? 'The role controls permissions. Switch to Individual permissions to customize this device.' :
								'Identity stays active while paired. Exact targets are set per device.'}</small>
							{#if !draft.display && managed(selected).length}
								<div class="line linked">Manages
									{#each managed(selected) as d}<button onclick={() => switchView(false, d.id)}>{short(d)}</button>{/each}
								</div>
							{/if}
						{/if}
					</div>
					{#if draft}
						{#if !roles && catalogFailed}
							<div class="notice warn">Home Assistant catalog unavailable. Existing selections can still be removed.</div>
						{/if}
						{#key selected}
							{#if !roles && draft.display}
								<Targets bind:draft device={current} devices={data.devices} {catalog} />
							{/if}
							<GrantList bind:draft requires={data.requires} roleEditor={roles} />
							{#if !roles && !draft.display}
								<Targets bind:draft device={current} devices={data.devices} {catalog} {eventCameras} />
							{/if}
						{/key}
						{#if !creating}
							<section class="section between">
								{#if !roles && draft.display}
									{#if current.editing}<button disabled={dirty} onclick={() => review('closeEditor')}>End editor access</button>{/if}
								{/if}
								<button class="danger" disabled={dirty} onclick={() => review(roles ? 'delete' : 'revoke')}>{roles ? 'Delete role' : 'Revoke pairing'}</button>
							</section>
						{/if}
						{#if dirty}
							<footer class="between">
								<strong>Unsaved changes</strong>
								<div class="line">
									<button onclick={() => openItem(creating ? items[0]?.id : selected)}>Cancel</button>
									<button class="primary" disabled={busy || (roles && !draft.name.trim())} onclick={() => review('save')}>Review changes</button>
								</div>
							</footer>
						{/if}
					{/if}
				{/if}
			</article>
		</div>
	{/if}

	<dialog bind:this={dialog} aria-labelledby="review-title" oncancel={e => { if (busy) e.preventDefault(); }} onclose={() => {secret = ''; operation = '';}}>
		<h2 id="review-title">{titles[operation]}</h2>
		{#if operation === 'save' && draft}
			<p>{roles ? draft.name + ' · ' + (creating ? 0 : members(selected).length) + ' assigned' : short(current)}</p>
			{#if roles && !creating && members(selected).length}
				<p>{members(selected).map(short).join(', ')}</p>
			{/if}
			{#if !roles && current.editing}<p class="warn">Saving ends the current editor session.</p>{/if}
			<ul>{#each impacts as line}<li>{line}</li>{/each}</ul>
			{#if !roles && draft.display && current.assignment && draft.area_id !== original.area_id}
				<p class="warn">Changing rooms resets local consent and any pending management request.</p>
			{/if}
			{#if !roles && draft.display && !current.dashboard_revision && Object.keys(draft.tiles).some(id => !original.tiles[id] || draft.tiles[id].some(a => !original.tiles[id].includes(a)))}
				<p class="warn">This publishes the listed tiles across rooms. The old single-room filter will end.</p>
				<p>{Object.keys(proposed.tiles).join(', ')}</p>
			{/if}
			{#each streams as id}
				<label class="check"><input type="checkbox" bind:group={confirmed} value={id} />Allow live video from {id}</label>
			{/each}
		{:else if operation === 'closeEditor'}
			<p>End the active editor session on {short(current)}? The owner can reopen it from the tablet.</p>
		{:else if operation === 'delete'}
			<p>Delete {current.name}? Its {members(selected).length} assigned devices will keep their permissions as individual settings.</p>
		{:else if operation === 'revoke'}
			<p>Revoke {current.label} and remove its paired access? Reconnecting requires a new invitation. Legacy chat and general push are separate.</p>
			<p class="id">{current.id}</p>
		{:else if operation === 'invite'}
			<p>Enter this one-use invitation in phone or kiosk pairing within ten minutes. Refresh the list once paired.</p>
			{#if secret}
				<label class="field">Keep this code private
					<textarea readonly rows="2" value={secret} onclick={e => e.currentTarget.select()}></textarea>
				</label>
			{/if}
		{/if}
		{#if error}<p class="bad" role="alert">{error}</p>{/if}
		<div class="line buttons">
			<button disabled={busy} onclick={() => dialog.close()}>{secret ? 'Done' : 'Cancel'}</button>
			{#if !secret}
				<button class="primary" class:danger={operation === 'delete' || operation === 'revoke'}
					disabled={busy || (operation === 'save' && confirmed.length !== streams.length)} onclick={apply}>
					{busy ? 'Working…' : actions[operation]}
				</button>
			{/if}
		</div>
	</dialog>
</div>
