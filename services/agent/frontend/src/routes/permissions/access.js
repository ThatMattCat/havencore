// Titles and impact text for both the policy editor and the save review.
export const permissions = {
	reminders: ['Private reminders', 'Receive, snooze and complete reminders for this phone.'],
	home_read: ['Home inventory', 'See all household rooms, devices and states.'],
	home_control: ['Device controls', 'Change selected lights, fans and switches.'],
	speakers: ['Direct speakers', 'Play, adjust volume and stop on selected Home Assistant speakers.'],
	camera_read: ['Camera snapshots', 'Request still images from selected cameras.'],
	visit_read: ['Visit history', 'See activity on selected cameras. People access also reveals identities and face crops.'],
	clip_read: ['Visit clips', 'Play silent video on selected history cameras.'],
	camera_configure: ['Camera setup', 'Start or pause selected cameras, change privacy exclusions, microphone analysis and retention, and save profiles.'],
	sound_read: ['Sound labels', 'See sound types, times and scores on selected history cameras.'],
	memory_read: ['Read memory', 'Search all household memories and their sources.'],
	memory_manage: ['Manage memory', 'Add, edit, approve and permanently delete memories.'],
	people_read: ['People and detections', 'See profiles and detection photos from every camera.'],
	people_enroll: ['Guided enrollment', 'Preview and save reference photos from cameras selected under Camera snapshots. Requires face review.'],
	people_review: ['Review faces', 'Dismiss detections and identify or enroll people.'],
	automation_read: ['Read routines', 'See schedules and execution history across the home.'],
	automation_manage: ['Manage routines', 'Create and change supported schedules.'],
	automation_decide: ['Decide requests', 'Approve or decline actions. Approvals require the device grant too.'],
	automation_admin: ['Pause automations', 'Pause or resume scheduling for the household.'],
	operations_read: ['System activity', 'See the active model, provider and household metrics.'],
	audio_receive: ['Receive room audio', 'Allow playback after local opt-in on this device.'],
	audio_send: ['Send room audio', 'Send clips to selected Android receivers.'],
	display_manager: ['Manage kiosks', 'Eligible to manage specific displays. Choose the phone on each kiosk.'],
	tiles: ['Dashboard tiles', 'Show selected devices and readings on the locked display.'],
	'light.power': ['Light power', 'Turn selected lights on or off.'],
	'light.brightness': ['Brightness', 'Dim selected lights while on.'],
	'fan.power': ['Fan power', 'Turn selected fans on or off.'],
	'fan.speed': ['Fan speed', 'Adjust selected fans while on.'],
	'switch.power': ['Switch power', 'Turn selected switches on or off.'],
	'climate.target': ['Thermostats', 'Change the target temperature.'],
	'camera.stream': ['Live camera tiles', 'Requires individual selection and consent on the tablet.'],
	alerts: ['Household alerts', 'Allow selected public announcements.'],
	alert_camera: ['Event snapshots', 'Allow separately approved snapshots during camera activity, security or doorbell alerts.'],
	remote_management: ['Owner phone', 'Allow one phone to monitor and adjust screen settings after local opt-in.']
};

export const visitTargets = { visit_read: 'visit_cameras', clip_read: 'clip_cameras', sound_read: 'sound_cameras', camera_configure: 'config_cameras' };
export const targets = { home_control: 'home_entities', speakers: 'speakers', camera_read: 'cameras', audio_send: 'audio_targets', ...visitTargets };

export const phoneGroups = [
	['Home', ['home_read', 'home_control', 'camera_read', 'speakers']],
	['Camera activity', Object.keys(visitTargets)],
	['Personal', ['reminders', 'memory_read', 'memory_manage', 'people_read', 'people_review', 'people_enroll']],
	['Automations', ['automation_read', 'automation_manage', 'automation_decide', 'automation_admin']],
	['Audio and system', ['audio_send', 'audio_receive', 'operations_read', 'display_manager']]
];

export const kioskGroups = [
	['Dashboard', ['tiles', 'light.power', 'light.brightness', 'fan.power', 'fan.speed', 'switch.power', 'climate.target', 'camera.stream']],
	['Room', ['alerts', 'alert_camera', 'audio_receive', 'remote_management']]
];

export const copy = value => JSON.parse(JSON.stringify(value));
export const short = d => d.label + ' · ' + d.id.slice(-8);

export function restrict(access, grants) {
	const a = { ...access, grants: [...grants] };
	const permits = key => grants.includes(key);
	if (a.display) {
		if (!a.area_id) return { ...a, tiles: {}, alerts: [], manager: null };
		a.tiles = {};
		for (const [id, actions] of Object.entries(access.tiles)) {
			const domain = id.split('.')[0];
			if (!permits('tiles') || (domain === 'camera' && !permits('camera.stream'))) continue;
			a.tiles[id] = actions.filter(action => permits(domain + '.' + action));
		}
		if (!permits('alerts')) a.alerts = [];
		if (!permits('alert_camera')) a.alerts = a.alerts.map(rule => ({ ...rule, camera: null }));
		if (!permits('remote_management')) a.manager = null;
	} else {
		for (const [key, field] of Object.entries(targets)) if (!permits(key)) a[field] = [];
	}
	return a;
}

export function changes(before, after, devices) {
	const lines = [];
	const name = id => devices.find(d => d.id === id)?.label ?? id;
	const diff = (previous, next, label) => {
		for (const v of previous) if (!next.includes(v)) lines.push('Remove ' + label(v));
		for (const v of next) if (!previous.includes(v)) lines.push('Add ' + label(v));
	};
	const previous = before?.grants ?? [];
	for (const key of previous) if (!after.grants.includes(key)) lines.push('Disable · ' + permissions[key][0]);
	for (const key of after.grants) if (!previous.includes(key)) lines.push('Enable · ' + permissions[key][0]);
	if (after.name !== undefined) {
		if (before?.name !== after.name) lines.unshift('Role name · ' + after.name);
		return lines;
	}
	if (before.area_id !== after.area_id) lines.push('Room · ' + (after.area_id || 'Unassigned'));
	if (after.display) {
		if (before.manager !== after.manager) lines.push('Owner phone · ' + (name(after.manager) || 'None'));
		const tiles = obj => Object.entries(obj.tiles).map(([id, a]) => id + ' · ' + (a.join(', ') || 'view only'));
		diff(tiles(before), tiles(after), v => v);
		const alerts = obj => obj.alerts.map(a => [a.source, a.kind, a.message, a.camera].filter(Boolean).join(' · '));
		diff(alerts(before), alerts(after), v => v);
	} else {
		for (const key of ['home_entities', 'cameras', 'speakers']) diff(before[key], after[key], v => v);
		for (const [key, field] of Object.entries(visitTargets)) {
			diff(before[field], after[field], v => permissions[key][0] + ' · ' + v);
		}
		diff(before.audio_targets, after.audio_targets, v => 'receiver ' + name(v));
	}
	return lines;
}

export async function request(path = '', method = 'GET', body) {
	let response;
	try {
		response = await fetch('/api/permissions' + path, {
			method, cache: 'no-store',
			headers: { 'Content-Type': 'application/json', 'X-HavenCore-Dashboard': 'permissions' },
			body: body && JSON.stringify(body)
		});
	} catch {
		throw new Error(method === 'GET' ? 'Cannot connect to HavenCore.' : 'Save status unknown. Refresh before trying again.');
	}
	const result = await response.json().catch(() => null);
	if (!response.ok || !result) {
		const detail = result?.detail;
		throw new Error(Array.isArray(detail) ? detail.map(d => d.msg).join(' ') :
			detail || 'Could not verify the response. Refresh and check the current settings.');
	}
	return result;
}
