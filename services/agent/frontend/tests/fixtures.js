// Synthetic dashboard responses only. The browser never contacts a HavenCore instance.
import { cameraFixtures } from './fixtures-cameras.js';
const now = Date.now();
const ago = (minutes) => new Date(now - minutes * 60000).toISOString();
const servers = { homeassistant: 20, general: 9, plex: 8, music_assistant: 7, memory: 3, mqtt: 2, github: 5, face: 5, vision: 4, device: 3, reminder: 3 };
const conversations = ['Kitchen display', 'Office browser', 'Phone', 'Living room', null].map((device_name, i) => ({
	id: i + 1, session_id: 'test-session-' + i, message_count: 2 + i * 2, metadata: { device_name },
	created_at: ago([8, 72, 190, 455, 1350][i]), agent_name: 'Selene'
}));
const person = { id: 'sample', name: 'Robin', access_level: 'unknown', images: [], created_at: ago(60) };
const lights = [
	'Kitchen island', 'Reading lamp', 'Garden lights', 'Porch light', 'Desk lamp', 'Entryway',
	'Dining room', 'Hallway', 'Office ceiling', 'Pantry', 'Kitchen counter', 'Bedroom',
	'Garage', 'Staircase', 'Studio', 'Wall sconces', 'Cabinet lights', 'Patio'
];
const domains = [
	['light', 18, 7], ['switch', 13, 5], ['media_player', 6, 2], ['fan', 4, 2], ['cover', 5, 2],
	['automation', 24, 19], ['binary_sensor', 28, 7], ['camera', 4, 0], ['scene', 3, 0], ['sensor', 37, 0]
].map(([domain, total, active]) => ({ domain, total, active }));
const entities = domains.flatMap(({domain, total, active}) => Array.from({length: total}, (_, i) => {
	const label = domain.replaceAll('_', ' ');
	const friendly_name = domain === 'light' ? lights[i] : domain === 'scene' ? ['Movie night','Reading','Relax'][i] :
		label[0].toUpperCase() + label.slice(1) + ' ' + (i + 1);
	const isActive = domain === 'light' ? [0,1,3,6,9,13,17].includes(i) : i < active;
	const state = domain === 'light' && i === 5 ? 'unavailable' : isActive ? 'on' : 'off';
	return { domain, friendly_name, entity_id: domain + '.' + friendly_name.toLowerCase().replaceAll(' ', '_'),
		state, last_changed: ago((i + 1) * 8) };
}));
const agenda = ['Morning briefing', 'Water the garden', 'Office lights', 'Air quality', 'Afternoon recap',
	'Check the greenhouse', 'Evening summary', 'Quiet hours'].map((name, i) => {
	const hour = 7 + i * 2;
	const next = new Date(now);
	next.setHours(hour, 0, 0, 0);
	if (next.getTime() <= now) next.setDate(next.getDate() + 1);
	return {
		id: i + 1, name, enabled: true, kind: ['briefing','reminder','routine','routine'][i % 4],
		autonomy_level: 'notify', schedule_cron: '0 ' + hour + ' * * *',
		next_fire_at: next.toISOString(), last_fired_at: new Date(next.getTime() - 86400000).toISOString()
	};
});
/** Camera notifications as a new install stores them: off, with the careful defaults. */
export const notifyDefaults = () => ({
	enabled: false, cameras: {}, revision: 0,
	phone: {enabled: true, levels: ['concern'], max_per_hour: 4,
		quiet: {concern: {on: false, start: '22:00', end: '07:00'}, notable: {on: true, start: '22:00', end: '07:00'}}},
	speaker: {enabled: false, levels: ['concern'], max_per_hour: 2, mode: 'speak', targets: [], say_names: false, volume: null,
		quiet: {concern: {on: true, start: '22:00', end: '07:00'}, notable: {on: true, start: '22:00', end: '07:00'}}}
});

export const fixtures = {
	'/autonomy/reminders': {tasks: []}, '/tts/players': {players: []},
	'/status': {
		agent: { name: 'Selene', healthy: true }, llm: { healthy: true, models: { data: [{ id: 'local-assistant' }] } },
		database: { connected: true }, mcp: { configured_servers: Object.keys(servers), connected_servers: Object.keys(servers), failed_servers: {}, tools_by_server: servers, total_mcp_tools: 69 }
	},
	'/system/llm-provider': { provider: 'vllm', model: 'local-assistant' },
	'/tools': { total: 69, tools_by_server: Object.fromEntries(Object.entries(servers).map(([key, n]) => [key, Array.from({length: n}, (_, i) => ({name: key + '_' + i}))])) },
	'/conversations': { conversations },
	'/conversations/test-session-0': { conversation: [{ messages: [{ role: 'user', content: 'Sample question' }, {role: 'assistant', content: 'Sample reply'}] }] },
	'/ha/entities/summary': {domains},
	'/ha/entities': {entities},
	'/ha/automations': {automations: entities.filter(e => e.domain === 'automation').map(e => ({...e, last_triggered: ago(20)}))},
	'/ha/scenes': {scenes: entities.filter(e => e.domain === 'scene')},
	'/memory/stats': { l4_count: 3, l4_est_tokens: 39, l3_count: 142, l2_count: 1103, pending_proposals: 2 },
	'/memory/runs': {runs: [{triggered_at: ago(72), status: 'success'}]},
	'/memory/l4': {entries: ['Use metric units.', 'Use a 24-hour clock.', 'Keep the daily summary short.'].map((text, i) =>
		({id: i + 1, text, importance: 8 - i, timestamp: ago(3600 + i * 1440)}))},
	'/memory/l4/proposals': {proposals: ['Use degrees Celsius.', 'Show times in UTC.'].map((text, i) =>
		({id: i + 1, text, importance: 5, source_ids: [1]}))}, '/memory/l3': {}, '/agent/phase': {phase: 'operating'},
	'/autonomy/status': {running: true, paused: false, rate_limit_per_hour: 60, mqtt_connected: true, subscribed_topics: ['test'], runs_last_hour: 12, last_dispatch_at: ago(7)},
	'/autonomy/events/summary': {mqtt: {connected: true, subscribed_topics: ['test']}, deferred_runs_pending: 0},
	'/autonomy/items': {items: agenda},
	'/autonomy/runs/awaiting': {runs: []}, '/autonomy/runs': {runs: []},
	'/metrics/summary': {
		server_day: ago(0).slice(0, 10), turns_today: 48, avg_total_ms: 1850, avg_llm_ms: 1350, p95_total_ms: 3910, cache_hit_rate: 0.72,
		per_day: [12, 28, 22, 48, 31, 29, 39, 25, 32, 18, 41, 36, 54, 48].map((turns,i) => ({day: ago((13-i)*1440).slice(0,10), turns}))
	},
	'/metrics/turns': {turns: conversations.map(({created_at, metadata}, i) => ({
		created_at, device_name: metadata.device_name, total_ms: 1380 + 200*i, llm_ms: 1130 + 200*i, tool_ms_total: 250,
		iterations: 2, tool_calls: [{name: 'homeassistant_read', ms: 250}]
	}))},
	'/metrics/top-tools': {tools: [
		{name: 'homeassistant_read',count: 64, avg_ms: 230}, {name: 'memory_search',count: 31, avg_ms: 190},
		{name: 'weather',count: 23, avg_ms: 290}, {name: 'play_music',count: 12, avg_ms: 490}
	]},
	'/face/people/sample/gallery/v1': {person_id:'sample', images:[], suggestions:[],
		coverage:{front:0,left:0,right:0,day:0,ir:0,outdoor:0,hat:0}, missing:['front','left','right','day','ir','outdoor','hat']},
	'/face/admin/rescan-unknowns': {job: null},
	'/face/people': [person], '/face/people/sample': person, '/face/detections': [], '/face/cameras': [],
	'/cameras/overview': {states_available:true, registry_available:true, settings_available:true, cameras: [{camera_entity:'camera.porch',name:'Porch',status:'available',preview_enabled:false,zone:'porch',zone_label:'Porch'}],zones:['porch']},
	'/permissions': {
		revision: 'example', requires: {people_enroll:'people_review', people_review:'people_read', event_notify:'event_read'},
		roles: [{id: 'guest', name: 'Guest', display: false, grants: ['home_read']}],
		devices: [{id: 'sample-phone', label: 'Test phone', display: false, scopes: ['home_read'],
			access: {role_id: null, display: false, grants: ['home_read'], home_entities: [], speakers: [], cameras: [],
				event_cameras: [], audio_targets: []}}]
	}, '/permissions/catalog': {entities: [],areas:{}},
	'/camera-events/cameras': {cameras: [{id: 'porch', name: 'Front porch'}, {id: 'yard', name: 'Back yard'}]},
	'/camera-notify': {
		settings: notifyDefaults(), defaults: notifyDefaults(), mode: 'shadow',
		follower: {running: true, last_poll: '2027-01-12T14:09:58+00:00', worker: 'ok', error: null},
		home: {zone: 'America/Los_Angeles', time: '06:10'}, fresh_minutes: 15,
		cameras: [{id: 'porch', name: 'Front porch'}, {id: 'yard', name: 'Back yard'}],
		phones: [], displays: [], hints_ready: true, replay: null, max_replay_days: 60
	},
	'/camera-notify/decisions': {decisions: [], days: []}, '/camera-notify/events': {events: {}},
	...cameraFixtures,
	'/tts/voices': { voices: [{id: 'test', label: 'Sample',kind: 'bundled'}], formats: ['wav'], default: 'test' },
	...Object.fromEntries(['stt','tts','comfy','vision'].map(key => ['/'+key+'/health', {status:'healthy'}]))
};

fixtures['/face/detections'] = [{
	id: 'sample', camera: 'camera.porch', captured_at: ago(8), confidence: null, review_state: 'pending',
	outcome: 'unknown', quality_reason: 'passed_quality_floor', quality_score: .84,
	snapshot_available: true, review_eligible: true
}];
fixtures['/comfy/health'] = {
	status: 'healthy', enhance: true,
	aspect_ratios: ['1:1','4:3','3:4','3:2','2:3','16:9','9:16'].map(ratio => {
		const [width, height] = ratio.split(':').map(Number);
		return {ratio, width: width * 128, height: height * 128};
	})
};
