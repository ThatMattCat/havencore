// What the rest of the dashboard is answered with for the README pictures:
// the answers of tests/fixtures.js on the demo household's clock (see
// world.js), with a little more in them. Invented, like everything here.
import { fixtures as base } from '../fixtures.js';
import { boxAt } from './scenes.js';
import { NOW } from './world.js';

const ago = (minutes) => new Date(NOW - minutes * 60000).toISOString();

// The eleven tool servers and how many tools each has.
const servers = { device_action: 5, face: 5, general: 8, github: 7, homeassistant: 20, mqtt: 1, music_assistant: 8, plex: 5, qdrant: 3, reminder: 3, vision: 5 };
const tools = Object.values(servers).reduce((sum, n) => sum + n, 0);
const MODEL = 'meta-models/Muse-Glimmer-1.5-30B';

const SESSIONS = ['7c1e52a4-90b3-4f6d-8a21-3e5b9d04c6f1', '2b9f0e6d-51c7-4a38-b0d4-4559881f6c1d', 'e04a7b13-2c8d-4f95-a6e0-91d3c5b72a48', '5d83c1f9-7e20-4b6a-9c14-0a6f2e8d3b57', 'a91c4e07-3b5d-4082-8f6e-c27d1b9e4a03'];
const talks = [
	['Kitchen display', 8, 6], ['Office browser', 72, 4], ['Phone', 190, 6], ['Living room', 455, 8], ['Studio', 1350, 10]
].map(([device_name, minutes, message_count], i) => ({ id: i + 1, session_id: SESSIONS[i], message_count, metadata: { device_name }, created_at: ago(minutes), agent_name: 'Selene' }));
const herbs = [
	['user', 'Could we use the herbs from the garden tonight?'], ['assistant', 'Yes. Try lemon pasta with basil and parsley.'],
	['user', 'I have mint, too. Where would it work?'], ['assistant', 'Toss torn mint with sliced cucumber as a side for the pasta.'],
	['user', 'How much pasta for four?'], ['assistant', 'Use 400 g of dried pasta, two lemons and a good handful of each herb.']
].map(([role, content]) => ({ role, content }));

const lights = ['Kitchen island', 'Reading lamp', 'Garden lights', 'Porch light', 'Desk lamp', 'Entryway', 'Dining room', 'Hallway', 'Office ceiling',
	'Pantry', 'Kitchen counter', 'Bedroom', 'Garage', 'Staircase', 'Studio', 'Wall sconces', 'Cabinet lights', 'Patio'];
const domains = [['light', 18, 7], ['switch', 13, 5], ['media_player', 6, 2], ['fan', 4, 2], ['cover', 5, 2], ['automation', 24, 19],
	['binary_sensor', 28, 7], ['camera', 4, 0], ['scene', 3, 0], ['sensor', 37, 0]].map(([domain, total, active]) => ({ domain, total, active }));
const entities = domains.flatMap(({ domain, total, active }) => Array.from({ length: total }, (_, i) => {
	const label = domain.replaceAll('_', ' ');
	const friendly_name = domain === 'light' ? lights[i] : domain === 'scene' ? ['Movie night', 'Reading', 'Relax'][i] : label[0].toUpperCase() + label.slice(1) + ' ' + (i + 1);
	const on = domain === 'light' ? [0, 2, 3, 6, 9, 13, 17].includes(i) : i < active;
	return { domain, friendly_name, entity_id: domain + '.' + friendly_name.toLowerCase().replaceAll(' ', '_'), state: domain === 'light' && i === 5 ? 'unavailable' : on ? 'on' : 'off', last_changed: ago((i + 1) * 8) };
}));

const agenda = ['Morning briefing', 'Water the herbs', 'Office lights', 'Air quality', 'Afternoon recap', 'Check the greenhouse', 'Evening summary', 'Quiet hours'].map((name, i) => {
	const hour = 7 + i * 2;
	const next = new Date(NOW);
	next.setUTCHours(hour + 7, 0, 0, 0);
	if (next.getTime() <= NOW) next.setUTCDate(next.getUTCDate() + 1);
	return { id: i + 1, name, enabled: true, kind: ['briefing', 'reminder', 'routine', 'routine'][i % 4], autonomy_level: 'notify', schedule_cron: `0 ${hour} * * *`,
		next_fire_at: next.toISOString(), last_fired_at: new Date(next.getTime() - 86400000).toISOString() };
});

const devices = ['Office browser', 'Kitchen display', 'Phone', 'Living room'];
const turns = Array.from({ length: 100 }, (_, i) => {
	const device_name = devices[i % 3 === 0 ? 0 : i % 3 === 1 ? (i % 12 === 1 ? 3 : 1) : i % 5 === 2 ? 3 : 2];
	const total_ms = 1300 + ((i * 137) % 900), tool = 180 + ((i * 53) % 240);
	return { created_at: ago(6 + i * 41), device_name, total_ms, llm_ms: total_ms - tool, tool_ms_total: tool, iterations: 2, tool_calls: [{ name: 'ha_get_state', ms: tool }] };
});

export const fixtures = {
	...base,
	'/status': {
		agent: { name: 'Selene', healthy: true }, llm: { healthy: true, models: { data: [{ id: MODEL }] } }, database: { connected: true },
		mcp: { configured_servers: Object.keys(servers), connected_servers: Object.keys(servers), failed_servers: {}, tools_by_server: servers, total_mcp_tools: tools }
	},
	'/system/llm-provider': { provider: 'vllm', model: MODEL },
	'/tools': { total: tools, tools_by_server: Object.fromEntries(Object.entries(servers).map(([key, n]) => [key, Array.from({ length: n }, (_, i) => ({ name: `${key}_${i + 1}` }))])) },
	'/conversations': { conversations: talks },
	['/conversations/' + SESSIONS[0]]: { conversation: [{ messages: herbs }] },
	'/ha/entities/summary': { domains },
	'/ha/entities': { entities },
	'/ha/automations': { automations: entities.filter((e) => e.domain === 'automation').map((e) => ({ ...e, last_triggered: ago(20) })) },
	'/ha/scenes': { scenes: entities.filter((e) => e.domain === 'scene') },
	'/memory/runs': { runs: [{ triggered_at: ago(72), status: 'success' }] },
	'/memory/l4': { entries: ['Use metric units.', 'Use a 24-hour clock.', 'Keep the daily summary short.'].map((text, i) => ({ id: i + 1, text, importance: 8 - i, timestamp: ago(3600 + i * 1440) })) },
	'/autonomy/status': { running: true, paused: false, rate_limit_per_hour: 60, mqtt_connected: true, subscribed_topics: ['home/#'], runs_last_hour: 12, last_dispatch_at: ago(7) },
	'/autonomy/items': { items: agenda },
	'/tts/players': { players: ['Kitchen', 'Living room', 'Office'] },
	'/tts/voices': { voices: [{ id: 'olivia', label: 'Olivia', kind: 'bundled' }, { id: 'james', label: 'James', kind: 'bundled' }], formats: ['wav'], default: 'olivia' },
	'/metrics/summary': {
		server_day: new Date(NOW - 7 * 3600000).toISOString().slice(0, 10), turns_today: 48, avg_total_ms: 1850, avg_llm_ms: 1350, p95_total_ms: 3910, cache_hit_rate: 0.72,
		per_day: [12, 28, 22, 48, 31, 29, 39, 25, 32, 18, 41, 36, 54, 48].map((count, i) => ({ day: new Date(NOW - 7 * 3600000 - (13 - i) * 86400000).toISOString().slice(0, 10), turns: count }))
	},
	'/metrics/turns': { turns },
	'/metrics/top-tools': { tools: [{ name: 'ha_get_state', count: 64, avg_ms: 230 }, { name: 'query_memory', count: 31, avg_ms: 190 }, { name: 'get_weather_forecast', count: 23, avg_ms: 290 }, { name: 'mass_play_media', count: 12, avg_ms: 490 }] },
	// Stills and locations: the cameras Home Assistant knows, one of them with stills enabled.
	'/cameras/overview': {
		states_available: true, registry_available: true, settings_available: true, zones: ['porch', 'garden', 'side', 'garage'],
		cameras: [['garden', 'Garden path', true, 'garden', 'Garden'], ['porch', 'Front porch', false, 'porch', 'Porch'], ['gate', 'Side gate', false, 'side', 'Side'], ['garage', 'Garage', false, 'garage', 'Garage']]
			.map(([id, name, preview_enabled, zone, zone_label]) => ({ camera_entity: 'camera.' + id, name, status: 'available', preview_enabled, zone, zone_label }))
	},
	'/camera-events/cameras': { cameras: [{ id: 'porch', name: 'Front porch' }, { id: 'garden', name: 'Garden' }, { id: 'gate', name: 'Side gate' }] }
};

// --- Chat --------------------------------------------------------------------

const REPLIES = [
	{
		tool: 'describe_camera_snapshot', args: { camera_name: 'garden', prompt: 'What is on the garden path?' },
		result: 'A ginger cat stands on the stone path near the back steps, looking at the camera. Path lights are on. Nobody else is in view.',
		content: 'There’s a **ginger cat** on the path by the back steps. It’s looking straight at the camera.',
		metric: { llm_ms: 1840, tool_ms_total: 580, total_ms: 2420, iterations: 2, tool_calls: [{ name: 'describe_camera_snapshot', ms: 580 }] }
	},
	{
		tool: 'ha_get_state', args: { entity_id: 'light.garden_lights' }, result: { entity_id: 'light.garden_lights', state: 'on', brightness: 180 },
		content: 'Yes, the **garden lights are on**.',
		metric: { llm_ms: 982, tool_ms_total: 138, total_ms: 1120, iterations: 2, tool_calls: [{ name: 'ha_get_state', ms: 138 }] }
	}
];

/** Selene's side of the chat socket: a session, then one prepared reply per question. */
export function chat(socket) {
	let asked = 0;
	const say = (frame) => socket.send(JSON.stringify(frame));
	socket.onMessage((raw) => {
		const frame = JSON.parse(raw);
		if (frame.type === 'session') return say({ type: 'session', session_id: '4559881f-6c1d-4b7a-9f0e-2d5a8c3b7e10' });
		if (!frame.message) return;
		const reply = REPLIES[asked++ % REPLIES.length];
		say({ type: 'tool_call', tool: reply.tool, args: reply.args });
		say({ type: 'tool_result', tool: reply.tool, result: reply.result });
		say({ type: 'metric', ...reply.metric });
		say({ type: 'done', content: reply.content });
	});
}

/** The cat on the garden path, as the garden camera's still shows it. */
export const stillFigures = () => [{ kind: 'animal', box: boxAt('garden', 'cat', 0.57, 0.68, 1.5), look: 'cat', facing: -1, phase: 1 }];
