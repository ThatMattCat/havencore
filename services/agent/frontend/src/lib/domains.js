import {
	Lightbulb, Plug, Speaker, Thermometer, Gauge, Radio, Blinds, Fan, LockKeyhole, Cctv,
	Zap, Clapperboard, UserRound, CloudSun, ToggleRight, Cpu, Bell, MapPin, Tv
} from '$lib/icons';

const domains = new Map([
	['light', ['Lights', Lightbulb]], ['switch', ['Switches', Plug]],
	['climate', ['Climate', Thermometer]], ['media_player', ['Media players', Speaker]],
	['fan', ['Fans', Fan]], ['cover', ['Covers', Blinds]], ['lock', ['Locks', LockKeyhole]],
	['camera', ['Cameras', Cctv]], ['sensor', ['Sensors', Gauge]], ['binary_sensor', ['Binary sensors', Radio]],
	['automation', ['Automations', Zap]], ['scene', ['Scenes', Clapperboard]], ['person', ['People', UserRound]],
	['weather', ['Weather', CloudSun]], ['input_boolean', ['Toggles', ToggleRight]],
	['alarm_control_panel', ['Alarms', Bell]], ['zone', ['Zones', MapPin]], ['remote', ['Remotes', Tv]]
]);

export function homeDomains(summary) {
	const order = [...domains.keys()];
	return (summary?.domains ?? []).filter(d => d.total > 0).map(d => {
		const [label, icon] = domains.get(d.domain) ?? [d.domain.replaceAll('_', ' '), Cpu];
		return { ...d, label, icon, rank: domains.has(d.domain) ? order.indexOf(d.domain) : order.length };
	}).sort((a,b) => a.rank - b.rank);
}
