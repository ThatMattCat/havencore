// This client only speaks to the trusted dashboard. Media needs the same header as JSON.
export async function request(path, signal, edit, mediaType) {
	const headers = { 'X-HavenCore-Dashboard': 'camera-visits' };
	if (edit) headers['Content-Type'] = 'application/json';
	const response = await fetch('/api/camera-visits' + path, {
		headers, signal, cache: 'no-store', credentials: 'omit', mode: 'same-origin', redirect: 'error',
		method: edit ? 'POST' : 'GET', body: edit ? JSON.stringify(edit) : undefined
	});
	if (response.status !== 200) throw Object.assign(new Error(), {status: response.status});
	if (mediaType) {
		if (response.headers.get('Content-Type') !== mediaType) throw new Error();
		return response.blob();
	}
	const result = await response.json();
	if (result.schema_version !== 1) throw new Error();
	return result;
}

export const words = value => value.replaceAll('_', ' ');
export const label = value => value === 'coverage' ? 'Coverage gap' : words(value[0].toUpperCase() + value.slice(1));
export const day = iso => new Date(iso).toLocaleDateString([], {dateStyle:'medium'});
export const time = iso => new Date(iso).toLocaleTimeString([], {timeStyle:'medium'});
export const span = ({started_at, last_at}) => {
	const seconds = (Date.parse(last_at) - Date.parse(started_at)) / 1000;
	if (!seconds) return 'Single instant';
	return (seconds >= 60 ? Math.floor(seconds / 60) + 'm ' : '') + +(seconds % 60).toFixed(1) + 's';
};
export const sounds = ['knock', 'bark', 'impact', 'alarm', 'horn', 'glass_break', 'loud_change'];
export const title = row => row.labels.filter(value => value !== 'coverage').map(label).join(' · ');

export function groupMembers(observations) {
	const members = new Map();
	const counts = {};
	for (const row of observations) {
		if (row.kind === 'gap' || members.has(row.member_id)) continue;
		const name = (row.kind === 'ha' ? 'Sensor · ' : '') + label(row.label);
		counts[name] = (counts[name] || 0) + 1;
		members.set(row.member_id, {name: name + ' ' + counts[name], at: row.observed_at});
	}
	return members;
}
