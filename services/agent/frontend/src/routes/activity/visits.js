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
export const time = iso => new Date(iso).toLocaleTimeString([], {timeStyle:'medium'}).replaceAll(' ', '\u00a0');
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

// An offer belongs to one full crop. Never transfer a match to a different sighting.
export function reviewLabels(visit, available) {
	const faces = visit.observations.filter(o => o.face);
	const matched = new Set(faces.filter(o => o.face.outcome === 'identified').map(o => o.member_id));
	const crops = items => items.filter(e => e.kind === 'face');
	const saved = new Set(crops(visit.evidence).map(e => e.observation_id));
	const current = new Set(crops(available).map(e => e.observation_id));
	const offered = new Set(crops(available).filter(e => e.review).map(e => e.observation_id));
	const labels = new Map();
	for (const {id, member_id, face} of faces) {
		let reason;
		if (offered.has(id)) reason = 'Visit review available. Choose Review face under Still image.';
		else if (face.reason === 'dismissed') reason = 'No review · This sighting was dismissed.';
		else if (face.outcome === 'no_face' || face.reason === 'below_quality_floor') reason = 'No review · No usable face in this view.';
		else if (face.outcome === 'unmatched' && matched.has(member_id)) reason = 'No unmatched review · Another view of this track has a match.';
		else if (visit.state !== 'closed') reason = 'Review unavailable until the visit closes.';
		else if (!saved.has(id)) reason = 'No review · No full crop available.';
		else if (!current.has(id)) reason = 'No review · Crop expired or unavailable.';
		else reason = 'No review offered for this crop. Only selected full crops qualify.';
		labels.set(id, reason);
	}
	return labels;
}
