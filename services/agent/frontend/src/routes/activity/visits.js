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

const faceReasons = {
	owner_label: 'An owner confirmed this label.', dismissed: 'An owner dismissed this view.',
	identity_removed: 'The identity was removed.', ambiguous_subject: 'More than one face could belong to this person.',
	conflicting_views: 'Different views suggested different people.',
	ambiguous_identity: 'Several profiles were too close to choose one.',
	gallery_changed: 'The profile changed during matching.',
	not_detected: 'No face was detected in the selected views.',
	below_quality_floor: 'The view fell below the camera’s quality threshold.',
	clipped_crop: 'Part of the face was cut off.', small_crop: 'The face was too small.',
	small_eye_distance: 'There was too little detail between the eyes.',
	low_detector_confidence: 'The face detection was too weak.',
	low_sharpness: 'The face was too blurry.', low_feature_contrast: 'Facial features lacked contrast.',
	underexposed: 'The face was too dark.', overexposed: 'The face was too bright.',
	clipped_highlights: 'Glare hid facial detail.', clipped_shadows: 'Shadows hid facial detail.',
	pose_unavailable: 'The head angle could not be measured.',
	large_pose_angle: 'The head was turned too far.', asymmetric_pose: 'The view was too far off center.'
};

export function explainFace(face) {
	const reason = faceReasons[face.reason] || ({
		unmatched: 'No profile matched this view.', identified: 'This view matched a profile.',
		no_face: 'This view could not be used for matching.', uncertain: 'There was no reliable match.'
	})[face.outcome];
	return [reason, face.quality != null && 'Quality ' + face.quality.toFixed(2),
		face.similarity != null && 'Similarity ' + face.similarity.toFixed(2)].filter(Boolean).join(' · ');
}

export function checkedPaths(visit, page, after) {
	const rows = new Map(visit.observations.map(row => [row.id, row]));
	if (visit.camera !== page.camera || page.visit_id !== visit.visit_id || page.path_version !== visit.path_version ||
		!Array.isArray(page.items) || page.items.length > 16 || rows.size !== visit.observations.length ||
		(page.next !== null && (page.items.length !== 16 || page.next !== page.items.at(-1).member_id))) throw new Error();
	let previous = after;
	for (const {member_id, anchor_id, points, simplified} of page.items) {
		const anchor = rows.get(anchor_id);
		if (anchor?.kind !== 'object' || anchor.member_id !== member_id || (previous && previous >= member_id) ||
			!Number.isFinite(Date.parse(anchor.observed_at)) || typeof simplified !== 'boolean' ||
			!Array.isArray(points) || !points[0]?.start || points.length > 128) throw new Error();
		previous = member_id;
		let last = -1;
		for (const {ms, start, x, y} of points) {
			if (!Number.isInteger(ms) || ms <= last || ms > 2147483647 || typeof start !== 'boolean' ||
				![x,y].every(n => Number.isFinite(n) && n >= 0 && n <= 1)) throw new Error();
			last = ms;
		}
	}
	return page;
}

export function position(points, index) {
	const {ms, start, x, y} = points[index];
	const previous = points[index - 1];
	const movement = start ? (!index ? 'Start' : 'Gap · new start') :
		[x > previous.x ? 'right' : x < previous.x ? 'left' : '',
		 y > previous.y ? 'down' : y < previous.y ? 'up' : ''].filter(Boolean).join(' and ') || 'same position';
	return '+' + ms / 1000 + 's · ' + movement + ' · ' + Math.round(x*100) + '% across, ' + Math.round(y*100) + '% down';
}
