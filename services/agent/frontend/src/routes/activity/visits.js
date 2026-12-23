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

// Activity can end before the last interval is processed. An unfamiliar
// stage says nothing about the observations, privileges or delivery.
const stages = new Map([
	['preliminary', {name:'Preliminary', text:'Only the first pass is available so far.'}],
	['improved', {name:'Improved', text:'The second pass has updated part of this visit.'}],
	['complete', {name:'Complete', text:'All current tracks have second-pass results.'}],
	['mixed', {name:'Mixed', text:'Some tracks still use the first pass. Others have second-pass results.'}],
	['first_pass_only', {name:'First pass only', text:'Activity ended with first-pass results. More detail may still arrive.'}]
]);
export const report = visit => stages.get(visit?.report_stage);
export const trackCount = visit => new Set(visit.observations.filter(o => o.kind === 'object').map(o => o.member_id)).size;

export function summary({observations, moves, evidence, links, path_version, recording, ...row}) {
	return row;
}

export async function readVisit(row, signal) {
	const visit = await request('/' + row.visit_id + '?camera=' + encodeURIComponent(row.camera), signal);
	if (visit.camera !== row.camera || visit.visit_id !== row.visit_id ||
		!Number.isInteger(visit.revision) || visit.revision < row.revision) throw new Error();
	// A reference must still belong to an observation in this report.
	visit.evidence = visit.evidence.filter(item => visit.observations.some(o =>
		o.kind === 'object' && o.member_id === item.member_id && (item.kind === 'clip'
			? Date.parse(item.start_at) <= Date.parse(o.observed_at) && Date.parse(o.observed_at) < Date.parse(item.end_at)
			: o.label === 'person' && o.face && o.id === item.observation_id)));
	for (const item of visit.evidence) {
		if (visit.state !== 'closed' || item.kind !== 'face') delete item.review;
	}
	return visit;
}

export async function readPage(query, after, signal) {
	const params = new URLSearchParams(query);
	if (after) params.set('after', after);
	const page = await request('?' + params, signal);
	if (page.items.some(row => row.camera !== params.get('camera')) || (after && page.next === after)) throw new Error();
	return page;
}

// Rebuild the loaded window with fresh cursors. A new arrival can push
// the selected visit onto one more page. Don't chase an unbounded history.
async function readWindow(query, pages, selected, signal) {
	const items = new Map();
	let next = null;
	let count = 0;
	do {
		const page = await readPage(query, next, signal);
		for (const row of page.items) {
			if (items.has(row.visit_id)) throw new Error();
			items.set(row.visit_id, row);
		}
		next = page.next;
		count++;
	} while (next && (count < pages || (count === pages && selected && !items.has(selected))));
	return {rows:[...items.values()], next, pages:count, selected:items.get(selected)};
}

// Membership in a filtered list is only established for that revision.
// On a concurrent publication, restart once with fresh cursors.
export async function refreshedHistory(query, pages, source, signal) {
	for (let attempt = 0; attempt < 2; attempt++) {
		const {rows, next, pages:count, selected} = await readWindow(query, pages, source?.visit_id, signal);
		const visit = selected ? await readVisit(selected, signal) : null;
		if (visit && visit.revision < source.revision) break;
		if (visit && query.size > 2 && selected.revision !== visit.revision) continue;
		if (visit) rows[rows.indexOf(selected)] = summary(visit);
		return {rows, next, pages:count, visit};
	}
	throw Object.assign(new Error(), {status:409});
}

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
