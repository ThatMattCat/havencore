import { checkedPaths, readVisit, request } from './visits.js';

const reference = ['recording_id', 'review_at', 'duration_ms', 'expires_at'];
const sameRecording = (a, b) => reference.every(key => a[key] === b?.[key]);
const unit = n => Number.isFinite(n) && n >= 0 && n <= 1;

// Times are on the original review clock. Never clamp a gap into a nearby part.
export function partAt(parts, ms) {
	let low = 0, high = parts.length;
	while (low < high) {
		const mid = (low + high) >> 1;
		if (parts[mid][1] <= ms) low = mid + 1;
		else high = mid;
	}
	return parts[low]?.[0] <= ms ? low : -1;
}

function checkCoverage(visit, index) {
	const {parts, gaps, duration_ms} = index;
	if (index.camera !== visit.camera || index.visit_id !== visit.visit_id ||
		index.path_version !== visit.path_version || !sameRecording(visit.recording, index) ||
		!Array.isArray(parts) || !Array.isArray(gaps) || parts.length > 262144 || gaps.length > 262145 ||
		!Number.isSafeInteger(duration_ms) || duration_ms <= 0) throw new Error();
	let cursor = 0, part = 0, gap = 0;
	while (part < parts.length || gap < gaps.length) {
		const pair = parts[part]?.[0] === cursor ? parts[part++] : gaps[gap++];
		if (!Array.isArray(pair) || pair.length !== 2 || pair[0] !== cursor ||
			!Number.isSafeInteger(pair[1]) || pair[1] <= cursor) throw new Error();
		cursor = pair[1];
	}
	if (cursor !== duration_ms) throw new Error();
}

// Only the recording index can identify Clear tracks. The history list and
// profile directory cannot establish a name for any particular picture.
function measurements(visit, index, people) {
	const rows = new Map(visit.observations.map(row => [row.id, row]));
	const tracks = new Map();
	let count = 0;
	if (!Array.isArray(index.strokes) || rows.size !== visit.observations.length) throw new Error();
	for (const stroke of index.strokes) {
		const {member_id, anchor_id, anchor_ms, label, samples} = stroke;
		const anchor = rows.get(anchor_id);
		if (anchor?.kind !== 'object' || anchor.member_id !== member_id || anchor.label !== label ||
			!['animal','vehicle','person'].includes(label) || !Number.isInteger(anchor_ms) || anchor_ms < 0 ||
			Date.parse(anchor.observed_at) - Date.parse(index.review_at) !== anchor_ms ||
			!Array.isArray(samples) || !samples.length || anchor_ms > samples[0].ms) throw new Error();
		const track = tracks.get(member_id) ?? {member_id, anchor_id, anchor_ms, samples:[]};
		if (track.anchor_id !== anchor_id) throw new Error();
		const identity = rows.get(stroke.identity_observation_id);
		const name = people && label === 'person' && identity?.kind === 'object' &&
			identity.member_id === member_id && identity.label === label && identity.face?.outcome === 'identified' &&
			identity.face.person_id && typeof stroke.person_name === 'string' ? stroke.person_name : '';
		let measured = 0;
		let previousPart = partAt(index.parts, samples[0].ms);
		for (const {ms, end_ms, box, score, detail} of samples) {
			const part = partAt(index.parts, ms);
			if (++count > 8192 || !Number.isInteger(ms) || !Number.isInteger(end_ms) ||
				part < 0 || ms >= end_ms || end_ms > index.parts[part][1] || ms < track.samples.at(-1)?.end_ms ||
				!Array.isArray(box) || box.length !== 4 || !box.every(unit) || box[0] >= box[2] || box[1] >= box[3] ||
				!unit(score) || (detail != null && (label === 'person' || typeof detail !== 'string'))) throw new Error();
			// A stroke can cross an adjacent size cut, never a coverage gap.
			while (previousPart < part) {
				if (index.parts[previousPart][1] !== index.parts[previousPart + 1][0]) throw new Error();
				previousPart++;
			}
			measured += end_ms - ms;
			track.samples.push({ms, end_ms, box, score, detail, name, measured, start:ms === samples[0].ms});
		}
		tracks.set(member_id, track);
	}
	return [...tracks.values()];
}

// A simplified path may omit measurements. Match retained points by exact
// anchor and clock, honoring breaks in either source.
async function overview(visit, tracks, query, signal) {
	const remaining = new Map(tracks.map(track => [track.member_id, track]));
	const paths = [];
	let after = null;
	while (remaining.size) {
		if (after) query.set('after', after);
		const page = checkedPaths(visit, await request('/' + visit.visit_id + '/paths?' + query, signal), after);
		for (const item of page.items) {
			const track = remaining.get(item.member_id);
			if (!track || item.anchor_id !== track.anchor_id) continue;
			remaining.delete(item.member_id);
			let segment = 0;
			const segments = new Map(track.samples.map(s => [s.ms, s.start ? ++segment : segment]));
			let previous;
			const points = [];
			for (const point of item.points) {
				const ms = track.anchor_ms + point.ms;
				const current = segments.get(ms);
				if (current) points.push({...point, ms, start:point.start || previous !== current});
				previous = current;
			}
			if (points.length) paths.push({...item, points});
		}
		after = page.next;
		if (!after) break;
	}
	// Prefer a path with visible motion over an isolated sighting.
	return paths.sort((a,b) => b.points.length - a.points.length);
}

function route(visit, suffix = '') {
	return '/' + visit.visit_id + '/recordings/' + encodeURIComponent(visit.recording.recording_id) + suffix;
}

export function readPart(visit, part, signal) {
	const query = new URLSearchParams({camera:visit.camera, version:visit.path_version});
	return request(route(visit, '/parts/' + part) + '?' + query, signal, null, 'video/mp4');
}

export async function readRecording(visit, people, {boxes, labels, still}, signal) {
	const fresh = await readVisit(visit, signal);
	if (fresh.revision !== visit.revision || fresh.path_version !== visit.path_version ||
		fresh.state !== 'closed' || !sameRecording(visit.recording, fresh.recording)) {
		throw Object.assign(new Error(), {status:409});
	}
	const query = new URLSearchParams({camera:visit.camera, version:visit.path_version});
	const annotated = boxes || labels || still;
	const index = await request(route(visit) + '?' + query + (annotated ? '&annotations=true' : ''), signal);
	checkCoverage(visit, index);
	const tracks = annotated ? measurements(fresh, index, people && labels) : null;
	const paths = still ? await overview(fresh, tracks, query, signal) : null;
	return {parts:index.parts, gaps:index.gaps, tracks, paths};
}
