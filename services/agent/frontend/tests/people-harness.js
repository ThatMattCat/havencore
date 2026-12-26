// For the People page tests: the page harness of the Cameras tests and a
// small in-memory face service behind the dashboard's relay paths. Invented
// data only ("Resident A", "camera.porch"). The browser never contacts a
// HavenCore instance.
import assert from 'node:assert/strict';
import { fixtures } from './fixtures.js';

export { dashboard, origin } from './cameras-harness.js';

export const uuid = n => '00000000-0000-4000-8000-' + String(n).padStart(12, '0');
export const evidence = 'a1'.repeat(32);
const noon = Date.UTC(2026, 11, 24, 12);

export const residentA = {id: uuid(500), name: 'Resident A', access_level: 'resident', notes: null};
export const residentB = {id: uuid(501), name: 'Resident B', access_level: 'guest', notes: null};

/** A reference photo. The first of a gallery is usually the primary. */
export const photo = (n, extra = {}) => ({
	id: uuid(n), path: '', source: 'upload', is_primary: false, quality_score: 0.8, created_at: '2026-12-21T14:00:00Z', ...extra
});

/** A profile with `photos` reference photos, the first one primary. Its id is uuid(500 + n). */
export const profile = (n, name, access_level = 'unknown', photos = 0, extra = {}) => ({
	id: uuid(500 + n), name, access_level, notes: null, created_at: '2026-12-01T09:00:00Z',
	images: Array.from({length: photos}, (_, i) => photo(1000 + n * 20 + i, {is_primary: !i, source: i ? 'detection_auto' : 'guided'})), ...extra
});

// One unmatched face that waits in Needs review, an hour older per number.
export function event(n, extra = {}) {
	return {
		id: uuid(n), revision: 0, camera: n % 3 ? 'camera.porch' : 'camera.drive',
		captured_at: new Date(noon - n * 3600000).toISOString(), person_id: null, person_name: null,
		confidence: null, quality_score: 0.7, outcome: 'unknown', quality_reason: 'passed_quality_floor',
		review_state: 'auto', snapshot_available: true, review_eligible: true, embedding_contributed: false,
		age: null, sex: null, ...extra
	};
}

/** What makes an event a named sighting of `person`. */
export const named = (person, extra = {}) => ({
	person_id: person.id, person_name: person.name, outcome: 'identified', confidence: 0.71,
	review_eligible: false, ...extra
});

/** What makes an event one that was ignored in a review, which can be undone. */
export const ignored = (n, extra = {}) => ({
	review_state: 'rejected', review_eligible: false,
	undo: {request_id: uuid(8000 + n), action: 'dismiss', review_state: 'auto', person_id: null, person_name: null}, ...extra
});

/** An event in which no usable face was found. */
export const faceless = {outcome: 'no_face', quality_reason: 'not_detected', quality_score: 0, review_eligible: false};

function matches(events, q) {
	const has = key => q.get(key) !== null;
	return events.filter(e =>
		(!has('camera') || e.camera === q.get('camera')) &&
		(!has('person_id') || e.person_id === q.get('person_id')) &&
		(!has('review_state') || e.review_state === q.get('review_state')) &&
		(!has('linked') || (e.person_id !== null) === (q.get('linked') === 'true')) &&
		(!has('outcome') || e.outcome === q.get('outcome')) &&
		(!has('captured_after') || Date.parse(e.captured_at) >= Date.parse(q.get('captured_after'))) &&
		(!has('captured_before') || Date.parse(e.captured_at) < Date.parse(q.get('captured_before'))) &&
		(!has('min_quality') || e.quality_score >= Number(q.get('min_quality'))) &&
		(!has('below_quality') || e.quality_score < Number(q.get('below_quality'))));
}

function tally(rows, key) {
	const counts = {};
	for (const row of rows) if (row[key] != null) counts[row[key]] = (counts[row[key]] ?? 0) + 1;
	return counts;
}

// A row as the service sends it: the undo it keeps is not part of a row.
const sent = ({undo, ...row}) => row;

/**
 * Answer the face routes from memory, with the rules of the real service:
 * paging headers, deletes only for unlinked rows at the listed revision,
 * one preview and one receipt per face, an undo for every review made
 * here. `state` holds the data, every request (`lists`, `facets`, `writes`),
 * and switches a test can set:
 *   older      answer like a face service without paging or row versions
 *   down       the service does not answer a list at all (503)
 *   fate[id]   the status to report for one item of a delete or access change
 *   preview[id], review[id]  the status to report for one face
 *   lose(path, body)  return true to drop that write without a reply
 *   hold(path) keep the answers to a write, or to a read of that path, back; returns release()
 *   away       paths (as a Set) that answer 503
 * A write that is not a POST is recorded with its `method`.
 */
export async function faceService(page, {events = [], people = []} = {}) {
	const crop = await page.evaluate(() => {
		const canvas = document.createElement('canvas');
		canvas.width = canvas.height = 96;
		const ctx = canvas.getContext('2d');
		ctx.fillStyle = '#c9dce4';
		ctx.fillRect(0, 0, 96, 96);
		ctx.fillStyle = '#3a4d63';
		ctx.beginPath();
		ctx.arc(48, 48, 40, 0, 2 * Math.PI);
		ctx.fill();
		return canvas.toDataURL('image/jpeg').split(',')[1];
	});
	const state = {
		events: events.map(e => ({...e})), people: people.map(p => ({images: [], ...p})), crop,
		lists: [], facets: [], writes: [], older: false, down: false, fate: {}, preview: {}, review: {}, lose: null, gates: {}, away: new Set(),
		hold(path) {
			let release;
			state.gates[path] = new Promise(resolve => (release = resolve));
			return () => { delete state.gates[path]; release(); };
		}
	};
	const person = p => ({...p, images: undefined, image_count: p.images.length});
	const key = e => ({id: e.id, revision: e.revision, linked: e.person_id !== null, open: e.review_eligible,
		outcome: e.outcome, review_state: e.review_state});
	const receipt = (row, command) => ({
		id: row.id, revision: row.revision, request_id: command.request_id, action: command.action,
		undo_request_id: command.undo_request_id ?? null, embedding_contributed: false, reference_id: null, removed: 0,
		review_state: row.review_state, person_id: row.person_id, person_name: row.person_name
	});

	const posts = {
		'/detections/bulk/v1/delete': body => {
			const results = body.items.map(({id, revision, ...rest}) => {
				assert.deepEqual(rest, {});
				const row = state.events.find(e => e.id === id);
				const status = state.fate[id] ?? (!row ? 'missing' : row.person_id !== null ? 'linked'
					: row.revision !== revision ? 'changed' : 'deleted');
				if (status === 'deleted') state.events = state.events.filter(e => e.id !== id);
				return {id, status};
			});
			const deleted = results.filter(r => r.status === 'deleted').length;
			return {results, deleted, files_unlinked: deleted};
		},
		'/detections/bulk/v1/preview': body => ({results: body.ids.map(id => {
			const row = state.events.find(e => e.id === id);
			const status = state.preview[id] ?? (row ? 200 : 404);
			if (status !== 200) return {id, status};
			const identity = {review_state: row.review_state, person_id: row.person_id, person_name: row.person_name};
			// An open face can be labeled or ignored. A reviewed one offers its undo and no crop.
			return {id, status, preview: row.review_eligible
				? {id, revision: row.revision, ...identity, actions: ['label', 'dismiss'], undo: null, crop_jpeg: crop, evidence_id: evidence, embedding_contributed: false}
				: {id, revision: row.revision, ...identity, actions: row.undo ? ['undo'] : ['dismiss'], undo: row.undo ?? null,
					crop_jpeg: row.undo ? null : crop, evidence_id: row.undo ? null : evidence, embedding_contributed: false}};
		})}),
		'/detections/bulk/v1/review': body => ({results: body.items.map(({id, command}) => {
			const row = state.events.find(e => e.id === id);
			if (command.action === 'undo') {
				const status = state.review[id] ?? (!row ? 404 : row.revision !== command.expected_revision ||
					!row.undo || row.undo.request_id !== command.undo_request_id ? 409 : 200);
				if (status !== 200) return {id, status};
				const {review_state, person_id, person_name} = row.undo;
				Object.assign(row, {revision: row.revision + 1, review_state, person_id, person_name, undo: null,
					review_eligible: person_id === null && ['auto', 'pending'].includes(review_state)});
				return {id, status, receipt: receipt(row, command)};
			}
			let status = state.review[id] ?? (!row ? 404 : row.revision !== command.expected_revision ||
				command.evidence_id !== evidence || !row.review_eligible ? 409 : 200);
			let target = null;
			if (status === 200 && command.action === 'label') {
				target = state.people.find(p => p.id === command.person_id);
				if (command.name) {
					// A new name must be unused, as in the single review.
					if (state.people.some(p => p.name.toLowerCase() === command.name.toLowerCase())) status = 409;
					else state.people.push(target = {id: uuid(9000 + state.people.length), name: command.name,
						access_level: 'unknown', notes: null, images: []});
				} else if (!target) status = 409;
			}
			if (status !== 200) return {id, status};
			const undo = {request_id: command.request_id, action: command.action, review_state: row.review_state,
				person_id: row.person_id, person_name: row.person_name};
			Object.assign(row, {revision: row.revision + 1, review_eligible: false, undo,
				review_state: target ? 'confirmed' : 'rejected', person_id: target?.id ?? null, person_name: target?.name ?? null});
			return {id, status, receipt: receipt(row, command)};
		})}),
		'/people/bulk/v1/access': body => {
			const results = body.ids.map(id => {
				const row = state.people.find(p => p.id === id);
				const status = state.fate[id] ?? (row ? 'updated' : 'missing');
				if (status === 'updated') row.access_level = body.access_level;
				return {id, status};
			});
			return {results, updated: results.filter(r => r.status === 'updated').length};
		}
	};

	await page.route('**/api/face/**', async route => {
		const request = route.request();
		const url = new URL(request.url());
		const path = url.pathname.slice('/api/face'.length);
		const q = url.searchParams;
		const one = /^\/people\/([^/]+)$/.exec(path);
		if (one && ['DELETE', 'PATCH'].includes(request.method())) {
			const method = request.method();
			const body = method === 'PATCH' ? request.postDataJSON() : null;
			assert.equal(request.headers().authorization, undefined);
			state.writes.push({path, body, method});
			if (state.gates[path]) await state.gates[path];
			if (state.lose?.(path, body)) return route.abort();
			const row = state.people.find(p => p.id === one[1]);
			if (!row) return route.fulfill({status: 404, json: {detail: 'Person not found'}});
			if (method === 'PATCH') {
				Object.assign(row, body);
				return route.fulfill({json: person(row)});
			}
			state.people = state.people.filter(p => p !== row);
			// The events stay and lose their name.
			for (const e of state.events) if (e.person_id === row.id) Object.assign(e, {person_id: null, person_name: null});
			return route.fulfill({json: {id: row.id, images_removed: row.images.length, qdrant_points_removed: row.images.length}});
		}
		if (request.method() === 'POST') {
			let body = null;
			try { body = request.postDataJSON(); } catch { /* an upload is not JSON */ }
			assert.equal(request.headers().authorization, undefined);
			state.writes.push({path, body});
			if (state.gates[path]) await state.gates[path];
			if (state.lose?.(path, body)) return route.abort();
			if (path === '/people') {
				if (state.people.some(p => p.name.toLowerCase() === body.name.toLowerCase())) return route.fulfill({status: 409, json: {detail: 'Name is taken'}});
				const row = {id: uuid(9000 + state.people.length), name: body.name, access_level: 'unknown', notes: null,
					created_at: new Date(noon).toISOString(), images: []};
				state.people.push(row);
				return route.fulfill({status: 201, json: person(row)});
			}
			// An uploaded photo. `fate.upload` is the status that refuses it.
			const upload = /^\/people\/([^/]+)\/images$/.exec(path);
			if (upload) {
				if (state.fate.upload) return route.fulfill({status: state.fate.upload, json: {detail: 'Refused'}});
				const owner = state.people.find(p => p.id === upload[1]);
				const image = photo(9500 + owner.images.length, {is_primary: !owner.images.length});
				owner.images.push(image);
				return route.fulfill({status: 201, json: {id: image.id, quality_score: image.quality_score, faces_detected: 1}});
			}
			const first = /^\/people\/([^/]+)\/images\/([^/]+)\/set-primary$/.exec(path);
			if (first) {
				const owner = state.people.find(p => p.id === first[1]);
				owner.images = owner.images.map(i => ({...i, is_primary: i.id === first[2]}));
				return route.fulfill({json: {id: first[2], is_primary: true}});
			}
			const photos = /^\/people\/([^/]+)\/images\/bulk\/v1\/delete$/.exec(path);
			if (photos) {
				const owner = state.people.find(p => p.id === photos[1]);
				const before = owner.images.length;
				const results = body.ids.map(id => {
					const image = owner.images.find(i => i.id === id);
					const status = state.fate[id] ?? (!image ? 'missing' : image.is_primary ? 'protected' : 'deleted');
					// An automatic photo goes with the photo it was learned from.
					if (status === 'deleted') owner.images = owner.images.filter(i => i.id !== id && i.learned_from !== id);
					return {id, status};
				});
				const deleted = results.filter(r => r.status === 'deleted').length;
				return route.fulfill({json: {results, deleted, removed: before - owner.images.length}});
			}
			return posts[path] ? route.fulfill({json: posts[path](body)}) : route.fallback();
		}
		if (state.gates[path]) await state.gates[path];
		if (state.away.has(path)) return route.fulfill({status: 503, json: {detail: 'Face service unavailable'}});
		if (path === '/detections') {
			state.lists.push(url.search);
			if (state.down) return route.fulfill({status: 503, json: {detail: 'Face service unavailable'}});
			if (q.get('grouped') === 'true') return route.fulfill({json: state.events.filter(e => e.review_eligible).slice(0, 100).map(sent)});
			// Named sightings of one person, newest first: what a profile card's "last seen" reads.
			if (q.get('visitors_only') === 'true') {
				const rows = state.events.filter(e => e.person_id !== null && (q.get('person_id') === null || e.person_id === q.get('person_id')));
				return route.fulfill({json: rows.slice(0, Number(q.get('limit') ?? 20)).map(sent)});
			}
			const limit = Number(q.get('limit') ?? 20);
			if (state.older) {
				return route.fulfill({json: state.events.slice(0, limit).map(sent).map(({revision, ...row}) => row)});
			}
			const rows = matches(state.events, q);
			const start = Number(q.get('cursor')?.slice(1) ?? 0);
			const headers = {'X-Total-Count': String(rows.length)};
			if (start + limit < rows.length) headers['X-Next-Cursor'] = 'o' + (start + limit);
			return route.fulfill({json: rows.slice(start, start + limit).map(sent), headers});
		}
		if (path === '/detections/matching/v1') {
			const rows = matches(state.events, q);
			const limit = Number(q.get('limit'));
			return route.fulfill({json: {total: rows.length, truncated: rows.length > limit, items: rows.slice(0, limit).map(key)}});
		}
		if (path === '/detections/facets/v1') {
			state.facets.push(url.search);
			// An older service has no such route.
			if (state.older) return route.fulfill({status: 404, json: {detail: 'Not Found'}});
			const rows = matches(state.events, q);
			const linked = rows.filter(e => e.person_id !== null).length;
			return route.fulfill({json: {
				total: rows.length, open: rows.filter(e => e.review_eligible).length, linked, unlinked: rows.length - linked,
				cameras: tally(rows, 'camera'), outcomes: tally(rows, 'outcome'), review_states: tally(rows, 'review_state'),
				people: tally(rows, 'person_id')
			}});
		}
		if (path === '/people') return route.fulfill({json: state.people.map(person)});
		const owner = state.people.find(p => path === '/people/' + p.id || path === `/people/${p.id}/gallery/v1`);
		if (owner && path.endsWith('/gallery/v1')) {
			// The coverage report names every photo of the gallery, each with its view.
			const images = owner.images.map(i => ({id: i.id, source: i.source, is_primary: i.is_primary, quality_score: i.quality_score,
				camera: 'camera.porch', available: true, conditions: {angle: 'front', lighting: 'day', outdoor: false, hat: false}}));
			return route.fulfill({json: {...fixtures['/face/people/sample/gallery/v1'], person_id: owner.id, images}});
		}
		if (one && !owner) return route.fulfill({status: 404, json: {detail: 'Person not found'}});
		if (owner) return route.fulfill({json: {...person(owner), images: owner.images}});
		if (path.endsWith('/bytes')) return route.fulfill({contentType: 'image/jpeg', body: Buffer.from(crop, 'base64')});
		return route.fallback();
	});
	return state;
}
