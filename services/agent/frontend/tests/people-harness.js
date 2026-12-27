// For the People page tests: the page harness of the Cameras tests and a
// small in-memory face service behind the dashboard's relay paths. Invented
// data only ("Resident A", "camera.porch"). The browser never contacts a
// HavenCore instance.
import assert from 'node:assert/strict';
import { fixtures } from './fixtures.js';

export { dashboard, origin } from './cameras-harness.js';

export const uuid = n => '00000000-0000-4000-8000-' + String(n).padStart(12, '0');
const noon = Date.UTC(2026, 11, 24, 12);

/** A reference photo. The first of a gallery is usually the primary. */
export const photo = (n, extra = {}) => ({
	id: uuid(n), path: '', source: 'upload', is_primary: false, quality_score: 0.8, created_at: '2026-12-21T14:00:00Z', ...extra
});

/** A profile with `photos` reference photos, the first one primary. Its id is uuid(500 + n). */
export const profile = (n, name, access_level = 'unknown', photos = 0, extra = {}) => ({
	id: uuid(500 + n), name, access_level, notes: null, created_at: '2026-12-01T09:00:00Z',
	images: Array.from({length: photos}, (_, i) => photo(1000 + n * 20 + i, {is_primary: !i, source: i ? 'detection_confirmed' : 'guided'})), ...extra
});

/**
 * Answer the face routes from memory, with the rules of the real service:
 * the primary photo is never deleted and a name is used once. `state` holds
 * the data, every write (`writes`), and switches a test can set:
 *   fate[id]   the status to report for one item of a delete or access change
 *   lose(path, body)  return true to drop that write without a reply
 *   hold(path) keep the answers to a write, or to a read of that path, back; returns release()
 *   away       paths (as a Set) that answer 503
 * A write that is not a POST is recorded with its `method`.
 */
export async function faceService(page, {people = []} = {}) {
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
		people: people.map(p => ({images: [], ...p})), crop,
		writes: [], fate: {}, lose: null, gates: {}, away: new Set(),
		hold(path) {
			let release;
			state.gates[path] = new Promise(resolve => (release = resolve));
			return () => { delete state.gates[path]; release(); };
		}
	};
	const person = p => ({...p, images: undefined, image_count: p.images.length});
	const posts = {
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
				const results = body.ids.map(id => {
					const image = owner.images.find(i => i.id === id);
					const status = state.fate[id] ?? (!image ? 'missing' : image.is_primary ? 'protected' : 'deleted');
					if (status === 'deleted') owner.images = owner.images.filter(i => i.id !== id);
					return {id, status};
				});
				const deleted = results.filter(r => r.status === 'deleted').length;
				return route.fulfill({json: {results, deleted}});
			}
			return posts[path] ? route.fulfill({json: posts[path](body)}) : route.fallback();
		}
		if (state.gates[path]) await state.gates[path];
		if (state.away.has(path)) return route.fulfill({status: 503, json: {detail: 'Face service unavailable'}});
		if (path === '/people') return route.fulfill({json: state.people.map(person)});
		const owner = state.people.find(p => path === '/people/' + p.id || path === `/people/${p.id}/gallery/v1`);
		if (owner && path.endsWith('/gallery/v1')) {
			// The coverage report names every photo of the gallery, each with its view.
			const images = owner.images.map(i => ({id: i.id, source: i.source, is_primary: i.is_primary,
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
