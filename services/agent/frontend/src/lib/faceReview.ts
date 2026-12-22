import type { FaceDetection, Person, ReviewAction, ReviewPreview, ReviewCommand, ReviewReceipt } from './api';
import { needsReview } from './detections';

export function clock(iso: string) {
	return new Date(iso).toLocaleTimeString().replaceAll(' ', '\u00a0');
}

export function profileOption(person: Person) {
	return {value: person.id, text: person.name + ' · ' + person.id.slice(0, 8)};
}

export function namedMatch(row: FaceDetection) {
	return row.review_eligible === false && row.person_id && row.person_name?.trim() &&
		row.review_state !== 'rejected' && (row.outcome === 'identified' ||
			(row.outcome === 'unknown' && row.review_state === 'confirmed'));
}

export const uuid = (value: unknown) => typeof value === 'string' &&
	/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(value);

function validIdentity(person: Pick<ReviewPreview, 'person_id' | 'person_name' | 'review_state'>) {
	return ['auto', 'pending', 'confirmed', 'rejected'].includes(person.review_state) &&
		(person.person_id === null ? person.person_name === null :
			uuid(person.person_id) && !!person.person_name?.trim());
}

// Reopening a row after another reviewer changed it requires a fresh list.
export function matchesEvent(row: FaceDetection, p: ReviewPreview): boolean {
	if (p.id !== row.id || (row.revision != null && p.revision !== row.revision) || !Number.isSafeInteger(p.revision) || p.revision < 0 ||
		p.revision >= Number.MAX_SAFE_INTEGER || !validIdentity(p) ||
		p.review_state !== row.review_state || p.person_id !== (row.person_id ?? null) ||
		p.person_name !== (row.person_name ?? null) || typeof p.embedding_contributed !== 'boolean' ||
		(p.embedding_contributed && !p.person_id) ||
		(row.embedding_contributed != null && row.embedding_contributed !== p.embedding_contributed) ||
		!Array.isArray(p.actions) || !p.actions.length || p.actions.includes('undo') !== !!p.undo) return false;
	if (p.undo && (!uuid(p.undo.request_id) || !validIdentity(p.undo) ||
		!['label', 'correct', 'dismiss', 'add_reference'].includes(p.undo.action) ||
		(p.undo.action === 'add_reference') !== p.embedding_contributed)) return false;
	if (p.actions.every(a => a === 'undo') && p.evidence_id === null && p.crop_jpeg === null) return true;
	if (!p.crop_jpeg || p.crop_jpeg.length > 2_000_000 || !p.evidence_id ||
		!/^[0-9a-f]{64}$/.test(p.evidence_id) || row.snapshot_available !== true) return false;
	const bytes = atob(p.crop_jpeg);
	if (!bytes.startsWith('\xff\xd8') || !bytes.endsWith('\xff\xd9')) return false;
	const open = needsReview(row);
	const named = !!namedMatch(row);
	return (open || named) && p.actions.every(a => a === 'dismiss' || a === 'undo' ||
		(a === 'label' && open) || (a === 'correct' && named) ||
		(a === 'add_reference' && named && !p.embedding_contributed));
}

// crypto.randomUUID requires HTTPS. The private dashboard also supports LAN HTTP.
export function requestId() {
	const bytes = crypto.getRandomValues(new Uint8Array(16));
	bytes[6] = (bytes[6] & 15) | 64;
	bytes[8] = (bytes[8] & 63) | 128;
	const hex = Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
	return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join('-');
}

export function reviewCommand(p: ReviewPreview, action: ReviewAction, person?: Person, name?: string): ReviewCommand {
	if (!p.actions.includes(action)) throw new Error('Unavailable action');
	const command: ReviewCommand = {action, expected_revision: p.revision, request_id: requestId()};
	if (action === 'undo') return {...command, undo_request_id: p.undo!.request_id};
	command.evidence_id = p.evidence_id!;
	if (action === 'add_reference') command.person_id = p.person_id!;
	if (action === 'label' || action === 'correct') {
		if (person && uuid(person.id) && person.id !== p.person_id) command.person_id = person.id;
		else if (!person && name?.trim()) command.name = name.trim();
		else throw new Error('Invalid target');
	}
	return command;
}

export function verifiedReceipt(p: ReviewPreview, command: ReviewCommand, target: string | null, r: ReviewReceipt) {
	const learns = command.action === 'add_reference';
	if (r.id !== p.id || r.revision !== p.revision + 1 || r.request_id !== command.request_id ||
		r.action !== command.action || r.undo_request_id !== (command.undo_request_id ?? null) ||
		r.embedding_contributed !== learns || (learns ? !uuid(r.reference_id) : r.reference_id !== null) ||
		!Number.isSafeInteger(r.removed) || (p.embedding_contributed ? r.removed < 1 : r.removed !== 0)) return false;
	switch (r.action) {
		case 'label':
		case 'correct':
			return r.review_state === 'confirmed' && uuid(r.person_id) && r.person_id !== p.person_id &&
				(!command.person_id || r.person_id === command.person_id) && r.person_name === target;
		case 'dismiss':
			return r.review_state === 'rejected' && r.person_id === null && r.person_name === null;
		case 'add_reference':
		case 'undo': {
			const expected = learns ? p : p.undo!;
			return r.review_state === expected.review_state && r.person_id === expected.person_id &&
				r.person_name === expected.person_name;
		}
	}
}
