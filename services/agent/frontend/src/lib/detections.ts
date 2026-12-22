import type { FaceDetection } from './api';

// An older server can return any unlinked event from the review endpoint.
export function needsReview(d: FaceDetection): boolean {
	return d.review_eligible === true && d.snapshot_available === true &&
		d.outcome === 'unknown' && d.person_id == null && d.person_name == null &&
		(d.review_state === 'auto' || d.review_state === 'pending');
}

export function noFace(d: FaceDetection): boolean {
	return d.outcome === 'no_face' || (d.outcome == null && d.person_id == null &&
		d.person_name == null && d.quality_score === 0 && d.confidence == null &&
		!d.embedding_contributed && d.review_state !== 'confirmed');
}

export function activityTitle(d: FaceDetection): string {
	if (d.person_name?.trim()) return d.person_name;
	if (d.person_id || d.review_state === 'confirmed' || d.outcome === 'identified') {
		return 'Profile unavailable';
	}
	if (noFace(d)) {
		if (d.quality_reason === 'not_detected') return 'No face detected';
		if (d.quality_reason === 'below_quality_floor') return 'Face quality too low';
		return 'No usable face';
	}
	return d.outcome === 'unknown' ? 'Unmatched face' : 'Uncertain identity';
}

export function activityStatus(d: FaceDetection, review: boolean): string {
	if (d.review_state === 'confirmed') return 'Confirmed';
	if (d.review_state === 'rejected') return 'Ignored';
	if (review) return 'Needs review';
	return d.person_id ? 'Automatic' : 'Activity only';
}
