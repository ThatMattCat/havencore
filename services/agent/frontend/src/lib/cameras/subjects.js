// The subjects of an analysed event. No framework, so tests can use it.
import { FACE_RESULTS, SPECIES_BY } from './format.js';

/**
 * One row per subject: a person whose track broke into pieces is one row.
 * Events analysed before tracks were grouped get one subject per track.
 * Each subject gains `rows` (its tracks, in order) and `faces` (the saved
 * face pictures with their scores).
 */
export function subjectsOf(analysis) {
	const all = analysis?.tracks ?? [];
	if (!analysis?.subjects) return all.map((t) => ({ ...t, rows: [t], faces: t.faces ?? (t.face ? [{ file: t.id }] : []) }));
	const byId = new Map(all.map((t) => [t.id, t]));
	const faces = new Map(all.flatMap((t) => (t.faces ?? []).map((f) => [f.file, f])));
	return analysis.subjects.map((s) => ({
		...s,
		rows: s.tracks.map((id) => byId.get(id)).filter(Boolean),
		faces: (s.faces ?? []).map((file) => faces.get(file) ?? { file })
	}));
}

/** The subjects to show: still objects and those in an ignore area only on request. */
export const shownSubjects = (all, { still = false, ignored = false } = {}) =>
	all.filter((s) => (still || !s.static) && (ignored || !s.ignored));

/** A subject's name, species or type. An animal's one species over all its tracks. */
export const titleOf = (subject) =>
	subject.name ?? (subject.label === 'animal' && subject.species ? subject.species.name ?? 'animal' : subject.type) ?? subject.label;

/** Seconds in view, over all pieces. A piece without points counts nothing. */
export const seconds = (subject) =>
	subject.rows.reduce((sum, t) => sum + (t.points?.length ? t.points.at(-1).t - t.points[0].t : 0), 0) / 1000;

/** When the subject is first seen, in the analysis' milliseconds. Undefined without track points. */
export const startOf = (subject) => subject.rows.find((t) => t.points?.length)?.points[0].t;

/** Two seconds before a joined gap begins. Undefined when the piece has no points. */
export function gapStart(subject, join) {
	const end = subject.rows.find((r) => r.id === join.from)?.points?.at(-1)?.t;
	return end === undefined ? undefined : end - 2000;
}

export function speciesNote(subject) {
	const found = subject.label === 'animal' ? subject.species : null;
	if (!found) return '';
	if (found.name) return ` · species ${found.sure} confidence, by ${SPECIES_BY[found.source] ?? found.source}${found.detector && found.detector !== found.name ? ` (the detector said ${found.detector})` : ''}`;
	return ` · species not settled${found.detector ? `, the detector said ${found.detector}` : ''}${found.model?.answer === 'none' ? ', the chat model saw no animal' : ''}`;
}

export function faceNote(track) {
	if (track.label !== 'person' || track.face_frames === undefined) return '';
	if (!track.face_frames) return ' · too small for a face';
	if (!track.faces?.length) return ` · no usable face in ${track.face_frames} frames`;
	const result = track.name ? '' : ` · ${FACE_RESULTS[track.face_result] ?? track.face_result?.replaceAll('_', ' ') ?? ''}`;
	return ` · best ${track.faces.length} of ${track.face_usable} usable faces from ${track.face_frames} frames${result}`;
}

/** A face picture's scores, for a tooltip until the event view shows them as text. */
export const faceTitle = (face) =>
	face.score ? `Score ${face.score} · ${face.width} px wide · sharpness ${face.sharpness} · frontal ${face.frontal}${face.reason ? ` · ${face.reason.replaceAll('_', ' ')}` : ''}` : '';
