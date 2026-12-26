// The subjects of an analysed event. No framework, so tests can use it.
import { FACE_RESULTS, SPECIES_BY, joinWord } from './format.js';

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

// --- The event view -----------------------------------------------------------
// What matters first, and a subject in the owner's words. Scores, frame
// counts and other internals are kept for the card's "Details".

const KIND_ORDER = { person: 0, animal: 1, vehicle: 2 };
const idClock = (id) => `${id.slice(9, 11)}:${id.slice(11, 13)}`;
const capital = (text) => (text ? text[0].toUpperCase() + text.slice(1) : '');
const clipClock = (ms) => {
	const whole = Math.max(0, Math.floor(ms / 1000));
	return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
};

/** The subject the verdict rests on: the one the pictures showed, or the one the facts name. '' when none. */
export function decidingId(event, subjects) {
	const verdict = event?.verdict;
	const named = [verdict?.picture?.subject, verdict?.facts?.subject, event?.thumbs?.subject];
	return named.find((id) => id && subjects.some((s) => s.id === id)) ?? '';
}

/** A vehicle that only passed on the street and touched nothing. */
export const passedOnly = (subject) =>
	subject.label === 'vehicle' && !!subject.zones?.tags?.length && subject.zones.tags.every((tag) => tag === 'on_street');

/**
 * An event's subjects in the order that puts what matters first: the one
 * that decided the verdict, then people, animals and vehicles, each by when
 * it was first seen. Vehicles that only passed on the street come after as
 * `also`; still objects and those in an ignore area are kept apart.
 */
export function arrange(all, deciding = '') {
	const rank = (s) => (s.id === deciding ? -1 : KIND_ORDER[s.label] ?? 3);
	const order = (a, b) => rank(a) - rank(b) || (startOf(a) ?? 0) - (startOf(b) ?? 0);
	const moving = all.filter((s) => !s.static && !s.ignored);
	return {
		main: moving.filter((s) => s.id === deciding || !passedOnly(s)).sort(order),
		also: moving.filter((s) => s.id !== deciding && passedOnly(s)).sort(order),
		still: all.filter((s) => s.static && !s.ignored),
		ignored: all.filter((s) => s.ignored)
	};
}

/**
 * How a person is known, for the identity chip: recognised (a face matched
 * in this event), carried (the name came over a link from another event),
 * unknown (a usable face that has no name), noface, or unchecked (the face
 * service was away). '' for anything that is not a person. The same reading
 * as the worker's own (context.py who_of): a person the worker never cut a
 * face view from, because they were too small in the picture, has no
 * `face_frames` at all, and that is "no usable face", not "not checked".
 */
export function identityOf(subject) {
	if (subject.label !== 'person') return '';
	if (subject.name) return 'recognised';
	if (subject.carried?.name) return 'carried';
	if (subject.face_result === 'service_unavailable') return 'unchecked';
	return subject.faces?.length ? 'unknown' : 'noface';
}

/** What the owner said about a subject: its `identity` or `species` correction, or undefined. */
export const correctionOf = (subject, what) => subject.corrected?.[what];

/** Whether the owner's "yes, them" is what names this person: no face matched here. */
export const namedByOwner = (subject) => {
	const said = correctionOf(subject, 'identity');
	return said?.said === 'is' && Object.keys(said.was ?? {}).length > 0;
};

/** The owner's word on a subject as a sentence: "You said this is not Resident A." '' without one. */
export function saidWords(subject, what) {
	const said = correctionOf(subject, what);
	if (!said) return '';
	if (what === 'identity') return `You said this is ${said.said === 'is' ? '' : 'not '}${said.name}.`;
	if (said.species === 'none') return 'You said this is not an animal.';
	const wrong = said.not ? `not ${article(said.not)} ${said.not}` : '';
	if (!said.species) return wrong ? `You said this is ${wrong}.` : 'You said the species is wrong.';
	return `You said this is ${article(said.species)} ${said.species}${wrong ? `, ${wrong}` : ''}.`;
}

/** What the analysis had found before the owner's word, as a sentence. '' when there is nothing to say. */
export function wasWords(subject, what) {
	const said = correctionOf(subject, what);
	if (!said) return '';
	const was = said.was ?? {};
	if (what === 'species') {
		const name = was.species?.name ?? was.species?.detector ?? was.type;
		return name && name !== 'animal' ? `The analysis said ${name}.` : 'The analysis had not settled the species.';
	}
	if (was.name) return `The analysis recognised ${was.name} by face.`;
	if (was.carried?.name) return `The analysis carried the name ${was.carried.name} over from the event at ${idClock(was.carried.event)}.`;
	return said.said === 'is' ? 'The analysis recognised them by face too.' : '';
}

/** What "Not a cat" would be about: the species the card shows, or the detector's guess. '' when there is none. */
export const speciesShown = (subject) =>
	(subject.label === 'animal' && !correctionOf(subject, 'species') && (subject.species?.name ?? subject.species?.detector)) || '';

/** A subject's heading: "Resident A", "Probably Resident A", "Unknown person", "Person", "Dog", "Car". */
export function headingOf(subject) {
	if (correctionOf(subject, 'species')?.species === 'none') return 'Not an animal';
	const who = identityOf(subject);
	if (who === 'recognised') return subject.name;
	if (who === 'carried') return `Probably ${subject.carried.name}`;
	if (who === 'unknown') return 'Unknown person';
	if (subject.label === 'person') return 'Person';
	return capital(titleOf(subject)) || 'Subject';
}

/** How the identity is known, as a sentence or two. */
export function whoWords(subject) {
	switch (identityOf(subject)) {
		case 'recognised': return namedByOwner(subject) ? 'Named by you. No face matched in this event.' : 'Recognised by face in this event.';
		case 'carried': {
			const { name, event, hops, unknown_between: between } = subject.carried;
			return `Probably ${name}, carried over from ${idClock(event)}. Not recognised here: the name comes from the event at ${idClock(event)}, where this person was recognised${hops > 1 ? `, ${hops} linked events away` : ''}, and was carried on into this one.${between ? ' A person whose face matched nobody was seen in between.' : ''}`;
		}
		case 'unknown': {
			const why = subject.face_result && subject.face_result !== 'unknown_person' ? FACE_RESULTS[subject.face_result] ?? subject.face_result.replaceAll('_', ' ') : '';
			return why ? `A usable face, but no name was given: ${why}.` : 'A usable face that matches nobody enrolled.';
		}
		case 'noface': return subject.face_frames ? 'No face good enough to compare.' : 'Too small or too far away for a face.';
		case 'unchecked': return 'Faces were not checked: the face service was unavailable.';
		default: return '';
	}
}

/** "Best 2 of 22 usable views." beside the saved face pictures. */
export const facesWords = (subject) =>
	subject.faces?.length && subject.face_usable ? `Best ${subject.faces.length} of ${subject.face_usable} usable ${subject.face_usable === 1 ? 'view' : 'views'}.` : '';

const SURE = { high: 'Almost certainly', medium: 'Probably', low: 'Possibly' };
const article = (word) => (/^[aeiou]/i.test(word) ? 'an' : 'a');

/** An animal's species with its confidence in words, and who decided it. '' for anything else. */
export function kindWords(subject) {
	const found = subject.label === 'animal' ? subject.species : null;
	if (!found) return '';
	// The owner's word stands: it is said on the card with what the analysis had found.
	if (correctionOf(subject, 'species')) return found.name ? `${capital(article(found.name))} ${found.name}, named by you.` : 'The species is not settled.';
	const detector = found.detector && found.detector !== found.name ? ` The detector said ${found.detector}.` : '';
	if (!found.name) return `The species is not settled.${detector}${found.model?.answer === 'none' ? ' The chat model saw no animal.' : ''}`;
	return `${SURE[found.sure] ?? 'Probably'} ${article(found.name)} ${found.name}, decided by ${SPECIES_BY[found.source] ?? found.source}.${detector}`;
}

/**
 * Where a subject was and for how long: the worker's own sentence, or why
 * there is none.
 * @param {{ hasZones: boolean, tagged: boolean, camera: string }} about
 */
export function whereWords(subject, { hasZones, tagged, camera }) {
	const summary = subject.zones?.summary;
	if (summary) return `${capital(summary)}.`;
	if (!hasZones) return `Not known. ${camera} has no zones drawn yet.`;
	return tagged ? 'Not in any drawn zone.' : 'Not known. This event has not been tagged with the zones yet.';
}

/** The parts a subject was seen in, in time order: `[from, to]` in the analysis' milliseconds. */
export const partsOf = (subject) =>
	subject.rows.filter((row) => row.points?.length).map((row) => [row.points[0].t, row.points.at(-1).t]);

/** "Seen in 3 parts, joined into one person. Weakest link: fair." '' for a subject in one piece. */
export function partsWords(subject) {
	const parts = partsOf(subject).length;
	if (parts < 2 || !subject.joins?.length) return '';
	const weakest = Math.min(...subject.joins.map((join) => join.strength));
	return `Seen in ${parts} parts, joined into one ${subject.label}. Weakest link: ${joinWord(weakest)}.`;
}

/** When a joined gap begins, in the analysis' milliseconds. Undefined when the piece has no points. */
export const gapAt = (subject, join) => subject.rows.find((row) => row.id === join.from)?.points?.at(-1)?.t;

/**
 * The events this one is linked to on its camera: `before` and `after`,
 * each `{ event, gap_ms, why, strength }` or null. Every linked subject of
 * an event points at the same neighbour, so the first one found is used.
 */
export function linksOf(subjects) {
	const pick = (key) => subjects.find((s) => s[key]?.event)?.[key] ?? null;
	return { before: pick('continues_from'), after: pick('continues_in') };
}

/**
 * What stands behind a subject card, for its "Details": scores, frame
 * counts, join strengths and the tracks. Rows of `[label, text]`.
 */
export function detailRows(subject, offset = 0) {
	const rows = [];
	const at = (t) => clipClock(t - offset);
	if (subject.confidence) rows.push(['Face match', `${subject.confidence} of 1`]);
	if (subject.label === 'person' && subject.face_frames !== undefined) {
		rows.push(['Faces', subject.face_frames
			? `${subject.faces?.length ?? 0} saved of ${subject.face_usable ?? 0} usable views, from ${subject.face_frames} frames with a face`
			: 'no frame with a face large enough']);
		if (subject.face_result) rows.push(['Face result', FACE_RESULTS[subject.face_result] ?? subject.face_result.replaceAll('_', ' ')]);
		if (subject.nearest_confidence) rows.push(['Nearest enrolled person', `${subject.nearest_confidence} of 1`]);
	}
	(subject.faces ?? []).forEach((face, i) => { if (face.score) rows.push([`Picture ${i + 1}`, faceTitle(face).replace(/^Score/, 'score')]); });
	if (subject.carried) rows.push(['Name carried', `over ${subject.carried.hops ?? 1} ${subject.carried.hops > 1 ? 'links' : 'link'}, strength ${subject.carried.strength}`]);
	const species = subject.label === 'animal' ? subject.species : null;
	if (species) {
		const votes = Object.entries(species.votes ?? {}).map(([name, share]) => `${name} ${share}`).join(', ');
		rows.push(['Species votes', `${votes || 'none'}${species.samples ? `, from ${species.samples} samples` : ''}${species.detector ? `; the detector said ${species.detector}` : ''}`]);
		if (species.model) rows.push(['Chat model', species.model.error ? `no answer: ${species.model.error}` : `answered ${species.model.answer}`]);
	}
	for (const join of subject.joins ?? []) {
		const t = gapAt(subject, join);
		rows.push([`Join${t === undefined ? '' : ` at ${at(t)}`}`, `${joinWord(join.strength)} (${join.strength}), not seen for ${(join.gap_ms / 1000).toFixed(1)} s${join.kind ? `, ${join.kind}` : ''}`]);
	}
	for (const [key, label] of [['continues_from', 'Link to the event before'], ['continues_in', 'Link to the event after']]) {
		if (subject[key]) rows.push([label, `strength ${subject[key].strength}${subject[key].why ? `. ${subject[key].why}` : ''}`]);
	}
	rows.push(['In view', `${seconds(subject).toFixed(1)} s${subject.static ? ', never moved' : ''}${subject.ignored ? ', inside an ignore area' : ''}`]);
	rows.push(['Tracks', subject.rows.map((row) => `${row.id} (${row.points?.length ?? 0} points)`).join(', ') || 'none']);
	return rows;
}
