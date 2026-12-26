// The owner's corrections as the in-memory camera worker of cameras-harness.js
// keeps them: the same answers as the real worker gives (haven_camera
// corrections.py and verdict.py), on invented events only.
//
// A correction is written onto its subject, so every reader gets what the
// owner said, and what the analysis had found is kept under
// `subject.corrected.<what>.was`. The event's `corrections` list is the
// record. The level the owner said is in `feedback.should`: the stored
// verdict is never changed, the served one says `level` (the owner's),
// `owner: true` and `model` (the verdict's own level).

export const WHAT = ['should', 'identity', 'species'];
export const ANIMALS = ['cat', 'dog', 'bird', 'squirrel', 'raccoon', 'opossum', 'rabbit', 'deer', 'fox', 'coyote', 'skunk', 'rat', 'chicken', 'duck', 'bear', 'horse', 'sheep', 'cow', 'elephant', 'zebra', 'giraffe'];
const LEVELS = ['none', 'notable', 'concern'];
const NOT_AN_ANIMAL = 'none';

/** What the worker's /health says it accepts. */
export const accepted = () => ({corrections: [...WHAT], animals: [...ANIMALS]});

const keep = (row, keys) => Object.fromEntries(keys.filter(key => key in row).map(key => [key, structuredClone(row[key])]));

function identity(entry, row) {
	const {name} = entry;
	let was = {};
	if (entry.said === 'is') {
		if (row.name !== name) {
			was = keep(row, ['name', 'confidence', 'face_result', 'carried']);
			Object.assign(row, {name, face_result: 'recognised'});
			delete row.confidence;
			delete row.carried;
		}
	} else {
		if (row.name === name) {
			was = keep(row, ['name', 'confidence', 'face_result']);
			delete row.name;
			delete row.confidence;
			row.face_result = 'unknown_person';
		}
		if (row.carried?.name === name) {
			was.carried = row.carried;
			delete row.carried;
		}
	}
	return {said: entry.said, name, source: entry.source, at: entry.at, was};
}

function species(entry, row) {
	const machine = row.species ?? {};
	let was;
	if (entry.species === NOT_AN_ANIMAL) {
		was = keep(row, ['label', 'type', 'species']);
		row.label = 'object';
		delete row.type;
		delete row.species;
	} else {
		was = keep(row, ['species']);
		const found = keep(machine, ['votes', 'samples', 'detector', 'share', 'model']);
		Object.assign(found, {name: entry.species, sure: entry.species ? 'high' : 'low', source: 'owner'});
		if (entry.not && entry.not !== entry.species) found.not = entry.not;
		row.species = found;
	}
	return {species: entry.species, not: entry.not, at: entry.at, was};
}

const WRITE = {identity, species};

/** The corrections of in-memory events. `stamp(event)` gives the time a correction is made. */
export function corrections(stamp) {
	const machine = new Map(); // event id -> its subjects as the analysis left them

	// Every subject back to what the analysis found, then each correction onto its subject.
	function apply(event) {
		const report = event.analysis;
		if (!machine.has(event.id)) machine.set(event.id, structuredClone(report.subjects));
		report.subjects = structuredClone(machine.get(event.id));
		for (const entry of event.corrections ?? []) {
			const row = entry.unattached ? null : report.subjects.find(subject => subject.id === entry.subject);
			if (row) (row.corrected ??= {})[entry.what] = WRITE[entry.what](entry, row);
		}
		if (!event.corrections?.length) delete event.corrections;
		const labels = {};
		// As the worker counts: what the owner said is no animal is an `object`, beside the three kinds.
		for (const subject of report.subjects) if (!subject.static && !subject.ignored) labels[subject.label ?? 'object'] = (labels[subject.label ?? 'object'] ?? 0) + 1;
		if (event.clear_labels) event.clear_labels = labels;
	}

	const subjectOf = (event, id) => (machine.get(event.id) ?? event.analysis?.subjects ?? []).find(subject => subject.id === id);
	const entryOf = (event, what, subject) => (event.corrections ?? []).find(entry => entry.what === what && entry.subject === subject);

	function put(event, entry) {
		event.corrections = [...(event.corrections ?? []).filter(other => !(other.what === entry.what && other.subject === entry.subject)), entry];
		apply(event);
		return entry;
	}

	/** "Yes, NAME" (`{confirm: true}`) and "Not NAME" (`{name: null}` or `{confirm: false}`). */
	function sayIdentity(event, id, body) {
		const row = subjectOf(event, id);
		if (!row) return [404, 'No such subject in this event'];
		if (row.label !== 'person') return [422, 'Only a person has an identity to correct'];
		const keys = Object.keys(body ?? {});
		const confirm = keys.length === 1 && body.confirm === true;
		const reject = keys.length === 1 && (body.confirm === false || (keys[0] === 'name' && body.name === null));
		if (!confirm && !reject) return [422, 'Send {"confirm": true} for "yes, this is them", or {"name": null} for "not this person"'];
		const name = row.name ?? row.carried?.name;
		if (!name) return [422, 'This person has no name to confirm or reject'];
		return [200, put(event, {what: 'identity', subject: id, said: confirm ? 'is' : 'not', name, source: row.name ? 'recognised' : 'carried', at: stamp(event)})];
	}

	/** "Not a cat" (`{wrong: true}`), with what it was (`species`: an animal, or "none"). */
	function saySpecies(event, id, body) {
		const row = subjectOf(event, id);
		if (!row) return [404, 'No such subject in this event'];
		if (!body || Object.keys(body).some(key => !['wrong', 'species'].includes(key))) return [422, 'Send {"wrong": true} and, when known, "species"'];
		const pick = body.species ?? null;
		if (pick !== null && ![...ANIMALS, NOT_AN_ANIMAL].includes(pick)) return [422, 'species must be one of the listed animals, or "none" for not an animal'];
		if (pick === null && body.wrong !== true) return [422, 'Say that the species is wrong, what it was, or both'];
		if (row.label !== 'animal') return [422, 'Only an animal has a species to correct'];
		const called = row.species?.name ?? row.species?.detector ?? null;
		if (pick === null && !called) return [422, 'No species is shown for this animal. Say what it is'];
		if (pick !== null && pick === row.species?.name) return [422, `The report already says ${pick}`];
		return [200, put(event, {what: 'species', subject: id, not: called !== pick ? called : null, species: pick, at: stamp(event)})];
	}

	/**
	 * One request to `events/<id>/subjects/<subject>/<what>`, answered as the
	 * worker does: `[status, body]`.
	 */
	function answer(event, method, subject, what, body) {
		if (!event.analysis) return [409, {detail: 'This event has not been analysed yet'}];
		let entry;
		if (method === 'DELETE') {
			entry = entryOf(event, what, subject);
			if (!entry) return [404, {detail: 'There is no such correction on this event'}];
			event.corrections = event.corrections.filter(other => other !== entry);
			apply(event);
			entry = null;
		} else {
			if (method !== (what === 'identity' ? 'POST' : 'PUT')) return [405, {detail: 'Method not allowed'}];
			const [status, found] = (what === 'identity' ? sayIdentity : saySpecies)(event, subject, body);
			if (status !== 200) return [status, {detail: found}];
			entry = found;
		}
		const should = shouldOf(event);
		return [200, {event: event.id, subject, correction: entry, corrected: brief(event), should, judging: !should}];
	}

	return {answer, apply};
}

/** The level the owner said the verdict should have been, or null. */
export const shouldOf = (event) => (LEVELS.includes(event.feedback?.should) ? event.feedback.should : null);

/** Why a "was this right?" body is refused, or '' when it is fine. */
export function feedbackProblem(body) {
	if (![true, false, null].includes(body?.right)) return 'right must be true, false or null';
	if (body.should != null && !LEVELS.includes(body.should)) return 'should must be none, notable or concern';
	if (body.should != null && body.right !== false) return 'should goes with "right": false';
	return '';
}

/** An event's verdict as it is served: the owner's level first where they said one. */
export function verdictShown(event) {
	const said = shouldOf(event);
	if (!said) return event.verdict;
	const found = event.verdict ? {...event.verdict} : {reason: null, by: null};
	return {...found, model: found.level ?? null, level: said, owner: true};
}

/** What a list row says about an event's corrections, or undefined without any. */
export function brief(event) {
	const what = [...(shouldOf(event) ? ['should'] : []), ...new Set((event.corrections ?? []).map(entry => entry.what))];
	if (!what.length) return undefined;
	const unattached = (event.corrections ?? []).filter(entry => entry.unattached).length;
	return {what: WHAT.filter(key => what.includes(key)), ...(unattached ? {unattached} : {})};
}

/** A list row as the worker gives it: the owner's level, and `corrected`. */
export function rowShown(row, event) {
	const said = shouldOf(event);
	const corrected = brief(event);
	if (!said && !corrected) return row;
	const {corrections: _, ...rest} = row;
	const verdict = said ? {...(row.verdict ?? {}), model: row.verdict?.level ?? null, level: said, owner: true} : row.verdict;
	const feedback = row.feedback && Object.fromEntries(Object.entries(row.feedback).filter(([key]) => key !== 'about'));
	return {...rest, ...(verdict ? {verdict} : {}), ...(feedback ? {feedback} : {}), corrected};
}
