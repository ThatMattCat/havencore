// The event view without a browser: the panoramic player's arithmetic
// (viewport, follow, the corner picture, zoom, time, lanes) and the words
// the view writes about an event and its subjects. Invented data only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
	aim, boxNear, boxOf, clampPan, clock, cornerFor, ease, frame, lanesOf, momentOf, nextSpeed, pans, panTo, ratioOf, recentre, secondsOf,
	shapeWords, snapZoom, tallness, toPicture, toScreen, windowOf, zoomAbout, zoomWords
} from '../src/lib/cameras/player.js';
import {
	arrange, decidingId, detailRows, facesWords, gapAt, headingOf, identityOf, kindWords, linksOf, partsWords, subjectsOf,
	whereWords, whoWords
} from '../src/lib/cameras/subjects.js';
import { dayTime, decidedWords, headlineOf, homeClock, idClock, lasts, laterWords, openedBy, stepClocks, whyRows } from '../src/lib/cameras/words.js';
import { events, ids } from './fixtures-event-view.js';

const detail = id => events.find(event => event.id === id);
const subjects = id => subjectsOf(detail(id).analysis);
const near = (a, b, by = 1e-6) => assert.ok(Math.abs(a - b) <= by, `${a} is not ${b}`);
const WIDE = 32 / 9, TALL = 8 / 3;

test('the picture\'s shape comes from the event, 32:9 or 8:3', () => {
	near(ratioOf(detail(ids.ARRIVAL)), WIDE);
	near(ratioOf(detail(ids.TALL)), TALL);
	near(ratioOf({analysis: {size: [3840, 1440]}}), TALL);
	near(ratioOf({}), WIDE);
	assert.equal(shapeWords(WIDE), '32:9');
	assert.equal(shapeWords(TALL), '8:3');
	assert.equal(shapeWords(16 / 9), '1.78:1');
});

test('the viewport is as tall as the pane allows, within limits', () => {
	assert.equal(tallness({width: 650, room: 250}), 250);
	assert.equal(tallness({width: 650, room: 90}), 210);
	assert.equal(tallness({width: 944, room: 900}), 600);
	// A phone: a share of the width, whatever the pane has left.
	near(tallness({width: 358, room: 900, narrow: true}), 358 * 0.62);
	assert.equal(tallness({width: 300, room: 900, narrow: true}), 200);
	// Full screen: all that the controls leave.
	assert.equal(tallness({width: 844, room: 310, full: true}), 310);
});

test('Whole shows the entire picture and Fill fills the height, for both shapes', () => {
	for (const ratio of [WIDE, TALL]) {
		const whole = frame({vw: 650, tall: 250, ratio, mode: 'whole'});
		near(whole.sw, 650);
		near(whole.sh, 650 / ratio);
		near(whole.vh, 650 / ratio);
		assert.equal(pans(whole), false);
		const fill = frame({vw: 650, tall: 250, ratio, mode: 'fill'});
		assert.equal(fill.vh, 250);
		assert.equal(fill.sh, 250);
		near(fill.sw, 250 * ratio);
		assert.ok(pans(fill), 'a window onto the picture');
	}
	// A phone held upright: 32:9 through a 358 by 222 window is 789 wide.
	const phone = frame({vw: 358, tall: 222, ratio: WIDE, mode: 'fill'});
	near(phone.sw, 222 * WIDE);
	assert.ok(pans(phone));
	// A viewport taller than the picture never leaves a gap: the picture is as wide as the viewport at least.
	const slim = frame({vw: 900, tall: 210, ratio: WIDE, mode: 'fill'});
	near(slim.sw, 900);
	near(slim.sh, 900 / WIDE);
	assert.equal(slim.vh, 210);
	// Zoom enlarges the picture and never the viewport.
	const zoomed = frame({vw: 650, tall: 250, ratio: WIDE, mode: 'whole', zoom: 2});
	near(zoomed.sw, 1300);
	near(zoomed.vh, 650 / WIDE);
	// Full screen keeps the whole height and centres a smaller picture in it.
	const full = frame({vw: 844, tall: 310, ratio: WIDE, mode: 'whole', full: true});
	assert.equal(full.vh, 310);
	near(clampPan(full, 0, 0).py, (310 - 844 / WIDE) / 2);
	assert.deepEqual(frame({vw: 0, tall: 250, ratio: WIDE}), {vw: 0, vh: 0, sw: 0, sh: 0});
});

test('the picture never leaves a gap at an edge of the viewport', () => {
	const view = frame({vw: 650, tall: 250, ratio: WIDE, mode: 'fill'});
	assert.deepEqual(clampPan(view, 40, 0), {px: 0, py: 0});
	near(clampPan(view, -5000, 0).px, 650 - view.sw);
	near(clampPan(view, -100, -30).px, -100);
	assert.equal(clampPan(view, -100, -30).py, 0);
	// Smaller than the viewport: centred.
	const small = {vw: 800, vh: 400, sw: 600, sh: 200};
	assert.deepEqual(clampPan(small, -70, 90), {px: 100, py: 100});
});

test('Follow puts the subject in the middle, and stops at the picture\'s edges', () => {
	for (const ratio of [WIDE, TALL]) {
		const view = frame({vw: 400, tall: 250, ratio, mode: 'fill', zoom: 2});
		const pan = aim(view, [0.48, 0.4, 0.52, 0.6]);
		const [x, y] = toScreen(view, pan, 0.5, 0.5);
		near(x, 200);
		near(y, 125);
		// A subject at the left edge: the picture stops, the subject is left of the middle.
		assert.equal(aim(view, [0, 0.4, 0.04, 0.6]).px, 0);
		near(aim(view, [0.96, 0.9, 1, 1]).px, 400 - view.sw);
		near(aim(view, [0.96, 0.9, 1, 1]).py, 250 - view.sh);
	}
});

test('following eases towards the subject and lands on it', () => {
	const view = frame({vw: 400, tall: 250, ratio: WIDE, mode: 'fill'});
	const to = aim(view, [0.7, 0.4, 0.74, 0.8]);
	let pan = {px: 0, py: 0};
	const first = ease(view, pan, to);
	assert.ok(first.px < 0 && first.px > to.px, 'one step is part of the way');
	for (let i = 0; i < 80; i++) pan = ease(view, pan, to);
	assert.deepEqual(pan, to);
	// Reduced motion: no easing at all.
	assert.deepEqual(ease(view, {px: 0, py: 0}, to, 1), to);
});

test('zoom keeps the point under the pointer where it is, within limits', () => {
	const before = frame({vw: 650, tall: 250, ratio: WIDE, mode: 'fill'});
	const after = frame({vw: 650, tall: 250, ratio: WIDE, mode: 'fill', zoom: 2});
	const pan = {px: -120, py: 0};
	const [fx, fy] = toPicture(before, pan, 300, 100);
	const next = zoomAbout(before, pan, after, 300, 100);
	const [x, y] = toScreen(after, next, fx, fy);
	near(x, 300);
	near(y, 100);
	// Back out again: the picture is clamped, not left with a gap.
	const back = zoomAbout(after, next, before, 300, 100);
	assert.ok(back.px <= 0 && back.px >= 650 - before.sw);
	assert.equal(back.py, 0);
	assert.equal(snapZoom(0.4), 1);
	assert.equal(snapZoom(9), 4);
	assert.equal(snapZoom(1.6), 1.5);
	assert.equal(snapZoom(2.13), 2.25);
	assert.equal(zoomWords(1), '1×');
	assert.equal(zoomWords(2.5), '2.5×');
});

test('a resize or a turned phone keeps what was in the middle in the middle', () => {
	for (const ratio of [WIDE, TALL]) {
		const upright = frame({vw: 358, tall: 222, ratio, mode: 'fill', zoom: 2});
		const pan = panTo(upright, 0.4, 0.6);
		const [fx, fy] = toPicture(upright, pan, 358 / 2, 222 / 2);
		const side = frame({vw: 812, tall: 280, ratio, mode: 'fill', zoom: 2, full: true});
		const [x, y] = toScreen(side, recentre(upright, pan, side), fx, fy);
		near(x, 406);
		near(y, 140);
		// At an end of the picture it is clamped, not left with a gap.
		const end = recentre(upright, panTo(upright, 1, 1), frame({vw: 900, tall: 300, ratio, mode: 'fill'}));
		near(end.px, 900 - Math.max(300, 900 / ratio) * ratio);
	}
	assert.deepEqual(recentre({vw: 0, vh: 0, sw: 0, sh: 0}, {px: 0, py: 0}, frame({vw: 650, tall: 250, ratio: WIDE})), {px: 0, py: 0});
});

test('the corner picture shows the visible window, and a press in it moves there', () => {
	for (const ratio of [WIDE, TALL]) {
		const view = frame({vw: 400, tall: 250, ratio, mode: 'fill', zoom: 2});
		const pan = panTo(view, 0.5, 0.5);
		const win = windowOf(view, pan);
		near(win.width, 400 / view.sw);
		near(win.height, 250 / view.sh);
		near(win.left + win.width / 2, 0.5);
		near(win.top + win.height / 2, 0.5);
		// A press in a corner goes as far as the picture allows.
		const corner = windowOf(view, panTo(view, 1, 1));
		near(corner.left + corner.width, 1);
		near(corner.top + corner.height, 1);
		assert.equal(windowOf(view, panTo(view, 0, 0)).left, 0);
	}
	// The whole picture in view: the window is all of it.
	const whole = frame({vw: 650, tall: 250, ratio: WIDE, mode: 'whole'});
	assert.deepEqual(windowOf(whole, clampPan(whole, 0, 0)), {left: 0, top: 0, width: 1, height: 1});
});

test('a point of the picture and a point of the screen map both ways, for both shapes', () => {
	for (const ratio of [WIDE, TALL]) {
		for (const [mode, zoom] of [['whole', 1], ['fill', 1], ['fill', 3], ['whole', 2.5]]) {
			const view = frame({vw: 720, tall: 300, ratio, mode, zoom});
			const pan = aim(view, [0.6, 0.3, 0.7, 0.7]);
			for (const [x, y] of [[0, 0], [0.65, 0.5], [1, 1], [0.123, 0.987]]) {
				const [sx, sy] = toScreen(view, pan, x, y);
				const [bx, by] = toPicture(view, pan, sx, sy);
				near(bx, x);
				near(by, y);
			}
			// The picture's corners are its scaled size apart.
			const [left, top] = toScreen(view, pan, 0, 0), [right, bottom] = toScreen(view, pan, 1, 1);
			near(right - left, view.sw);
			near(bottom - top, view.sh);
			near((right - left) / (bottom - top), ratio);
		}
	}
});

test('the clip\'s seconds and the analysis\' milliseconds map both ways', () => {
	assert.equal(momentOf(1.5), 1500);
	assert.equal(momentOf(1.5, 4000), 5500);
	assert.equal(secondsOf(5500, 4000), 1.5);
	assert.equal(secondsOf(1000, 4000), 0, 'never before the clip starts');
	assert.equal(clock(0), '0:00');
	assert.equal(clock(34.9), '0:34');
	assert.equal(clock(725), '12:05');
	assert.equal(clock(NaN), '0:00');
	assert.equal(nextSpeed(1), 2);
	assert.equal(nextSpeed(0.5), 1);
	assert.equal(nextSpeed(3), 1);
});

test('a subject\'s box is found between samples, and Follow has an aim while it is out of sight', () => {
	const [person] = subjects(ids.ARRIVAL).filter(s => s.id === 's3');
	assert.deepEqual(boxOf(person, 1000), [0.7, 0.4, 0.74, 0.8]);
	assert.deepEqual(boxOf(person, 1700), [0.6, 0.4, 0.64, 0.8], 'held for a moment after the last sample');
	assert.equal(boxOf(person, 1950), null, 'between two joined parts');
	// In the gap the last place it was seen; before it appears, the first.
	assert.deepEqual(boxNear(person, 1950), [0.6, 0.4, 0.64, 0.8]);
	assert.deepEqual(boxNear(person, 0), [0.7, 0.4, 0.74, 0.8]);
	assert.deepEqual(boxNear(person, 9000), [0.1, 0.55, 0.15, 0.97]);
	assert.equal(boxNear({rows: []}, 0), null);
});

test('lanes show where each subject is in view, with the joined gaps dotted', () => {
	const lanes = lanesOf(subjects(ids.ARRIVAL), {length: 4});
	assert.deepEqual(lanes.map(lane => [lane.id, lane.kind, lane.title]), [['s1', 'vehicle', 'Car'], ['s2', 'vehicle', 'Car'], ['s3', 'person', 'Resident A']]);
	const person = lanes[2];
	assert.equal(person.start, 1000);
	assert.deepEqual(person.bars, [{from: 0.25, to: 0.375}, {from: 0.5, to: 0.625}, {from: 0.75, to: 1}]);
	assert.deepEqual(person.gaps, [{from: 0.375, to: 0.5}, {from: 0.625, to: 0.75}]);
	// A clip that starts later than the analysis shifts every bar; nothing leaves the lane.
	const shifted = lanesOf(subjects(ids.ARRIVAL), {offset: 1000, length: 3})[2];
	near(shifted.bars[0].from, 0);
	near(shifted.bars[2].to, 1);
	const long = lanesOf(subjects(ids.ARRIVAL), {length: 400})[0];
	assert.ok(long.bars[0].to - long.bars[0].from >= 0.004, 'a short stay can still be seen');
	assert.deepEqual(lanesOf([{id: 'x', label: 'person', rows: [{id: 't', points: []}]}], {length: 4}), []);
});

test('subjects are ordered by what matters: the one that decided, people, animals, vehicles', () => {
	const arrival = subjects(ids.ARRIVAL);
	assert.equal(decidingId(detail(ids.ARRIVAL), arrival), '');
	const {main, also, still, ignored} = arrange(arrival);
	assert.deepEqual(main.map(s => s.id), ['s3', 's2']);
	assert.deepEqual(also.map(s => s.id), ['s1'], 'a car that only passed on the street');
	assert.deepEqual([still, ignored], [[], []]);

	const night = subjects(ids.NIGHT);
	assert.equal(decidingId(detail(ids.NIGHT), night), 's1');
	assert.deepEqual(arrange(night, 's1').still.map(s => s.id), ['s2']);

	const tall = subjects(ids.TALL);
	const sorted = arrange(tall, decidingId(detail(ids.TALL), tall));
	assert.deepEqual(sorted.main.map(s => s.id), ['s1', 's2']);
	assert.deepEqual(sorted.still.map(s => s.id), ['s3']);
	assert.deepEqual(sorted.ignored.map(s => s.id), ['s4']);
	// The deciding subject comes first even when it is a vehicle on the street.
	const street = subjects(ids.STREET);
	assert.deepEqual(arrange(street, 's2').main.map(s => s.id), ['s2']);
	assert.deepEqual(arrange(street, 's2').also.map(s => s.id), ['s1']);
	// An animal comes before a vehicle and after a person.
	const mixed = [{id: 'v', label: 'vehicle', rows: []}, {id: 'a', label: 'animal', rows: []}, {id: 'p', label: 'person', rows: []}];
	assert.deepEqual(arrange(mixed).main.map(s => s.id), ['p', 'a', 'v']);
});

test('who a person is, and how that is known, in words', () => {
	const who = (id, subject) => subjects(id).find(s => s.id === subject);
	const resident = who(ids.ARRIVAL, 's3');
	assert.equal(identityOf(resident), 'recognised');
	assert.equal(headingOf(resident), 'Resident A');
	assert.equal(whoWords(resident), 'Recognised by face in this event.');
	assert.equal(facesWords(resident), 'Best 2 of 22 usable views.');

	const carried = who(ids.YARD_NEXT, 's1');
	assert.equal(identityOf(carried), 'carried');
	assert.equal(headingOf(carried), 'Probably Resident A');
	assert.match(whoWords(carried), /^Probably Resident A, carried over from 17:42\. Not recognised here: the name comes from the event at 17:42, where this person was recognised, and was carried on into this one\.$/);
	assert.match(whoWords(who(ids.YARD_LAST, 's1')), /recognised, 2 linked events away,/);

	const unknown = who(ids.NIGHT, 's1');
	assert.equal(identityOf(unknown), 'unknown');
	assert.equal(headingOf(unknown), 'Unknown person');
	assert.equal(whoWords(unknown), 'A usable face that matches nobody enrolled.');

	assert.equal(identityOf(who(ids.CONCERN, 's1')), 'noface');
	assert.equal(whoWords(who(ids.CONCERN, 's1')), 'No face good enough to compare.');
	assert.equal(whoWords(who(ids.TALL, 's1')), 'Too small or too far away for a face.');
	assert.equal(headingOf(who(ids.TALL, 's1')), 'Person');
	assert.equal(identityOf({label: 'person', face_result: 'service_unavailable', face_frames: 3}), 'unchecked');
	// The worker leaves the face counts off a person it never cut a face view from (too small in the picture).
	assert.equal(identityOf({label: 'person'}), 'noface');
	assert.equal(whoWords({label: 'person'}), 'Too small or too far away for a face.');
	assert.equal(whoWords({label: 'person', face_result: 'service_unavailable', face_frames: 3}), 'Faces were not checked: the face service was unavailable.');
	assert.equal(identityOf(who(ids.YARD_NEXT, 's2')), '', 'only people have an identity');
});

test('species, place and parts in words, with the numbers kept for Details', () => {
	const dog = subjects(ids.YARD_NEXT).find(s => s.id === 's2');
	assert.equal(headingOf(dog), 'Dog');
	assert.equal(kindWords(dog), 'Almost certainly a dog, decided by the detector and the chat model. The detector said bear.');
	assert.equal(partsWords(dog), 'Seen in 2 parts, joined into one animal. Weakest link: weak.');
	const cat = subjects(ids.TALL).find(s => s.id === 's2');
	assert.equal(kindWords(cat), 'Possibly a cat, decided by the chat model from one picture. The detector said dog.');
	assert.equal(kindWords(subjects(ids.WRONG)[0]), 'The species is not settled. The detector said cat. The chat model saw no animal.');
	assert.equal(kindWords(subjects(ids.ARRIVAL)[0]), '', 'only animals have a species');

	const resident = subjects(ids.ARRIVAL).find(s => s.id === 's3');
	assert.equal(partsWords(resident), 'Seen in 3 parts, joined into one person. Weakest link: fair.');
	assert.deepEqual(resident.joins.map(join => gapAt(resident, join)), [1500, 2500]);
	assert.equal(partsWords(subjects(ids.NIGHT)[0]), '');
	assert.equal(whereWords(resident, {hasZones: true, tagged: true, camera: 'Front porch'}), 'On the driveway until 0:02, at the door (Porch) from 0:03.');
	const yard = subjects(ids.YARD_NEXT)[0];
	assert.equal(whereWords(yard, {hasZones: false, tagged: false, camera: 'Back yard'}), 'Not known. Back yard has no zones drawn yet.');
	assert.equal(whereWords(yard, {hasZones: true, tagged: true, camera: 'Back yard'}), 'Not in any drawn zone.');
	assert.equal(whereWords(yard, {hasZones: true, tagged: false, camera: 'Back yard'}), 'Not known. This event has not been tagged with the zones yet.');

	const rows = Object.fromEntries(detailRows(resident));
	assert.equal(rows['Face match'], '0.991 of 1');
	assert.match(rows.Faces, /^2 saved of 22 usable views, from 80 frames with a face$/);
	assert.ok(detailRows(dog).some(([, text]) => /0\.58/.test(text)), 'join strengths are in Details');
	// Nothing in the sentences is a score.
	for (const text of [whoWords(resident), kindWords(dog), partsWords(dog), partsWords(resident)]) assert.doesNotMatch(text, /\d\.\d/);
});

test('a visit is read from the links to the events before and after', () => {
	assert.deepEqual(linksOf(subjects(ids.ARRIVAL)), {before: null, after: null});
	const first = linksOf(subjects(ids.YARD_FIRST));
	assert.equal(first.before, null);
	assert.equal(first.after.event, ids.YARD_NEXT);
	const middle = linksOf(subjects(ids.YARD_NEXT));
	assert.deepEqual([middle.before.event, middle.after.event, middle.after.gap_ms], [ids.YARD_FIRST, ids.YARD_LAST, 54000]);
});

test('when, how long and what opened an event, on the home\'s clock', () => {
	const night = detail(ids.NIGHT);
	assert.equal(homeClock(night.verdict.at, night), '03:25');
	assert.equal(homeClock(night.started_at, night, true), '03:21:10');
	assert.equal(homeClock('never', night), '');
	assert.equal(idClock(ids.YARD_FIRST), '17:42');
	// Two steps of a visit that began in the same minute are told apart by their seconds.
	assert.deepEqual(stepClocks(['20261224-154759-yard', '20261224-155005-yard', '20261224-155049-yard']), ['15:47', '15:50:05', '15:50:49']);
	assert.deepEqual(stepClocks([ids.YARD_FIRST, ids.YARD_NEXT]), ['17:42', '17:44']);
	const noon = Date.parse('2027-01-12T20:00:00Z'); // noon at home on the 12th
	assert.equal(dayTime(night, noon), 'Today 03:21:10');
	assert.equal(dayTime(detail(ids.ARRIVAL), noon), 'Yesterday 16:29:00');
	assert.equal(dayTime(detail(ids.CONCERN), noon), 'Sun 10 Jan 23:14:00');
	assert.equal(dayTime(detail(ids.CONCERN), Date.parse('2028-03-01T20:00:00Z')), 'Sun 10 Jan 2027 23:14:00');
	// Just after midnight in UTC is still the day before at home.
	assert.equal(dayTime(night, Date.parse('2027-01-13T02:00:00Z')), 'Today 03:21:10');
	assert.equal(lasts(44000), '44 s');
	assert.equal(lasts(81000), '1 min 21 s');
	assert.equal(lasts(120000), '2 min');
	assert.equal(laterWords(69000), '69 s later');
	assert.equal(laterWords(240000), '4 min later');
	assert.equal(openedBy(night), 'the person sensor');
	assert.equal(openedBy(detail(ids.EMPTY)), 'the motion sensor');
	assert.equal(openedBy({trigger: {source: 'fluent'}}), 'the live detector');
	assert.equal(openedBy({trigger: {source: 'manual'}}), '“Record 15 s”');
	assert.equal(openedBy({pre_roll_ms: 5000, trigger: {source: 'sensors', sensors: [{kind: 'vehicle', on: 5000}, {kind: 'person', on: 5000}, {kind: 'animal', on: 9000}]}}), 'the vehicle and person sensors');
});

test('the headline is the verdict\'s sentence, and who decided is said in words', () => {
	assert.equal(headlineOf(detail(ids.ARRIVAL)), 'Resident A came home by car.');
	assert.equal(headlineOf(detail(ids.RECORDING)), 'Recording now.');
	assert.equal(headlineOf(detail(ids.ANALYSING)), 'Being analysed.');
	assert.equal(headlineOf(detail(ids.NO_VERDICT)), 'No verdict: the chat model did not answer.');
	assert.equal(headlineOf({state: 'analysed'}), 'Not judged yet.');
	assert.equal(decidedWords(detail(ids.ARRIVAL)), 'Decided by a rule at 16:30');
	assert.equal(decidedWords(detail(ids.NIGHT)), 'Judged by the chat model at 03:25 · the pictures lowered it from Concern');
	assert.equal(decidedWords(detail(ids.TALL)), 'Judged by the chat model at 15:06 · pictures not used');
	assert.equal(decidedWords(detail(ids.NO_VERDICT)), 'The chat model gave no verdict');
	assert.equal(decidedWords({id: ids.NIGHT, started_at: detail(ids.NIGHT).started_at, verdict: {level: 'concern', by: 'model', stands: 'picture', text: {level: 'concern'}}}), 'Judged by the chat model · the pictures agree');
	assert.equal(decidedWords({id: ids.NIGHT, started_at: detail(ids.NIGHT).started_at, verdict: {level: 'concern', by: 'model', stands: 'picture', text: {level: 'none'}}}), 'Judged by the chat model · the pictures raised it from No concern');
	assert.equal(decidedWords({}), '');
});

test('Why? lists what the verdict rests on, and never an internal name', () => {
	const night = detail(ids.NIGHT);
	const rows = whyRows(night, {
		subjects: [{id: 's1', title: 'Unknown person', who: 'unknown', seconds: '3', where: 'At the door.'}],
		zoneNames: ['Street', 'Porch'], zonesRevision: 3, clipClock: ms => `0:0${ms / 1000}`
	});
	assert.deepEqual(rows.map(row => row[0]), ['In the pictures', 'Pictures checked', 'From the facts alone', 'Decided by', 'When', 'Zones', 'Unknown person']);
	const by = Object.fromEntries(rows);
	assert.equal(by['In the pictures'], 'A person in a courier jacket puts a parcel down at the door and leaves.');
	assert.equal(by['Pictures checked'], 'One wide picture and one close-up of Unknown person at 0:02, looked at by the chat model.');
	assert.equal(by['From the facts alone'], 'Concern. An unknown person was at the door in the dark.');
	assert.equal(by['Decided by'], 'The chat model, from the facts below and the household notes.');
	assert.equal(by.When, '03:21:10, dark');
	assert.equal(by.Zones, 'Street, Porch (revision 3)');
	assert.equal(by['Unknown person'], 'unknown, 3 s in view. At the door.');

	const rule = Object.fromEntries(whyRows(detail(ids.ARRIVAL)));
	assert.equal(rule['Decided by'], 'A fixed rule (resident), without asking the chat model.');
	assert.equal(rule.Zones, 'None drawn on this camera when it was tagged');
	assert.equal(Object.fromEntries(whyRows(detail(ids.TALL))).Pictures, 'Not used: the picture could not be read. The verdict is from the facts alone.');
	assert.match(Object.fromEntries(whyRows(detail(ids.NO_VERDICT)))['Decided by'], /gave no verdict: the chat model did not answer\.$/);
	assert.deepEqual(whyRows({}), []);
	for (const event of events) {
		const text = [headlineOf(event), decidedWords(event), ...whyRows(event).flat()].join(' ');
		assert.doesNotMatch(text, /\b(Clear|Fluent)\b/, event.id);
	}
});

test('the corner picture steps up when the followed subject is under it, and comes back once it is clear', () => {
	// A 32:9 picture filling a 648 by 290 viewport: 1031 px wide, the window at its left edge.
	const view = frame({ vw: 648, tall: 290, ratio: 32 / 9 }), pan = { px: 0, py: 0 }, ratio = 32 / 9;
	// The corner picture is 230 by 65 px, 10 px from the left and the bottom: x 10 to 240, y 215 to 280.
	const at = (x, y, w = 30, h = 80) => [x / view.sw, y / view.sh, (x + w) / view.sw, (y + h) / view.sh];
	assert.equal(cornerFor(view, pan, null, ratio), 'bottom', 'nobody is followed');
	assert.equal(cornerFor(view, pan, at(400, 180), ratio), 'bottom', 'the subject is beside it');
	assert.equal(cornerFor(view, pan, at(100, 60), ratio), 'bottom', 'the subject is above it');
	assert.equal(cornerFor(view, pan, at(100, 190), ratio), 'top', 'the subject is under it');
	// Just clear of it: a picture that is up stays up, one that is down stays down.
	assert.equal(cornerFor(view, pan, at(256, 190), ratio, 'bottom'), 'bottom');
	assert.equal(cornerFor(view, pan, at(256, 190), ratio, 'top'), 'top');
	assert.equal(cornerFor(view, pan, at(300, 190), ratio, 'top'), 'bottom', 'well clear: back down');
	// The picture was moved: the same subject is elsewhere on screen.
	assert.equal(cornerFor(view, { px: -300, py: 0 }, at(400, 190), ratio), 'top');
	// A subject as tall as the picture is under both corners: it stays where it is.
	assert.equal(cornerFor(view, pan, at(100, 0, 40, 290), ratio, 'bottom'), 'bottom');
	assert.equal(cornerFor(view, pan, at(100, 0, 40, 290), ratio, 'top'), 'top');
});
