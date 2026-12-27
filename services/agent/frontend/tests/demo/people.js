// The demo household's profiles, in the shape of the face service's answers
// (see tests/people-harness.js).
import { profile } from '../people-harness.js';

export const people = [
	profile(0, 'Robin', 'resident', 6), profile(1, 'Mara', 'resident', 5), profile(2, 'Jo', 'guest', 2)
];
