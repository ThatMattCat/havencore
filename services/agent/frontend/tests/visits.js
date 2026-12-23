// Synthetic visits for the production build. The PNG and silent MP4 are test
// bars encoded by haven_camera.encoding.still and .clip (ten 200 ms frames).
const at = seconds => new Date(Date.UTC(2030, 3, 3, 9, 4, seconds)).toISOString();
const common = { schema_version:1, camera:'demo_entry', state:'closed', end_reason:'quiet', revision:3 };
const expiry = '2099-01-01T00:00:00Z';
const link = {
	route_id:'gate_to_drive', travel_ms:6000, uncertainty_ms:50,
	departure:{camera:'demo_entry', visit_id:'entry', observation_id:'person'},
	arrival:{camera:'drive', visit_id:'peer', observation_id:'vehicle'}
};
export const entry = {
	...common, visit_id:'entry', started_at:at(0), last_at:at(7), labels:['person','knock','coverage'],
	observations:[
		{ id:'person', member_id:'track', observed_at:at(0), kind:'object', label:'person', validity:'current',
			face:{outcome:'identified', person_id:'sample', quality:0.97},
			spatial:[{kind:'entry', zone:'porch'},{kind:'crossing',line:'gate',direction:'negative_to_positive'}]},
		{ id:'sound', member_id:'sound', observed_at:at(2), kind:'sound', label:'knock', validity:'current', spatial:[] },
		{ id:'gap', member_id:'gap', observed_at:at(4), kind:'gap', label:'coverage', validity:'gap', spatial:[] },
		{ id:'later', member_id:'track', observed_at:at(7), kind:'object', label:'person', validity:'late', spatial:[] }
	],
	evidence:[
		{evidence_id:'thumbnail', member_id:'track', observation_id:'person', kind:'thumbnail', expires_at:expiry},
		{evidence_id:'still', member_id:'track', observation_id:'person', kind:'face', expires_at:expiry},
		{evidence_id:'clip', member_id:'track', kind:'clip', expires_at:expiry, start_at:at(0), end_at:at(2)}
	],
	links:[link], moves:[{member_id:'sound', from_id:'previous', to_id:'entry', moved_at:at(46)}]
};
export const other = {
	...common, visit_id:'older', revision:6, started_at:at(-32), last_at:at(-31), labels:['animal'],
	observations:[{id:'animal',member_id:'dog',observed_at:at(-32),kind:'object',label:'animal',spatial:[]}],
	evidence:[], links:[], moves:[]
};
export const peer = {
	...other, visit_id:'peer', camera:'drive', labels:['vehicle'], started_at:at(6), last_at:at(8),
	observations:[{id:'vehicle',member_id:'car',observed_at:at(6),kind:'object',label:'vehicle',spatial:[]}],
	links:[link]
};
export function summary({observations, evidence, links, moves, ...item}) { return item; }

// Fluent and Clear see a person at the same time. Their members, anchors
// and points are independent. A second view shares the Clear track.
export function reportAt(revision, report_stage, named = true) {
	const clear = ['improved','mixed','complete'].includes(report_stage);
	const closed = !['preliminary','improved'].includes(report_stage);
	const person = { ...entry.observations[0], id:clear ? 'clear' : 'preview',
		member_id:clear ? 'track' : 'fluent', face:clear && named ? entry.observations[0].face : null };
	const observations = [person];
	if (clear) observations.push({...other.observations[0], observed_at:at(2)}, entry.observations[3]);
	if (report_stage === 'mixed') observations.push({...peer.observations[0], observed_at:at(90)});
	const visit = {...entry, revision, report_stage, state:closed ? 'closed' : 'active',
		end_reason:closed ? 'quiet' : null, labels:[...new Set(observations.map(o => o.label))].sort(),
		last_at:at(report_stage === 'mixed' ? 90 : 7), observations, evidence:[], links:[], moves:[],
		path_version:revision.toString(16).padStart(64,'0')};
	const items = observations.filter(o => o.id !== 'later').map(o => ({
		anchor_id:o.id, member_id:o.member_id, simplified:false,
		points:[{ms:0,x:.2,y:.5,start:true},{ms:800,x:clear ? .8 : .1,y:.5,start:false}]
	})).sort((a,b) => a.member_id.localeCompare(b.member_id));
	return {visit, paths:{schema_version:1, visit_id:visit.visit_id, camera:visit.camera,
		path_version:visit.path_version, items, next:null}};
}

// A recorder with authorized clips and a second, sensor-only encounter.
export const recap = {
	schema_version:1, camera:other.camera, since:at(-84000), until:at(2400),
	visits:4, by_label:{animal:3, person:1, knock:1, vehicle:1}, gaps:1, partial:false,
	encounters:[
		{started_at:at(-32), last_at:at(-12), assessment:'possible', species:'cat', sightings:4,
			sources:[{visit_id:other.visit_id, observed_at:at(-32)}, {visit_id:'second', observed_at:at(-14)}],
			preview:{observation_id:'animal', visit_id:other.visit_id, observed_at:at(-32)}},
		{started_at:at(-5200), last_at:at(-5200), assessment:'sensor_only', species:null, sightings:1,
			sources:[{visit_id:'sensor', observed_at:at(-5200)}], preview:null}
	]
};

// recording.mp4 is a generated 640 x 360 silent Baseline clip, ten 200 ms
// frames. The amber block disappears between two passes. A violet circle
// overlaps in time. A second, differently sized part uses synthetic.mp4.
export function recorded(revision = 4, stage = 'complete') {
	const {visit, paths} = reportAt(revision, stage);
	visit.recording = {recording_id:'original', review_at:at(0), duration_ms:6300, expires_at:expiry};
	const {schema_version, camera, visit_id, path_version} = visit;
	const index = {schema_version, camera, visit_id, path_version, ...visit.recording,
		parts:[[0,2000],[2300,4300],[4300,6300]], gaps:[[2000,2300]]};
	const strokes = [];
	if (stage === 'complete') {
		const [person, dog] = visit.observations;
		const observed = ms => new Date(Date.parse(at(0)) + ms).toISOString();
		person.observed_at = observed(200);
		dog.observed_at = observed(400);
		const track = {member_id:'track', anchor_id:'clear', anchor_ms:200, label:'person'};
		const pass = frames => frames.map(i => ({
			ms:i*200, end_ms:(i+1)*200, score:.94, box:[(i+.5)/10,.25,(i+1.5)/10,.75]
		}));
		strokes.push(
			{...track, identity_observation_id:'clear', person_name:'Robin', samples:pass([1,2,3])},
			{...track, samples:pass([5,6,7])},
			{member_id:'dog', anchor_id:'animal', anchor_ms:400, label:'animal',
				samples:[{ms:400, end_ms:600, score:.87, box:[.65,.5,.8,.7], detail:'cat'}]},
			{...track, samples:[{ms:2300, end_ms:2500, score:.8, box:[0,0,.25,.25]}]}
		);
		for (const path of paths.items) {
			path.points = strokes.filter(stroke => stroke.member_id === path.member_id)
				.flatMap(stroke => stroke.samples.map(({ms, box}, i) => ({
					ms:ms - stroke.anchor_ms, start:!i, x:(box[0]+box[2])/2, y:box[3]
				})));
		}
	}
	return {visit, paths, index, strokes, clips:['demo_entry'], people:true};
}
