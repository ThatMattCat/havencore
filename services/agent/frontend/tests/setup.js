// In-memory settings and fixed examples for the dashboard tests and offline tour.
const defaults = {detect_fps:5,pre_roll_s:20,post_roll_s:8,ring_mib:32};
const profiles = [
	{id:'entry',capture:{...defaults,pre_roll_s:10}},
	{id:'driveway',capture:{...defaults,post_roll_s:12}},
	{id:'panoramic_yard',capture:{...defaults,ring_mib:64}}
];
const inputs = [{id:'wide',label:'main'},{id:'small',label:'sub'},{id:'gate',label:'contact'}];
const draft = {profile:'entry',capture:{detect_fps:4},min_score:null,ha_inputs:inputs,reverse_streams:false,
	geometry:{zones:[{id:'porch',polygon:[[.31,.27],[.68,.27],[.77,.78],[.23,.78]]}],
		lines:[{id:'gate',points:[[.2,.2],[.2,.86]]}],masks:[]},
	listen:false,sounds:[],max_bytes:1073741824,retention:{thumbnail:86400,clip:3600,known:86400,unidentified:86400}};
const health = {status:'running',ha:{inputs:inputs.map(i=>({...i,status:'available'}))},audio:{status:'off'}};
export function simulation(walk = () => ({samples:61,masked:0,outside:0,
	facts:[{kind:'crossing',line:'gate',at_ms:1600,direction:'positive_to_negative'},{kind:'entry',zone:'porch',at_ms:2400}]})) {
	const data = structuredClone({
		schema_version:1,revision:2,profiles,storage:'ok',backend:'cpu',
		history:[{revision:2,name:'front_path'},{revision:1,name:'initial'}],
		limits:{max_total_fps:60,max_total_ring_mib:256,media_bytes:4294967296,reserve_bytes:2147483648},
		devices:[[{entity:'camera.sample_main',status:'available',camera:'entry',input:'wide'},
			{entity:'camera.sample_sub',status:'available',camera:'entry',input:'small'},
			{entity:'number.sample_delay',status:'available'}]],
		cameras:[{id:'entry',adapter:'fixture',video:true,main:true,max_fps:12,microphone:true,
			sounds:['knock','impact','bark'],inputs,health,draft,masks:1,host_masks:[[[.8,.1],[1,.1],[1,.4],[.8,.4]]]},
			{id:'drive',adapter:'legacy',video:true,main:false,max_fps:5,microphone:false,
				sounds:[],inputs:[],health,draft:{...draft,profile:'driveway',ha_inputs:[],capture:{pre_roll_s:0},
					geometry:{zones:[],lines:[],masks:[]}},masks:0,host_masks:[]}]
	});
	function snapshot(d,enabled=true) {
		const p = data.profiles.find(p=>p.id===d.profile);
		return {enabled,profile:d.save_profile || d.profile,inputs:d.ha_inputs.map(i=>i.label+' · '+i.id),
			reverse_streams:d.reverse_streams,listen:d.listen,sounds:d.sounds,max_bytes:d.max_bytes,
			...Object.fromEntries(Object.entries(d.retention).map(([k,v])=>[k+'_seconds',v])),
			...p.capture,...d.capture,min_score:d.min_score??p.min_score??0.5,
			origins:Object.fromEntries([...Object.keys(defaults),'min_score'].map(k=>[k,
				(d.capture[k]??d[k])!=null&&!d.save_profile?'camera':p.capture[k]!==defaults[k]?'profile':'default']))};
	}
	for (const c of data.cameras) c.effective = snapshot(c.draft);
	const revisions = {1:structuredClone(data.cameras),2:structuredClone(data.cameras)};
	revisions[1][0].draft.capture.detect_fps=3;
	function examples(c) {
		return c.enabled ? [...(c.min_score <= .55 ? ['person at 55%'] : []),
			...(c.min_score <= .82 ? ['vehicle at 82%'] : []), ...c.listen ? c.sounds : []] : [];
	}
	return body => {
		if (!body) return data;
		const c = data.cameras.find(c=>c.id===body.camera);
		const d = body.draft ?? {...revisions[body.restore]?.find(item=>item.id===c.id).draft,geometry:c.draft.geometry};
		if (body.action==='test') return {schema_version:1,role:body.role,width:body.role==='sub'?640:1920,height:body.role==='sub'?360:1080};
		if (body.action==='preview') {
			const after = snapshot(d);
			const beforeMasks = c.draft.geometry.masks.map(m=>JSON.stringify(m.polygon));
			const afterMasks = d.geometry.masks.map(m=>JSON.stringify(m.polygon));
			return {schema_version:1,review:'f'.repeat(64),keep_readers:false,before:c.effective,after,
				mask_changed:JSON.stringify(beforeMasks)!==JSON.stringify(afterMasks),
				may_uncover:beforeMasks.some(m=>!afterMasks.includes(m)),
				replay:{before:c.health && walk(c.draft.geometry,body.replay,c.host_masks),after:walk(d.geometry,body.replay,c.host_masks)},
				previous_examples:examples(c.effective),examples:examples(after),fps:after.detect_fps+5,ring_mib:after.ring_mib,
				usage:{held_bytes:0,shortened_files:0,newly_due_bytes:0}};
		}
		if (body.action==='pause') {
			c.effective.enabled=false;
			c.health=null;
		} else {
			c.effective=snapshot(d);
			c.draft=structuredClone(d);
			c.masks=c.host_masks.length+d.geometry.masks.length;
			c.health={...health,audio:{status:d.listen?'running':'off'}};
			if (d.save_profile) {
				const preset = data.profiles.find(p=>p.id===d.profile);
				data.profiles.push({id:d.save_profile,capture:{...preset.capture,...d.capture},min_score:d.min_score});
				Object.assign(c.draft,{profile:d.save_profile,save_profile:null,capture:{},min_score:null});
			}
		}
		data.history.unshift({revision:++data.revision,name:body.name??'pause'});
		revisions[data.revision]=structuredClone(data.cameras);
		return {schema_version:1,revision:data.revision};
	};
}
