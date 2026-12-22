<script>
	import { onMount, tick } from 'svelte';
	let {camera, geometry} = $props();
	let state = $state(null), draft = $state(null), review = $state(null);
	let busy = $state(false), message = $state(''), error = $state('');
	let example = $state('');
	let selectedCase = $derived(review?.cases.find(row => row.case === example) ?? review?.cases[0]);
	let index = $state(0), at = $state('2030-01-10T23:00');
	let rule = $derived(draft?.rules[index]);
	let active, heading = $state(), alert = $state();
	const days = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'];
	const objects = ['person','vehicle','animal','package'];
	const labels = [...objects,'motion','contact','doorbell','knock','bark','impact','alarm','horn','glass_break','loud_change'];
	const modes = ['home','away','sleeping','unknown'];
	const outcomes = ['history','quiet','ignore','digest','notify','priority'];
	const areas = ['entry','exit','stop','dwell','crossing'];
	const preset = () => ({start:'22:00',end:'07:00',days:[0,1,2,3,4,5,6]});
	const title = text => text[0].toUpperCase()+text.slice(1).replaceAll('_',' ');
	const outcome = r => r.action.priority === 'high' ? 'priority' : r.action.kind;
	const place = r => r.when.event ?? (r.when.dwell_s != null ? 'dwell' : r.when.line != null ? 'crossing' : '');
	const describe = {phone:'Private alerts',editor:'Edit rules',room:'Public room alert'};
	const idPattern = '[a-z][a-z0-9_]{0,47}';

	function add() {
		let n = 1;
		while (draft.rules.some(r => r.id === 'person_'+n)) n++;
		index = draft.rules.length;
		draft.rules.push({id:'person_'+n,camera,when:{class:'person',modes:['away','sleeping']},
			action:{kind:'history',priority:'normal'},rank:0,cooldown_s:0});
		review = null;
	}

	function summary(result) {
		if (result.facts_blocked && result.outcome !== result.effective) return 'History (camera inputs unverified)';
		return result.outcome === result.effective ? title(result.effective)
			: title(result.effective)+' ('+title(result.outcome)+' held by quiet hours)';
	}

	function condition(item, reason) {
		if (reason === 'dwell') return item.zone+' · Dwell '+item.when.dwell_s+' s';
		if (reason === 'zone') return 'Zone '+item.zone;
		if (reason === 'line') return 'Line '+item.when.line;
		return title(reason)+' · '+title(item.when.class);
	}

	function spatial(kind) {
		Object.assign(rule.when, {event:null,line:null,direction:null,dwell_s:null});
		rule.zone = null;
		if (kind === 'crossing') rule.when.line = geometry?.lines[0]?.id ?? '';
		else if (kind) {
			rule.zone = geometry?.zones[0]?.id ?? '';
			if (kind === 'dwell') rule.when.dwell_s = 30;
			else rule.when.event = kind;
		}
	}

	async function send(action) {
		if (busy || document.hidden) return;
		active = new AbortController();
		const {signal} = active;
		busy = true;
		error = message = '';
		const load = action === 'load';
		try {
			const body = load ? null : {
				schema_version:1,camera,expected:state.revision,action,settings:draft,
				sample:{at:at+'Z',rule:rule?.id ?? null},
				targets:state.options.filter(o => o.selected).map(o => o.target),
				review:action === 'save' ? review.review : undefined
			};
			const response = await fetch('/api/camera-rules'+(load ? '?camera='+encodeURIComponent(camera) : ''), {
				signal, cache:'no-store', credentials:'omit', redirect:'error', method:load?'GET':'POST',
				headers:{'X-HavenCore-Dashboard':'camera-rules','Content-Type':'application/json'},
				body:load ? undefined : JSON.stringify(body)
			});
			if ([401,403].includes(response.status)) throw new Error('denied');
			const result = await response.json();
			if (signal.aborted) return;
			if (!response.ok || result.camera !== camera || result.schema_version !== 1) throw new Error(String(response.status));
			if (load) {
				state = result;
				draft = result.settings;
				index = 0;
				review = null;
			} else if (action === 'preview' && result.revision === body.expected && result.review) {
				example = '';
				review = result;
				await tick();
				heading?.focus();
			} else if (action === 'save' && result.revision === body.expected+1) {
				const supported = review.unsupported && !Object.keys(review.unsupported).length;
				review = draft = state = null;
				busy = false;
				await send('load');
				if (!signal.aborted && state?.revision === result.revision) message = supported
					? 'Policy revision saved. Phone consent and server activation are separate.'
					: 'Policy saved with unverified inputs. Review and save again before activation.';
				else throw new Error();
			} else throw new Error();
		} catch(e) {
			if (signal.aborted) return;
			review = null;
			if (e.message === '409') error = 'Revision, permissions or review changed. Reload before editing.';
			else if (e.message === 'denied') error = 'Rule access denied. Check dashboard access and reload.';
			else if (action === 'save') error = 'Save unconfirmed. Reload and check the revision before making another change.';
			else if (e.message === '422') error = 'Check the time zone, distinct times and days, unique rule IDs and required conditions.';
			else error = 'Rules unavailable. Check the connection and reload.';
			if (action === 'save' || load || ['409','denied'].includes(e.message)) state = draft = null;
			await tick();
			alert?.focus();
		} finally {
			if (!signal.aborted) busy = false;
		}
	}
	onMount(() => {
		send('load');
		return () => active?.abort();
	});
</script>

{#snippet windowFields(name, obj, field)}
	<div>
		<label class="check"><input type="checkbox" checked={!!obj[field]}
			onchange={e => obj[field] = e.currentTarget.checked ? preset() : null} />{name}</label>
		{#if obj[field]}
			{@const w = obj[field]}
			<div class="grid">
				<label>{name} start<input type="time" required bind:value={w.start}/></label>
				<label>{name} end<input type="time" required bind:value={w.end}/></label>
			</div>
			<div class="bar">
				{#each days as day,i}
					<label class="check"><input type="checkbox" value={i} checked={w.days.includes(i)}
						onchange={() => w.days = w.days.includes(i) ? w.days.filter(d => d !== i) : [...w.days,i]} />{day}</label>
				{/each}
			</div>
		{/if}
	</div>
{/snippet}

<div class="rules">
	<div class="bar">
		<h2>Rules for {camera}</h2>
		<button disabled={busy} onclick={() => send('load')}>Reload rules</button>
	</div>
	{#if error}<p role="alert" tabindex="-1" bind:this={alert}>{error}</p>{/if}
	{#if busy || message}<p role="status">{busy ? 'Checking settings…' : message}</p>{/if}
	{#if draft}
		<p>Policy revision {state.revision} · Dry run only. Examples use configured inputs. Existing routines can still send alerts independently.</p>
		<form onsubmit={e => {e.preventDefault();send('preview')}} oninput={() => review = null} onchange={() => review = null}>
			<fieldset disabled={busy}>
				<section>
					<h3>Household timing</h3>
					<div class="grid">
						<label>Time zone (IANA)<input required maxlength="64" bind:value={draft.timezone} /></label>
						<label>Presence freshness (1–86400 s)<input type="number" required min="1" max="86400" bind:value={draft.presence_max_age_s} /></label>
					</div>
					<p>Sleep changes home to sleeping. Quiet hours hold every alert in history, including priority and digests. Choose the days each window starts.</p>
					{@render windowFields('Sleep schedule',draft,'sleep')}
					{@render windowFields('Quiet hours',draft,'quiet_hours')}
				</section>

				<section>
					<div class="bar">
						<h3>Activity rules · {draft.rules.length}</h3>
						<button type="button" disabled={draft.rules.length >= 128} onclick={add}>Add rule</button>
					</div>
					<p>History is the default. Higher rank wins, then urgency, then list order. Missing or conflicting presence uses Unknown.</p>
					{#if rule}
						<label>Rule to edit and test
							<select bind:value={index}>
								{#each draft.rules as item,i}
									<option value={i}>{i+1}. {item.id} · {title(item.when.class)} · {title(outcome(item))}</option>
								{/each}
							</select>
						</label>
						{@const w = rule.when}
						<div class="grid">
							<label>Rule ID<input required pattern={idPattern} maxlength="48" bind:value={rule.id} />
								<small>Lowercase letter first, then letters, digits or underscores.</small></label>
							<label>Activity<select value={w.class} onchange={e => {
								w.class = e.currentTarget.value;
								if (w.class !== 'person') w.identity = null;
								if (!objects.includes(w.class)) {w.count = null; spatial('');}
							}}>{#each labels as kind}<option value={kind}>{title(kind)}</option>{/each}</select></label>
							<label>Outcome<select value={outcome(rule)} onchange={e => {
								const value = e.currentTarget.value;
								rule.action = value === 'priority' ? {kind:'notify',priority:'high'} : {kind:value,priority:'normal'};
								if (rule.action.kind !== 'notify') rule.cooldown_s = 0;
							}}>{#each outcomes as kind}<option value={kind}>{title(kind)}</option>{/each}</select></label>
							<label>Rank (0–1000)<input required type="number" min="0" max="1000" bind:value={rule.rank}/></label>
							{#if rule.action.kind === 'notify'}
								<label>Cooldown (0–86400 s)<input type="number" required min="0" max="86400" bind:value={rule.cooldown_s}/></label>
							{/if}
						</div>
						<div class="bar">
							{#each modes as m}
								<label class="check"><input type="checkbox" checked={w.modes.includes(m)}
									onchange={() => w.modes = w.modes.includes(m) ? w.modes.filter(v => v !== m) : [...w.modes,m]}/>{title(m)}</label>
							{/each}
						</div>
						<div class="grid">
							{#each [['presence',['home','away','missing','stale','conflict','future','unavailable']],['contact',['on','off','missing','conflict']],['identity',['known','unresolved']]] as [key,choices]}
								{#if key !== 'identity' || w.class === 'person'}
									<label>{title(key)}<select bind:value={w[key]}><option value={null}>Any</option>
										{#each choices as v}<option value={v}>{title(v)}</option>{/each}
									</select></label>
								{/if}
							{/each}
							{#if objects.includes(w.class)}
								<label>Exact count (1–512, optional)<input type="number" min="1" max="512" bind:value={w.count}/></label>
								<label>Movement<select value={place(rule)} onchange={e => spatial(e.currentTarget.value)}>
									<option value="">Any</option>
									{#each areas as kind}<option value={kind}>{title(kind)}</option>{/each}
								</select></label>
								{#if place(rule)}
									{@const line = place(rule) === 'crossing'}
									{@const ids = (line ? geometry?.lines : geometry?.zones)?.map(i => i.id) ?? []}
									<label>{line ? 'Line' : 'Zone'} ID
										<input required pattern={idPattern} maxlength="48" list="shapes" value={line ? w.line : rule.zone}
											oninput={e => {if (line) w.line=e.currentTarget.value; else rule.zone=e.currentTarget.value;}}/>
										<datalist id="shapes">{#each ids as id}<option value={id}></option>{/each}</datalist>
										{#if !ids.includes(line ? w.line : rule.zone)}<small>Missing from setup. A real match needs this shape.</small>{/if}
									</label>
									{#if line}
										<label>Direction<select bind:value={w.direction}><option value={null}>Either</option>
											<option value="negative_to_positive">Negative to positive</option><option value="positive_to_negative">Positive to negative</option>
										</select></label>
									{:else if w.dwell_s != null}
										<label>Dwell (1–3600 s)<input type="number" required min="1" max="3600" value={w.dwell_s} oninput={e => w.dwell_s = e.currentTarget.valueAsNumber}/></label>
									{/if}
								{/if}
							{/if}
						</div>
						{@render windowFields('Rule schedule',w,'schedule')}
						<div class="bar">
							<button type="button" disabled={!index} onclick={() => {
								draft.rules.splice(index-1,0,draft.rules.splice(index,1)[0]); index--; review=null;
							}}>Move up</button>
							<button type="button" onclick={() => {draft.rules.splice(index,1); index=Math.max(0,index-1); review=null}}>Remove rule</button>
						</div>
					{/if}
				</section>
				<section>
					<h3>Recipients and editors</h3>
					<p>Private alerts need a second opt-in on that phone. Room approval allows only “Camera activity” on this assignment. Public snapshots require separate approval on the server and tablet. Editing requires camera setup access. Nothing is selected by default.</p>
					{#each state.options as o}
						<label class="check"><input type="checkbox" bind:checked={o.selected} />
							<span>{describe[o.target.kind]} · {o.label} {o.area ?? ''}
								{#if o.target.kind === 'phone'} · {o.opted_in ? 'Accepted' : 'Needs opt-in'}{/if}
								<small>{o.target.pairing_id}</small>
							</span>
						</label>
					{:else}<p>No eligible devices. Check visit and setup grants or room assignments in Permissions.</p>{/each}
				</section>
				<section>
					<h3>Compare outcomes</h3>
					<p>Both revisions use the same synthetic event with no prior alerts. The server checks the proposed rules against the camera settings. The sleeping case uses a manual override.</p>
					<label>Example time (UTC)<input type="datetime-local" required bind:value={at} /></label>
					<button class="primary" type="submit">Compare dry run</button>
				</section>
			</fieldset>
		</form>
		{#if review}
			<section class="review">
				<h3 bind:this={heading} tabindex="-1">Current → proposed</h3>
				{#if !review.unsupported}
					<p>Camera inputs could not be verified. Review again when the camera service is available.</p>
				{:else if Object.keys(review.unsupported).length}
					<p>The camera cannot supply every condition. Check these rules before activation.</p>
					{#each draft.rules as item}
						{#if Object.hasOwn(review.unsupported, item.id)}
							<p>{item.id} · Unsupported condition · {condition(item, review.unsupported[item.id])}</p>
						{/if}
					{/each}
				{/if}
				{#each review.cases as row}
					<details name="policy-example" ontoggle={e => { if (e.currentTarget.open) example = row.case; }}>
						<summary>{title(row.case)} · {summary(row.before)} → {summary(row.after)}</summary>
						<p>Example only · {summary(row.after)} · No alert sent</p>
						{#each [row.before,row.after] as result,i}
							<h4>{i ? 'Proposed' : 'Current'} · {result.rule_id ?? 'Default'} · {summary(result)}</h4>
							<p>{result.household.local} · Mode {title(result.household.mode)} · Presence {title(result.household.presence)} · Source {title(result.household.source)}</p>
							<p>{title(result.facts.label)} · {result.facts.count ?? 'Sensor'} · {result.facts.identity ?? 'No identity'} · Contact {result.facts.contact}</p>
							{#each result.facts.spatial as f}<p>{title(f.kind)} · {f.zone ?? f.line} {f.direction ?? ''} {f.duration_ms ? f.duration_ms/1000+' s' : ''}</p>{/each}
							{#each result.checks as c}
								<p>{c.rule_id} · Rank {c.rank} · {title(c.outcome)} · {['matched','lower_rank','lower_urgency','later_rule'].includes(c.reason) ? title(c.reason) : 'Unmet condition · '+title(c.reason)} · Cooldown {c.remaining_s}/{c.cooldown_s} s</p>
							{/each}
						{/each}
					</details>
				{/each}
				<h4>Selected access</h4>
				{#each state.options.filter(o => o.selected) as o}
					<p>{describe[o.target.kind]} · {o.label} {o.area ?? ''} · {o.target.pairing_id}
						{o.target.kind === 'phone' && !o.opted_in ? ' · Waiting for opt-in' : ''}</p>
				{:else}<p>No recipients or phone editors selected.</p>{/each}
				{#if selectedCase}
					<p>{title(selectedCase.case)} · {selectedCase.after.rule_id ?? 'Default'} · {summary(selectedCase.after)}</p>
				{/if}
				{#if !review.unsupported || Object.keys(review.unsupported).length}
					<p>Example only · No alert sent. Review and save again with verified inputs before activation. Phone consent is separate.</p>
				{:else}
					<p>Example only · No alert sent. Saving the policy, phone consent and server activation are separate.</p>
				{/if}
				<button class="primary" disabled={busy} onclick={() => send('save')}>Confirm and save rules</button>
			</section>
		{/if}
	{/if}
</div>

<style>
	.rules, section, fieldset, label { display:grid; min-width:0; gap:.85rem; }
	fieldset { border:0; padding:0; margin:0; }
	section { padding:clamp(.85rem,2vw,1.3rem); border:1px solid var(--edge); border-radius:var(--radius); background:var(--panel); }
	.rules { overflow-wrap:anywhere; }
	.rules :is(div,form,input,select,span) { min-width:0; }
	h2 { font-size:1.16rem; }
	h3 { font-size:1.04rem; }
	p, small { color:var(--secondary); }
	small { display:block; font-size:.86rem; }
	.grid { display:grid; align-items:start; gap:.9rem; grid-template-columns:repeat(auto-fit,minmax(min(100%,14rem),1fr)); }
	.bar, .check { display:flex; align-items:center; gap:.55rem; flex-wrap:wrap; }
	.check { flex-wrap:nowrap; cursor:pointer; min-height:44px; padding:.4rem; }
	.bar h2, .bar h3 { margin-right:auto; }
	button, input, select { border:1px solid var(--strong-edge); background:var(--surface); border-radius:10px; padding:.65rem; min-height:44px; }
	select, input { width:100%; }
	input[type=checkbox] { width:1.2rem; height:1.2rem; min-height:0; flex:none; }
	.primary { background:var(--accent); color:var(--canvas); font-weight:600; }
	summary { cursor:pointer; padding:.65rem 0; color:var(--accent); font-weight:600; }
	.review { border-color:var(--accent); }
	button:disabled { opacity:.6; }
	[role=alert] { color:var(--danger); }
</style>
