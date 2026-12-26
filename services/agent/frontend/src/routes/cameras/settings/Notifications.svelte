<script>
	// Notifications for camera events: the master switch, what each channel
	// tells and when, which cameras, the test buttons, and what was decided
	// for the recent events. While the switch is off nothing is sent and every
	// decision is still recorded, so notes and zones can be tuned first.
	import { onMount } from 'svelte';
	import { Bell, BellOff, History, Smartphone, Speaker } from '$lib/icons';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import VerdictBadge from '$lib/ui/VerdictBadge.svelte';
	import { CHANNELS, LEVELS, LEVEL_WORDS, channelMark, channelWords, clockChoices, dayRows, dayWords, heldWords, markOf, replayWords, whenWords } from '$lib/cameras/notify.js';
	import { notify } from '$lib/cameras/notify.svelte.js';
	import { fail, show } from '$lib/ui/toasts.svelte.js';

	let asking = $state(false); // the question before turning it on
	let days = $state(7);

	const from = $derived(notify.from);
	const draft = $derived(notify.draft);
	const saving = $derived(notify.phase === 'saving');
	const zone = $derived(from?.home.zone);
	const cameraName = (id) => from?.cameras.find((camera) => camera.id === id)?.name ?? id;
	const rows = $derived(dayRows(notify.days));
	const phones = $derived(from?.phones ?? []);
	// Speakers that were chosen and are no longer offered stay listed, so they can be unticked.
	// Until the next save, so that unticking one does not make it vanish under the pointer.
	const offered = $derived([...(notify.targets ?? []), ...[...new Set([...(from?.settings.speaker.targets ?? []), ...(draft?.speaker.targets ?? [])])].filter((name) => !(notify.targets ?? []).some((row) => row.name === name)).map((name) => ({ name, missing: true }))]);
	const NAMES = { phone: 'Phone app', speaker: 'Speakers and displays' };
	const ICONS = { phone: Smartphone, speaker: Speaker };

	function toggleLevel(name, level) {
		const levels = draft[name].levels;
		draft[name].levels = levels.includes(level) ? levels.filter((l) => l !== level) : [...levels, level];
	}
	function toggleTarget(target) {
		const targets = draft.speaker.targets;
		draft.speaker.targets = targets.includes(target) ? targets.filter((t) => t !== target) : [...targets, target];
	}

	async function save() {
		try {
			await notify.save();
			show(notify.on ? 'Saved. The next event is decided with these settings.' : 'Saved. Notifications are still off: nothing is sent.');
			notify.list();
		} catch (error) {
			fail(`Could not save: ${error.message}`);
		}
	}
	async function turn(on) {
		asking = false;
		try {
			await notify.turn(on);
			show(on ? 'Notifications are on.' : 'Notifications are off. Nothing is sent.');
		} catch (error) {
			fail(`Could not change it: ${error.message}`);
		}
	}
	async function test(channel) {
		try {
			const found = await notify.test(channel);
			if (found.problem) return fail(found.problem);
			const failed = found.results.filter((row) => !row.sent);
			const what = channel === 'phone' ? 'test notification' : 'test announcement';
			if (!failed.length) show(`Sent the ${what} to ${found.results.map((row) => row.target).join(', ')}.`);
			else fail(`The ${what} reached ${found.sent} of ${found.results.length}. ${failed.map((row) => `${row.target}: ${hintWords(row.error)}`).join('; ')}.`);
		} catch (error) {
			fail(`Could not send the test: ${error.message}`);
		}
	}
	// A phone hint that did not go out, in words. A speaker's reason is already a sentence.
	const hintWords = (code) => ({
		no_endpoint: 'the app has not registered for push yet',
		endpoint_not_allowed: 'no push server is set up for hints',
		unreachable: 'the push server did not answer'
	}[code] ?? code ?? 'failed');

	async function replay() {
		try {
			await notify.replay(Number(days));
			show('Replay done. Nothing was sent.');
		} catch (error) {
			fail(`Could not run the replay: ${error.message}`);
		}
	}
	function showing(change) {
		Object.assign(notify, change);
		notify.list();
	}

	onMount(() => notify.load());
</script>

<svelte:document onvisibilitychange={() => { if (!document.hidden) notify.load(); }} />

<section class="panel" id="notifications" aria-labelledby="notifications-heading">
	<div class="panel-head">
		<h2 id="notifications-heading"><Bell aria-hidden="true" />Notifications</h2>
		<span class="grow"></span>
		{#if from}<StatusPill tone={notify.on ? 'ok' : ''}>{notify.on ? 'On' : 'Off'}</StatusPill>{/if}
	</div>
	{#if from && draft}
		<div class="master" data-on={notify.on}>
			<p role="status">
				{#if notify.on}<strong>On: events are sent as set below.</strong> Every decision is listed under Recent decisions.
				{:else}<strong>Off: nothing is sent.</strong> Decisions below show what would have been sent.{/if}
			</p>
			{#if notify.on}
				<button class="btn" disabled={notify.busy === 'switch'} onclick={() => turn(false)}><BellOff aria-hidden="true" />Turn notifications off</button>
			{:else}
				<button class="btn" disabled={notify.busy === 'switch' || notify.dirty} onclick={() => (asking = true)}><Bell aria-hidden="true" />Turn notifications on</button>
			{/if}
		</div>
		{#if !notify.on && notify.dirty}<p class="meta">Save the settings before turning notifications on.</p>{/if}
		{#if from.follower.worker === 'unreachable'}<p class="meta"><span class="warn">The camera worker is not answering.</span> Events are decided when it is back. One that is more than {from.fresh_minutes} minutes old by then is listed as missed and not sent.</p>{/if}

		{#each CHANNELS as name (name)}
			{@const channel = draft[name]}
			{@const Icon = ICONS[name]}
			<fieldset class="channel" disabled={saving} aria-labelledby="notify-{name}">
				<div class="channel-head">
					<h3 id="notify-{name}"><Icon aria-hidden="true" />{NAMES[name]}</h3>
					<label class="check"><input type="checkbox" bind:checked={channel.enabled} />{name === 'phone' ? 'Tell phones' : 'Announce on speakers'}</label>
				</div>
				<p class="meta">
					{channelWords(channel)}
					{#if name === 'phone'}
						The phone gets a hint with no content and fetches the notification itself over its paired connection.
					{:else}
						A short sentence or a sound, once. A speaker that is busy, quiet or away is skipped, never tried again.
					{/if}
				</p>
				<div class="grid">
					<div class="opt">
						<span class="label" id="notify-{name}-levels">Levels that notify</span>
						<div class="picks" role="group" aria-labelledby="notify-{name}-levels">
							{#each LEVELS as level (level)}
								<label class="check"><input type="checkbox" checked={channel.levels.includes(level)} onchange={() => toggleLevel(name, level)} />{LEVEL_WORDS[level]}</label>
							{/each}
						</div>
					</div>
					<div class="opt">
						<label class="label" for="notify-{name}-limit">At most, in one hour</label>
						<select class="field" id="notify-{name}-limit" bind:value={channel.max_per_hour}>
							{#each [1, 2, 3, 4, 6, 8, 12, 20, 30] as n (n)}<option value={n}>{n}</option>{/each}
							{#if ![1, 2, 3, 4, 6, 8, 12, 20, 30].includes(channel.max_per_hour)}<option value={channel.max_per_hour}>{channel.max_per_hour}</option>{/if}
						</select>
						<small>A safety limit. What it holds back is counted on the next one: "3 more events since".</small>
					</div>
				</div>
				<div class="opt">
					<span class="label">Quiet hours, on the home's clock ({zone})</span>
					{#each LEVELS as level (level)}
						{@const quiet = channel.quiet[level]}
						<div class="quiet">
							<label class="check"><input type="checkbox" bind:checked={quiet.on} />Silent for {LEVEL_WORDS[level].toLowerCase()}</label>
							<span class="span"><label class="time">from
								<select class="field" bind:value={quiet.start} disabled={!quiet.on} aria-label="{NAMES[name]}: silent for {LEVEL_WORDS[level].toLowerCase()} from">
									{#each clockChoices(quiet.start) as time (time)}<option>{time}</option>{/each}
								</select>
							</label>
							<label class="time">to
								<select class="field" bind:value={quiet.end} disabled={!quiet.on} aria-label="{NAMES[name]}: silent for {LEVEL_WORDS[level].toLowerCase()} until">
									{#each clockChoices(quiet.end) as time (time)}<option>{time}</option>{/each}
								</select>
							</label></span>
						</div>
					{/each}
				</div>

				{#if name === 'phone'}
					<div class="opt">
						<span class="label">Phones that are told</span>
						{#if phones.length}
							<ul class="phones">
								{#each phones as phone, i (i)}
									<li><strong>{phone.label}</strong> · {phone.cameras.map(cameraName).join(', ')}{#if !phone.push} · <span class="warn">the app has not registered for push yet, so it sees notifications only when opened</span>{/if}</li>
								{/each}
							</ul>
						{:else}
							<p class="meta">No phone has Camera notifications turned on. Seeing a camera's events does not turn it on: choose the phone in <a href="/permissions">Permissions</a>, turn on Camera notifications and save.</p>
						{/if}
						{#if !from.hints_ready}<p class="meta"><span class="warn">No push server is set up for hints</span> (REMINDER_NTFY_ORIGIN is empty), so a phone learns of a notification only when its app is opened.</p>{/if}
					</div>
				{:else}
					<div class="grid">
						<div class="opt">
							<span class="label" id="notify-mode">What it plays</span>
							<div class="seg" role="group" aria-labelledby="notify-mode">
								<button type="button" aria-pressed={channel.mode === 'speak'} onclick={() => (channel.mode = 'speak')}>A sentence</button>
								<button type="button" aria-pressed={channel.mode === 'chime'} onclick={() => (channel.mode = 'chime')}>A chime</button>
							</div>
							<small>
								{#if channel.mode === 'speak'}For example: "A concern at the {from.cameras[0]?.name ?? 'Front'} camera: a person."
								{:else}A short two-note sound made by the server. It has not been heard on your speakers yet: try it with the test button.{/if}
							</small>
						</div>
						<div class="opt">
							<label class="label" for="notify-volume">Volume</label>
							<select class="field" id="notify-volume" bind:value={channel.volume}>
								<option value={null}>The speaker's own</option>
								{#each [10, 20, 30, 40, 50, 60, 70, 80, 90, 100] as n (n)}<option value={n}>{n}%</option>{/each}
								{#if channel.volume != null && channel.volume % 10}<option value={channel.volume}>{channel.volume}%</option>{/if}
							</select>
							<small>A display never plays louder than its own limit.</small>
						</div>
					</div>
					{#if channel.mode === 'speak'}
						<label class="check"><input type="checkbox" bind:checked={channel.say_names} />Say names aloud</label>
						<p class="meta">Off: only the level, the camera and what moved are spoken. On: the verdict's own sentence is added, which can name people. Guests may hear it.</p>
					{/if}
					<div class="opt">
						<span class="label" id="notify-targets">Where</span>
						{#if offered.length}
							<div class="picks" role="group" aria-labelledby="notify-targets">
								{#each offered as target (target.name)}
									<label class="check"><input type="checkbox" checked={channel.targets.includes(target.name)} onchange={() => toggleTarget(target.name)} />{target.name}{#if target.missing}<span class="meta"> · not found now</span>{:else if target.display}<span class="meta"> · display</span>{/if}</label>
								{/each}
							</div>
						{:else if notify.targets}
							<p class="meta">No speaker is offered. Music Assistant speakers appear here, and paired displays with "Assistant announcements" turned on in <a href="/permissions">Permissions</a>.</p>
						{/if}
					</div>
				{/if}
				<div class="row">
					<button class="btn sm" type="button" disabled={!!notify.busy || notify.dirty} onclick={() => test(name)}>{notify.busy === `test:${name}` ? 'Sending…' : name === 'phone' ? 'Send a test notification' : 'Send a test announcement'}</button>
					<span class="meta">Sends one clearly labelled test now, also while notifications are off.{notify.dirty ? ' Save the settings first.' : ''}</span>
				</div>
			</fieldset>
		{/each}

		<fieldset class="channel" disabled={saving} aria-labelledby="notify-cameras">
			<h3 id="notify-cameras">Cameras</h3>
			{#if from.cameras.length}
				<div class="picks" role="group" aria-labelledby="notify-cameras">
					{#each from.cameras as camera (camera.id)}
						<label class="check"><input type="checkbox" checked={draft.cameras[camera.id] !== false} onchange={(e) => (draft.cameras[camera.id] = e.currentTarget.checked)} />{camera.name}</label>
					{/each}
				</div>
			{:else}
				<p class="meta">The camera worker is not answering, so its cameras cannot be listed. Every camera notifies unless it was turned off here.</p>
			{/if}
		</fieldset>

		{#if notify.conflict}
			<p class="meta clash" role="alert">
				<span class="warn">The settings were changed elsewhere since these were loaded, so they were not saved.</span>
				<button class="btn sm" onclick={() => notify.load(true)}>Load the stored settings</button>
			</p>
		{/if}
		<div class="row save">
			<button class="btn primary" disabled={saving || !notify.dirty} onclick={save}>Save settings</button>
			<span class="meta" role="status">{#if saving}Saving…{:else if notify.dirty}<span class="warn">Not saved yet</span>{/if}</span>
		</div>

		<div class="recent">
			<div class="channel-head">
				<h3 id="notify-recent"><History aria-hidden="true" />{notify.replayed ? 'The last replay' : 'Recent decisions'}</h3>
				<div class="seg" role="group" aria-label="Which decisions">
					<button type="button" aria-pressed={!notify.replayed} onclick={() => showing({ replayed: false })}>As they happened</button>
					<button type="button" aria-pressed={notify.replayed} onclick={() => showing({ replayed: true })}>The last replay</button>
				</div>
			</div>
			<p class="meta">
				{#if notify.replayed}Stored events decided again with today's settings, each at its own time. Nothing was sent.
				{:else if notify.on}What was sent and what was not, with the reason. An event is decided within {from.fresh_minutes} minutes of its end or not at all.
				{:else}What would have been sent since notifications were built, and what would not, with the reason.{/if}
			</p>
			{#if rows.length}
				<table class="days">
					<caption class="sr">Decisions per day</caption>
					<thead><tr><th scope="col">Day</th><th scope="col">Phone</th><th scope="col">Speaker</th><th scope="col">Held back</th><th scope="col">Level does not notify</th></tr></thead>
					<tbody>
						{#each rows.slice(0, 14) as day (day.day)}
							<tr><th scope="row">{dayWords(day.day)}</th><td>{day.phone}</td><td>{day.speaker}</td><td class="held">{heldWords(day.held) || 'none'}</td><td>{day.quiet}</td></tr>
						{/each}
					</tbody>
				</table>
			{/if}
			<ul class="rowlist" aria-labelledby="notify-recent">
				{#each notify.decisions as entry (entry.id)}
					{@const mark = markOf(entry.channels, entry.mode)}
					<li class="rowline">
						<span class="what">
							<strong>
								{#if entry.event && !entry.gone}<a href="/cameras?event={entry.event}">{whenWords(entry.at, zone)} · {cameraName(entry.camera)}</a>
								{:else}{whenWords(entry.at, zone)}{entry.camera ? ` · ${cameraName(entry.camera)}` : ''}{/if}
							</strong>
							<small class:sent={mark?.sent}>{mark?.text}{entry.gone ? ' · the event was deleted' : ''}</small>
							{#each CHANNELS.filter((name) => entry.channels[name]?.send && entry.channels[name].text) as name (name)}
								<small>{name === 'phone' ? 'Phone' : 'Spoken'}: "{entry.channels[name].text}"</small>
							{/each}
							{#if !mark?.sent && CHANNELS.some((name) => entry.channels[name] && entry.channels[name].reason !== entry.channels.phone?.reason)}
								<small>{CHANNELS.filter((name) => entry.channels[name]).map((name) => `${name === 'phone' ? 'Phone' : 'Speaker'}: ${channelMark(name, entry.channels[name], entry.mode).text}`).join('. ')}.</small>
							{/if}
						</span>
						<span class="end">
							{#if entry.mode === 'test'}<span class="tag">Test</span>
							{:else if entry.level}<VerdictBadge level={entry.level} />
							{:else}<span class="tag">No verdict</span>{/if}
						</span>
					</li>
				{/each}
			</ul>
			{#if !notify.decisions.length}
				<p class="meta none">
					{#if notify.replayed}{from.replay ? 'The last replay found no event that would notify or that a setting held back.' : 'No replay has been run yet.'}
					{:else}No event has reached a level that notifies yet. Events whose level simply does not notify are counted above and not listed.{/if}
				</p>
			{/if}
			<label class="check"><input type="checkbox" checked={notify.everything} onchange={(e) => showing({ everything: e.currentTarget.checked })} />Also list events whose level does not notify</label>

			<div class="replay">
				<h4 id="notify-replay">Replay stored events in shadow</h4>
				<p class="meta">Goes over the stored events of the last days as the notifier would have, with the settings saved now. It only reads. Nothing is sent to any phone or speaker.</p>
				<div class="row">
					<label class="time">The last
						<select class="field" bind:value={days} aria-label="Days to replay">
							{#each [1, 3, 7, 14, 30, 60].filter((n) => n <= from.max_replay_days) as n (n)}<option value={n}>{n} day{n === 1 ? '' : 's'}</option>{/each}
						</select>
					</label>
					<button class="btn sm" disabled={!!notify.busy || notify.dirty} onclick={replay}>{notify.busy === 'replay' ? 'Replaying…' : 'Replay in shadow'}</button>
				</div>
				{#if from.replay}
					<ul class="found" aria-label="What the last replay found">
						<li>Run {whenWords(from.replay.ran_at, zone)}.</li>
						{#each replayWords(from.replay) as line (line)}<li>{line}</li>{/each}
					</ul>
				{/if}
			</div>
		</div>
	{:else if notify.phase === 'failed'}
		<p class="meta"><span class="warn">Could not load the notification settings.</span> <button class="btn sm" onclick={() => notify.load()}>Try again</button></p>
	{:else}
		<div role="status" aria-busy="true" aria-label="Loading the notification settings" class="wait"><Skeleton width="70%" /><Skeleton width="45%" /><Skeleton width="60%" /><Skeleton width="50%" /></div>
	{/if}
</section>

{#if asking}
	<ConfirmDialog
		icon={Bell} danger={false} title="Turn notifications on?"
		text={[
			'From now on a new event that reaches a chosen level is sent as set here: to the phones that have Camera notifications turned on, and to the chosen speakers if that channel is on.',
			'Stored events are not sent. You can turn it off again at any time.'
		]}
		facts={[
			{ label: 'Phone app', value: draft.phone.enabled ? `${channelWords(draft.phone)} ${phones.length} phone${phones.length === 1 ? '' : 's'}.` : 'Off', warn: draft.phone.enabled && !phones.length },
			{ label: 'Speakers and displays', value: draft.speaker.enabled ? `${channelWords(draft.speaker)} ${draft.speaker.targets.length} chosen.` : 'Off', warn: draft.speaker.enabled && !draft.speaker.targets.length }
		]}
		confirm="Turn notifications on" onconfirm={() => turn(true)} oncancel={() => (asking = false)}
	/>
{/if}

<style>
	.master { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 16px; padding: 12px 14px; border: 1px solid var(--edge); border-radius: var(--radius-control); background: var(--canvas); }
	.master p { flex: 1 1 320px; font-size: 14px; line-height: 1.5; color: var(--text); }
	.master strong { color: var(--heading); font-weight: 630; }
	.master[data-on=true] { border-color: var(--strong-edge); }
	.master + .meta { margin-top: 8px; }
	fieldset { border: 0; padding: 0; margin: 0; min-width: 0; }
	.channel, .recent { margin-top: 18px; padding-top: 16px; border-top: 1px solid var(--edge); display: grid; gap: 12px; }
	.channel-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px 14px; }
	h3 { display: flex; align-items: center; gap: 8px; font-size: 14px; font-weight: 630; color: var(--heading); }
	h3 :global(svg) { width: 17px; height: 17px; color: var(--accent); }
	h4 { font-size: 13px; font-weight: 630; color: var(--heading); }
	.meta { max-width: 86ch; }
	.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px 24px; }
	.opt { display: grid; gap: 6px; align-content: start; min-width: 0; }
	.opt small { font-size: 12.5px; line-height: 1.45; color: var(--muted); }
	.label { font-size: 13px; color: var(--secondary); }
	.picks { display: flex; flex-wrap: wrap; gap: 2px 18px; }
	.quiet { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 12px; }
	.quiet > .check { flex: 0 1 190px; }
	.span { display: inline-flex; align-items: center; gap: 12px; }
	.time { display: inline-flex; align-items: center; gap: 7px; font-size: 13px; color: var(--secondary); }
	.phones { list-style: none; display: grid; gap: 4px; font-size: 13px; line-height: 1.5; color: var(--text); }
	.phones strong { color: var(--heading); font-weight: 620; }
	.row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; }
	.row.save { margin-top: 18px; padding-top: 16px; border-top: 1px solid var(--edge); }
	.clash { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; margin-top: 12px; }
	.days { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
	.days :is(th, td) { text-align: left; padding: 6px 12px 6px 0; border-bottom: 1px solid var(--edge); font-weight: 400; color: var(--text); vertical-align: top; }
	.days thead th { color: var(--muted); font-size: 12.5px; }
	.days tbody th { color: var(--heading); white-space: nowrap; }
	.days .held { color: var(--secondary); }
	.rowline .what strong { font-weight: 600; font-variant-numeric: tabular-nums; }
	.rowline .what a { color: var(--heading); }
	.rowline .what small.sent { color: var(--accent); }
	.none { padding-block: 4px; }
	.replay { display: grid; gap: 8px; padding: 12px 14px; border-radius: var(--radius-control); background: var(--canvas); }
	.found { list-style: none; display: grid; gap: 3px; font-size: 13px; line-height: 1.5; color: var(--text); font-variant-numeric: tabular-nums; }
	.wait { display: grid; gap: 12px; min-height: 180px; align-content: start; }
	/* A choice between two is as tall as any other control under a finger. */
	@media (hover: none) and (pointer: coarse) { .seg button { min-height: 44px; } }
	@media (max-width: 640px) {
		.days thead { display: none; }
		.days tr { display: grid; grid-template-columns: 1fr 1fr; gap: 0 12px; padding-block: 8px; border-bottom: 1px solid var(--edge); }
		.days :is(th, td) { border: 0; padding: 1px 0; }
		.days tbody th { grid-column: 1 / -1; }
		.days td::before { color: var(--muted); }
		.days td:nth-child(2)::before { content: 'Phone '; }
		.days td:nth-child(3)::before { content: 'Speaker '; }
		.days td:nth-child(4) { grid-column: 1 / -1; }
		.days td:nth-child(4)::before { content: 'Held back: '; }
		.days td:nth-child(5) { grid-column: 1 / -1; }
		.days td:nth-child(5)::before { content: 'Level does not notify: '; }
	}
</style>
