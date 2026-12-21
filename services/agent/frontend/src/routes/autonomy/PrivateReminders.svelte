<script>
	import { onMount } from 'svelte';
	import Card from '$lib/components/Card.svelte';

	const path = '/api/autonomy/reminders';
	const time = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' });
	let tasks = $state([]);
	let saving = $state('');
	let error = $state('');
	let revision = 0;

	async function refresh() {
		if (saving || document.hidden) return;
		const request = ++revision;
		try {
			const response = await fetch(path, { cache: 'no-store' });
			if (!response.ok) throw new Error();
			const data = await response.json();
			if (request === revision) {
				tasks = data.tasks;
				error = '';
			}
		} catch {
			if (request === revision) error = 'Could not refresh reminders. Status may be out of date.';
		}
	}

	onMount(() => {
		refresh();
		const timer = setInterval(refresh, 15000);
		document.addEventListener('visibilitychange', refresh);
		return () => {
			clearInterval(timer);
			document.removeEventListener('visibilitychange', refresh);
		};
	});

	async function update(task, action) {
		if (saving) return;
		revision++;
		saving = task.task_id;
		try {
			const response = await fetch(path + '/' + task.task_id, {
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify({ delivery_id: task.delivery_id, action }),
			});
			if (!response.ok) throw new Error();
			const current = await response.json();
			tasks = tasks.map((t) => (t.task_id === task.task_id ? current : t));
			error = '';
		} catch {
			error = 'Change unconfirmed. Refresh before trying again.';
		} finally {
			saving = '';
		}
	}

	function status(task) {
		if (task.task_id === saving) return 'Saving…';
		if (task.state === 'snoozed') return 'Snoozed until ' + time.format(new Date(task.snoozed_until));
		if (task.state === 'done') return 'Done · ' + time.format(new Date(task.completed_at));
		return task.state === 'posted' ? 'Posted on phone' : 'Waiting for phone';
	}
</script>

{#if tasks.length || error}
	<Card title="Private reminders">
		{#if error}
			<div class="row" role="alert">
				{error}
				<button onclick={refresh}>Refresh</button>
			</div>
		{/if}
		{#each tasks as task (task.task_id)}
			{@const reference = task.task_id.slice(0, 8)}
			<div class="row task">
				<div>
					<div class="meta"><code>#{reference}</code> · {time.format(new Date(task.created_at))}</div>
					<div class="state" aria-live="polite">{status(task)}</div>
				</div>
				{#if task.state !== 'done'}
					<div class="actions">
						<button class="primary" aria-label={'Done for reminder ' + reference}
							disabled={!!saving || !!error} onclick={() => update(task, 'done')}>Done</button>
						{#if task.state !== 'snoozed'}
							<button aria-label={'Snooze 10 min for reminder ' + reference}
								disabled={!!saving || !!error} onclick={() => update(task, 'snooze')}>Snooze 10 min</button>
						{/if}
					</div>
				{/if}
			</div>
		{/each}
	</Card>
{/if}

<style>
	.row, .actions {
		display: flex;
		align-items: center;
		flex-wrap: wrap;
		gap: 8px;
	}
	.row {
		justify-content: space-between;
		font-size: 14px;
	}
	.task { container-type: inline-size; }
	@container (max-width: 32rem) {
		.actions { width: 100%; }
	}
	.row + .row {
		margin-top: 12px;
		padding-top: 12px;
		border-top: 1px solid var(--edge);
	}
	.meta {
		color: #aeb5c5;
		font-size: 13px;
	}
	code { color: #c4b5fd; }
	.state { margin-top: 4px; }
	button {
		min-height: 48px;
		padding: 8px 16px;
		border: 1px solid var(--strong-edge);
		border-radius: 8px;
		background: var(--selected);
		color: var(--text);
		cursor: pointer;
		font-weight: 500;
	}
	.primary {
		background: #6144c9;
		border-color: transparent;
		color: white;
	}
	button:hover:enabled { filter: brightness(1.14); }
	button:disabled { opacity: 0.6; cursor: default; }
</style>
