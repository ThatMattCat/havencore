<script>
	let { status = 'unknown', label = '' } = $props();
</script>

<span class="badge" class:healthy={status === 'healthy'} class:unhealthy={status === 'unhealthy'} class:unknown={status === 'unknown'}>
	<span class="dot"></span>
	{label}
</span>

<style>
	.badge {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		padding: 4px 10px;
		border-radius: var(--radius);
		font-size: 12px;
		font-weight: 500;
	}

	.dot {
		width: 8px;
		height: 8px;
		border-radius: 50%;
	}

	.healthy {
		background: rgba(34, 197, 94, 0.1);
		color: var(--mint);
	}
	.healthy .dot { background: var(--mint); }

	.unhealthy {
		background: rgba(239, 68, 68, 0.1);
		color: var(--danger);
	}
	.unhealthy .dot { background: var(--danger); }

	.unknown {
		background: rgba(156, 163, 175, 0.1);
		color: var(--muted);
	}
	.unknown .dot { background: var(--muted); }
</style>
